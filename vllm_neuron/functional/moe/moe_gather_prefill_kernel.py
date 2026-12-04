# SPDX-License-Identifier: Apache-2.0
"""Gathered expert-once MoE prefill kernel for one TP rank (Trn2, BF16).

Inputs:
    x      [T, H]        bf16, the post-norm tokens (T a multiple of 128).
    maskT  [E, T]        fp32, 1 where token t routes to expert e (aff != 0).
    meta   [E * TP, 2]   fp32, TP = T + 16, row e * TP + t: the routing weight of
                         (token t, expert e) and the output row t * K + r
                         (r = rank of e among the experts of t), or (0, T * K)
                         when t does not route to e. Rows e * TP + T .. are
                         (0, T * K) (row T is read by the padded slots).
    ovm    [E, NO]       fp32, NO = max(T / 128 - S, 1): 1 where expert e has
                         more than (S + j) * 128 tokens (overflow tile j).
    ovtab  [NC * (LQ + 1), 2] int32, LQ = (E / NC) * NO: item q = i * NO + j
                         of core p is (e, e * (T + 1) + (S + j) * 128) with
                         e = NC * i + p; item LQ is (E, E * (T + 1)), a no-op.
    novf   [1, 1]        int32, the largest overflow count of the NC cores.
    Wgu    [E, H, 2I]    bf16, gate in the first I columns, then up.
    Wd     [E, I, H]     bf16.
Output:
    Yexp   [T * K, H]    fp32 (or bf16): row t * K + r is the weighted output
                         of the r-th expert of token t. Rows of unused slots
                         are not written. The caller sums the K rows of each
                         token (masked to the used slots).

Algorithm:
    prep: nonzero_with_count over maskT, 8 experts per instruction, gives the
          ascending token list of each expert (padded with T) and its count
          n_e. The lists go to an HBM scratch idx [E, T + 1].
    for each expert e of this core (static order):
        load Wgu[e], Wd[e] once into a rotating SBUF buffer
        for each static tile s < S:
            tok = idx[e, s*128 : s*128 + 128]                   [128, 1]
            xg  = x[tok]          indirect DMA gather; tok == T is skipped
            w, row = meta[e * TP + tok]                        [128, 2]
            out = w * (act(xg @ Wg) * (xg @ Wu)) @ Wd          fp32
            Yexp[row] = out      indirect DMA scatter; row == T * K is skipped
    overflow: the tiles s >= S with s * 128 < n_e (any expert) run in one
          nl.fori_loop. Both cores run the same count (the larger of the two;
          padded items are no-ops). Each iteration reloads the weights of its
          expert with a runtime index.

Each expert's weights are read once (plus once per overflow tile). The matmuls
run only on the gathered rows, padded to whole 128-row tiles per expert. Every
output row is written at most once, so the scatter needs no accumulate and has
no race between experts or between the two cores.

LNC=2 (grid of NC = 2): core p takes the experts e with e % NC == p. The cores
write disjoint rows of Yexp, so there is no exchange.

Padded rows of a tile hold stale SBUF data. All transposes are nc_transpose and
the matmuls do not mix rows, so such data stays in its own row, whose scatter
is skipped.
"""

import nki
import nki.isa as nisa
import nki.language as nl

F32, BF, I32 = nl.float32, nl.bfloat16, nl.int32

# Hard limit of the sum of all buffers per partition (asserted), and the soft
# target that sizes the weight ring (see moe_expert_once_prefill_kernel: the
# dedup kernel was exact on Trn2 at ~122 KB per partition, not at ~146 KB).
_SBUF_BUDGET_BYTES = 160 * 1024
_SBUF_TARGET_BYTES = 128 * 1024
_NUM_WEIGHT_BUFFERS = 4
_GATE_UP_SPLIT = 2

_ACTIVATIONS = {"silu": nl.silu, "gelu_tanh": nl.gelu_apprx_tanh}


def _sb(shape, dt=F32):
    return nl.ndarray(shape, dtype=dt, buffer=nl.sbuf)


def default_static_tiles(T, E, K, nc=1):
    """Unrolled 128-row tiles per expert: the mean load plus 4 standard
    deviations, at least 1 and at most T / 128."""
    m = T * K / E
    s = -(-int(m + 4.0 * m**0.5) // 128)
    return max(1, min(T // 128, s))


def sbuf_plan(T, H, E, I, K=8, out_bf16=False, nc=2, wbytes=2):
    """Return (num_weight_buffers, fixed_bytes, buffer_bytes) per partition.

    Raises AssertionError when 2 weight buffers do not fit the budget.
    """
    KT = H // 128
    n_it = -(-I // 128)
    ob = 2 if out_bf16 else 4
    tile = H * 2 + KT * 128 * 2 + H * ob + 2 * I * 2 + n_it * 128 * 2 + 64
    fixed = 2 * tile  # two tiles in flight
    fixed += 2 * (T + 1) * 4  # prep: mask rows and nonzero output (transient)
    fixed += 2 * 4 * (E // nc) * (T // 128 + 1)  # overflow mask and list (partition 0)
    buf = wbytes * (KT * 2 * I + n_it * H) + (4 * (2 * I + 1) if wbytes == 1 else 0)
    assert fixed + 2 * buf <= _SBUF_BUDGET_BYTES, (
        f"SBUF budget {_SBUF_BUDGET_BYTES} B exceeded: fixed {fixed} + 2 x {buf} "
        f"(T={T}, H={H}, E={E}, I={I})"
    )
    nb = max(2, min(_NUM_WEIGHT_BUFFERS, (_SBUF_TARGET_BYTES - fixed) // buf))
    return nb, fixed, buf


def moe_gather_prefill_kernel(
    x, maskT, meta, ovm, ovtab, novf, Wgu, Wd, top_k=8, static_tiles=1,
    activation="gelu_tanh", out_bf16=False, num_weight_buffers=0, prefetch_index=False,
    gu_scale=None, d_scale=None,
):
    """Return Yexp [T * top_k, H]. See the module docstring."""
    act_op = _ACTIVATIONS[activation]
    FP8 = gu_scale is not None
    WDT = Wgu.dtype
    T, H = x.shape
    NC = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    E = maskT.shape[0]
    I2 = Wgu.shape[2]
    I = I2 // 2
    K = top_k
    KT = H // 128
    NT = H // 512
    assert T % 128 == 0 and H % 512 == 0 and E % (8 * NC) == 0
    NTT = T // 128
    S = max(0, min(NTT, int(static_tiles)))
    NO = ovm.shape[1]
    assert NO == max(NTT - S, 1), (NO, NTT, S)
    I_TILES = [(o, min(128, I - o)) for o in range(0, I, 128)]
    num_bufs, fixed, bufb = sbuf_plan(T, H, E, I, K, out_bf16, NC, wbytes=1 if FP8 else 2)
    if num_weight_buffers:
        num_bufs = int(num_weight_buffers)
        assert num_bufs >= 2 and fixed + num_bufs * bufb <= _SBUF_BUDGET_BYTES, (
            num_bufs, fixed, bufb)
    ODT = BF if out_bf16 else F32
    TK = T * K
    TP = T + 16  # meta rows per expert (a multiple of 16)
    experts = list(range(pid, E, NC))
    Ec = len(experts)

    Y = nl.ndarray((TK, H), dtype=ODT, buffer=nl.shared_hbm)
    # Row E of idx and idx2 starts with 128 copies of T: the tile of a padded
    # overflow item (token T: x gather skipped; meta row T: weight 0 and an
    # out-of-bounds output row, so the scatter is skipped).
    idx = nl.ndarray((E + 1, T + 1), dtype=I32, buffer=nl.shared_hbm)
    idx2 = nl.ndarray((E + 1, T + 1), dtype=I32, buffer=nl.shared_hbm)
    if S < NTT:
        tcol = nl.ndarray((128, 1), dtype=I32, buffer=nl.sbuf)
        nisa.memset(tcol, T)
        nisa.dma_copy(dst=idx.ap(pattern=[[1, 128], [1, 1]], offset=E * (T + 1)), src=tcol)
        nisa.dma_copy(dst=idx2.ap(pattern=[[1, 128], [1, 1]], offset=E * (T + 1)), src=tcol)

    # ---- prep: per-expert token lists (8 experts per nonzero_with_count) ----
    for g in range(Ec // 8):
        mt = _sb((128, T))
        for j in range(8):
            e = experts[8 * g + j]
            nisa.dma_copy(dst=mt[16 * j : 16 * j + 1, :], src=maskT[e : e + 1, :])
        u = nl.ndarray((128, T + 1), dtype=I32, buffer=nl.sbuf)
        nisa.nonzero_with_count(dst=u, src=mt, index_offset=0, padding_val=T)
        for j in range(8):
            e = experts[8 * g + j]
            nisa.dma_copy(dst=idx[e : e + 1, :], src=u[16 * j : 16 * j + 1, :])
        # Meta rows, in place: u = e * TP + u on partition 16 * j
        # (e = experts[8g + j]). An instruction on one partition must start at
        # 0/32/64/96, so the offset is a per-partition column.
        offc = _sb((128, 1))
        nisa.iota(offc, [[0, 1]], offset=experts[8 * g] * TP, channel_multiplier=NC * TP // 16)
        nisa.tensor_scalar(dst=u, data=u, op0=nl.add, operand0=offc)
        for j in range(8):
            e = experts[8 * g + j]
            nisa.dma_copy(dst=idx2[e : e + 1, :], src=u[16 * j : 16 * j + 1, :])

    # ---- rotating weight buffers ----
    bufs = []
    for bi in range(num_bufs):
        wgu = _sb((128, KT * I2), WDT)
        wd = [_sb((n, H), WDT) for (_, n) in I_TILES]
        if FP8:
            gsc = _sb((128, I2))
            dsc = _sb((128, 1))
            nisa.memset(gsc, 0.0)
            nisa.memset(dsc, 0.0)
            bufs.append((wgu, wd, gsc, dsc))
        else:
            bufs.append((wgu, wd))
    ksz = KT // _GATE_UP_SPLIT

    def load_weights(buf, e=None, ev=None):
        wgu, wd = buf[0], buf[1]
        if FP8:
            gsc, dsc = buf[2], buf[3]
            if ev is None:
                nisa.dma_copy(dst=gsc, src=gu_scale.ap(pattern=[[0, 128], [1, I2]], offset=e * I2))
                nisa.dma_copy(dst=dsc, src=d_scale.ap(pattern=[[0, 128], [1, 1]], offset=e))
            else:
                nisa.dma_copy(dst=gsc, src=gu_scale.ap(pattern=[[0, 128], [1, I2]], offset=0, scalar_offset=ev, indirect_dim=0),
                              oob_mode=nisa.oob_mode.skip)
                nisa.dma_copy(dst=dsc, src=d_scale.ap(pattern=[[0, 128], [1, 1]], offset=0, scalar_offset=ev, indirect_dim=0),
                              oob_mode=nisa.oob_mode.skip)
        for c in range(_GATE_UP_SPLIT):
            if ev is None:
                src = Wgu.ap(
                    pattern=[[I2, 128], [128 * I2, ksz], [1, I2]],
                    offset=e * H * I2 + c * ksz * 128 * I2,
                )
            else:
                src = Wgu.ap(
                    pattern=[[I2, 128], [128 * I2, ksz], [1, I2]],
                    offset=c * ksz * 128 * I2,
                    scalar_offset=ev,
                    indirect_dim=0,
                )
            nisa.dma_copy(
                dst=wgu[:, c * ksz * I2 : (c + 1) * ksz * I2], src=src,
                oob_mode=nisa.oob_mode.error if ev is None else nisa.oob_mode.skip,
            )
        for ti, (o, n) in enumerate(I_TILES):
            if ev is None:
                src = Wd.ap(pattern=[[H, n], [1, H]], offset=e * I * H + o * H)
            else:
                src = Wd.ap(
                    pattern=[[H, n], [1, H]], offset=o * H, scalar_offset=ev, indirect_dim=0
                )
            nisa.dma_copy(
                dst=wd[ti], src=src,
                oob_mode=nisa.oob_mode.error if ev is None else nisa.oob_mode.skip,
            )

    def load_meta(mi):
        """(routing weight, output row) of the tile rows: meta[mi]  [128, 2]."""
        wr = _sb((128, 2))
        nisa.dma_copy(
            dst=wr,
            src=meta.ap(pattern=[[2, 128], [1, 2]], offset=0, vector_offset=mi, indirect_dim=0),
        )
        return wr

    def run_tile(buf, tok, wr):
        """tok [128, 1] int32 token ids (T = padded slot); wr [128, 2] fp32
        (routing weight, output row as a float)."""
        wgu, wd = buf[0], buf[1]
        xg = _sb((128, H), BF)
        nisa.dma_copy(
            dst=xg,
            src=x.ap(pattern=[[H, 128], [1, H]], offset=0, vector_offset=tok, indirect_dim=0),
            oob_mode=nisa.oob_mode.skip,
        )
        row = nl.ndarray((128, 1), dtype=I32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=row, src=wr[:, 1:2])
        # Gathered tokens to partition-major K tiles (bit-accurate transposes).
        xP = _sb((128, KT * 128), BF)
        for kt in range(KT):
            pt = nl.ndarray((128, 128), dtype=BF, buffer=nl.psum)
            nisa.nc_transpose(dst=pt, data=xg[:, kt * 128 : (kt + 1) * 128])
            nisa.tensor_copy(dst=xP[:, kt * 128 : (kt + 1) * 128], src=pt)
        if I2 <= 512:
            pgu = nl.ndarray((128, I2), dtype=F32, buffer=nl.psum)
            for kt in range(KT):
                nisa.nc_matmul(pgu, xP[:, kt * 128 : (kt + 1) * 128], wgu[:, kt * I2 : (kt + 1) * I2])
        else:
            # 2I > 512 (TP2: I = 352): PSUM chunks of at most 512 columns.
            pgu = _sb((128, I2))
            for c0 in range(0, I2, 512):
                cw = min(512, I2 - c0)
                pc = nl.ndarray((128, cw), dtype=F32, buffer=nl.psum)
                for kt in range(KT):
                    nisa.nc_matmul(pc, xP[:, kt * 128 : (kt + 1) * 128], wgu[:, kt * I2 + c0 : kt * I2 + c0 + cw])
                nisa.tensor_copy(dst=pgu[:, c0 : c0 + cw], src=pc)
        if FP8:
            gus = _sb((128, I2))
            nisa.tensor_tensor(dst=gus, data1=pgu, data2=buf[2], op=nl.multiply)
            src_g, src_u = gus[:, 0:I], gus[:, I:I2]
        else:
            src_g, src_u = pgu[:, 0:I], pgu[:, I:I2]
        sg = _sb((128, I), BF)
        nisa.activation(dst=sg, data=src_g, op=act_op)
        hr = _sb((128, I), BF)
        nisa.tensor_tensor(dst=hr, data1=sg, data2=src_u, op=nl.multiply)
        py = [nl.ndarray((128, 512), dtype=F32, buffer=nl.psum) for _ in range(NT)]
        for ti, (o, n) in enumerate(I_TILES):
            ph = nl.ndarray((n, 128), dtype=BF, buffer=nl.psum)
            nisa.nc_transpose(dst=ph, data=hr[:, o : o + n])
            hs = _sb((n, 128), BF)
            nisa.tensor_copy(dst=hs, src=ph)
            for t in range(NT):
                nisa.nc_matmul(py[t], hs, wd[ti][:, t * 512 : (t + 1) * 512])
        # POST_SCALE in fp32 on the PSUM output.
        ot = _sb((128, H), ODT)
        wsc = wr[:, 0:1]
        if FP8:
            wsd = _sb((128, 1))
            nisa.tensor_tensor(dst=wsd, data1=wr[:, 0:1], data2=buf[3], op=nl.multiply)
            wsc = wsd
        for t in range(NT):
            nisa.tensor_scalar(
                dst=ot[:, t * 512 : (t + 1) * 512], data=py[t], op0=nl.multiply,
                operand0=wsc,
            )
        nisa.dma_copy(
            dst=Y.ap(pattern=[[H, 128], [1, H]], offset=0, vector_offset=row, indirect_dim=0),
            src=ot,
            oob_mode=nisa.oob_mode.skip,
        )

    # ---- static tiles ----
    # prefetch_index: the token and meta-row columns of all static tiles of
    # this core come in two DMAs before the expert loop (column i * S + s is
    # tile s of expert experts[i]), so a tile does not wait for two HBM round
    # trips before its gathers.
    if prefetch_index and S:
        tok_all = nl.ndarray((128, Ec * S), dtype=I32, buffer=nl.sbuf)
        mi_all = nl.ndarray((128, Ec * S), dtype=I32, buffer=nl.sbuf)
        for src_t, dst_t in ((idx, tok_all), (idx2, mi_all)):
            nisa.dma_copy(
                dst=dst_t,
                src=src_t.ap(
                    pattern=[[1, 128], [NC * (T + 1), Ec], [128, S]], offset=pid * (T + 1)
                ),
            )
    for i, e in enumerate(experts):
        buf = bufs[i % num_bufs]
        load_weights(buf, e=e)
        for s in range(S):
            if prefetch_index:
                c = i * S + s
                tok = tok_all[:, c : c + 1]
                mi = mi_all[:, c : c + 1]
            else:
                tok = nl.ndarray((128, 1), dtype=I32, buffer=nl.sbuf)
                nisa.dma_copy(
                    dst=tok,
                    src=idx.ap(pattern=[[1, 128], [1, 1]], offset=e * (T + 1) + s * 128),
                )
                mi = nl.ndarray((128, 1), dtype=I32, buffer=nl.sbuf)
                nisa.dma_copy(
                    dst=mi,
                    src=idx2.ap(pattern=[[1, 128], [1, 1]], offset=e * (T + 1) + s * 128),
                )
            run_tile(buf, tok, load_meta(mi))

    # ---- overflow tiles: one runtime-bounded loop ----
    if S < NTT:
        NOT = NTT - S
        LQ = Ec * NOT
        om = _sb((1, LQ))
        nisa.dma_copy(
            dst=om, src=ovm.ap(pattern=[[NC * NOT * Ec, 1], [NC * NOT, Ec], [1, NOT]], offset=pid * NOT)
        )
        # Own items first, then item LQ (a no-op) up to the common count.
        ql = nl.ndarray((1, LQ + 1), dtype=I32, buffer=nl.sbuf)
        nisa.nonzero_with_count(dst=ql, src=om, index_offset=0, padding_val=LQ)
        # Both cores run the same number of iterations: the largest overflow
        # count of the two cores (novf, from the wrapper). On Trn2 the kernel
        # hung (execution timeout) when the two cores ran this loop a
        # different number of times; equal counts (0/0, 64/64) ran correctly.
        nq = nl.ndarray((1, 1), dtype=I32, buffer=nl.sbuf)
        nisa.dma_copy(dst=nq, src=novf)
        n_ov = nisa.scalar_load(nq)
        obuf = bufs[0]

        def ov_body(iv):
            qv = nl.ndarray((1, 1), dtype=I32, buffer=nl.sbuf)
            nisa.tensor_copy(
                dst=qv,
                src=ql.ap(pattern=[[LQ + 1, 1], [1, 1]], offset=0, scalar_offset=iv, indirect_dim=1),
            )
            # Item q of this core: (expert, offset of its tile in idx).
            vals = nl.ndarray((1, 2), dtype=I32, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=vals,
                src=ovtab.ap(pattern=[[2, 1], [1, 2]], offset=pid * (LQ + 1) * 2, scalar_offset=qv, indirect_dim=0),
            )
            ev = vals.ap(pattern=[[2, 1], [1, 1]], offset=0)
            ov = vals.ap(pattern=[[2, 1], [1, 1]], offset=1)
            load_weights(obuf, ev=ev)
            tok = nl.ndarray((128, 1), dtype=I32, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=tok,
                src=idx.ap(pattern=[[1, 128], [1, 1]], offset=0, scalar_offset=ov, indirect_dim=1),
            )
            mi = nl.ndarray((128, 1), dtype=I32, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=mi,
                src=idx2.ap(pattern=[[1, 128], [1, 1]], offset=0, scalar_offset=ov, indirect_dim=1),
            )
            run_tile(obuf, tok, load_meta(mi))

        nl.fori_loop(0, n_ov, ov_body, step=1)
    return Y
