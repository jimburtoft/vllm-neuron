# SPDX-License-Identifier: Apache-2.0
"""Unique-expert MoE decode kernel for one TP rank (Trn2, BF16).

Inputs:
    x    [R, H]      bf16, the post-norm rows of the decode step (R <= 128).
    aff  [R, E]      fp32, dense routing weights: the renormalized top-k
                     weights, 0 off the top-k.
    Wgu  [E, H, 2I]  bf16, gate in the first I columns, then up.
    Wd   [E, I, H]   bf16.
Output:
    y    [R, H]      fp32, the partial sum of this rank. The caller all-reduces
                     it over the TP group.

Algorithm:
    present[e] = sum_r (aff[r, e] > 0), or (aff[r, e] != 0) with signed_aff;
    nonzero_with_count gives u, the unique routed experts in ascending order,
    padded with E.
    Wsel [R, CAP] = aff @ onehot(u): the routing weight of row r for slot j.
    For each slot j (unrolled, CAP = min(top_k * R, E)):
        load Wgu[u_j] and Wd[u_j] once (runtime index; a padded slot's DMA is
        skipped out of bounds)
        gu [R, 2I] = x @ Wgu[u_j]
        h  [R, I]  = act(gu[:, :I]) * gu[:, I:] * Wsel[:, j]
                     (act is silu, or the tanh approximation of GELU)
        y  [R, H] += h @ Wd[u_j]            (PSUM accumulation over slots)

Each routed expert is read once per step, however many rows route to it. The
matmuls are dense over the R rows (a row with weight 0 adds 0), so there is no
token gather or scatter and no padding of tokens to blocks.

Launch with a grid of NC = LNC (2 on Trn2): slot j runs on physical core
j % NC, the two partial outputs are summed with sendrecv, and each core writes
its half of H.

Runtime-bounded tail (static_slots, default off): only slots 0 .. S0 - 1 are
unrolled. The slots S0 .. n_unique - 1 run in a loop whose bound is the unique
count of nonzero_with_count (nl.fori_loop with a register bound), U * NC slots
per iteration. The slots from n_unique up to CAP do not run, so their matmuls
cost nothing. The result is the same: a padded slot adds 0 in both forms. A
PSUM tile cannot be live across the loop, so the tail adds its partial sums
into an SBUF accumulator once per iteration. The weight DMAs of one iteration
do not start before the loop reaches it (the loop body is a scheduling region).

K-major gate_up load (k_major, default off): the hidden index of K tile kt and
partition p is h = p * KT + kt, not h = kt * 128 + p. Partition p of the gate_up
buffer then holds the rows Wgu[e, p * KT : (p + 1) * KT, :], which are
contiguous in HBM: one run of KT * 2I values (16.9 KB at H=3072, I=176) per
partition, not KT runs of 2I values (704 bytes). The x tiles use the same
mapping, so the result is the same up to the order of the fp32 sums. The
weights in HBM do not change.
"""

import nki
import nki.isa as nisa
import nki.language as nl

F32, BF = nl.float32, nl.bfloat16

# Rotating SBUF buffers for the expert weights. More buffers let the weight
# DMAs of later slots run ahead of the matmuls. The ring uses at most
# _WEIGHT_RING_BYTES of each SBUF partition: one buffer is KT * 2I + nI * H
# bf16 values per partition, about 29 KB at H=3072, I=176. With 5 or 6 such
# buffers (146 or 175 KB of the 192 KB partition) the output on Trn2 changed
# from run to run with no compiler error. With 3 or 4 it was exact. The NKI
# simulator does not check SBUF capacity, so it does not show this.
_NUM_WEIGHT_BUFFERS = int(__import__("os").environ.get("VLLM_NEURON_GEMMA4_MOE_DEDUP_NUM_BUFS", "6"))
_WEIGHT_RING_BYTES = 120 * 1024
# VLLM_NEURON_GEMMA4_MOE_DEDUP_FP8_RING=1: size the ring with the real weight
# element size (1 byte for FP8). The default counts 2 bytes, so FP8 weights get
# 4 buffers instead of _NUM_WEIGHT_BUFFERS.
_FP8_RING = __import__("os").environ.get("VLLM_NEURON_GEMMA4_MOE_DEDUP_FP8_RING", "0") == "1"
# Split the gate_up load of each expert into this many DMAs, so the matmuls on
# the first K tiles start before the whole expert has arrived.
_GATE_UP_SPLIT = 2


# Gate activations. "silu" is the default.
_ACTIVATIONS = {"silu": nl.silu, "gelu_tanh": nl.gelu_apprx_tanh}


def _sb(shape, dt=F32):
    return nl.ndarray(shape, dtype=dt, buffer=nl.sbuf)


def moe_dedup_decode_kernel(
    x,
    aff,
    Wgu,
    Wd,
    top_k=8,
    min_unique=0,
    activation="silu",
    signed_aff=False,
    static_slots=None,
    tail_unroll=0,
    k_major=False,
    gu_scale=None,
    d_scale=None,
):
    """Return y [R, H] fp32. See the module docstring.

    min_unique is a lower bound on the unique experts of a call. Slots below
    it are always real, so the buffers that only those slots use need no
    memset. Give top_k when each row routes to top_k distinct experts of aff
    (no EP), and 0 when the columns are a subset of the experts (EP).

    activation is the gate activation: "silu" or "gelu_tanh".
    signed_aff marks a routing weight that can be negative (a learned
    per-expert scale). An expert is then present where aff != 0, not aff > 0.

    static_slots (S0) enables the runtime-bounded tail: None (default) unrolls
    all CAP slots. Otherwise slots 0 .. S0 - 1 (rounded down to a multiple of
    NC) are unrolled and the rest run only up to the unique count.
    tail_unroll (U) is the slots per core in one tail iteration; 0 gives the
    number of weight buffers. A larger U has fewer loop iterations, but the
    last iteration can run up to U * NC - 1 padded slots.

    k_major selects the K-major gate_up load (see the module docstring).
    """
    act_op = _ACTIVATIONS[activation]
    FP8 = gu_scale is not None
    WDT = Wgu.dtype
    R, H = x.shape
    NC = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    E = aff.shape[1]
    I2 = Wgu.shape[2]
    I = I2 // 2
    KT = H // 128
    # Output column chunks of up to 512 (one PSUM bank each). H need not be a
    # multiple of 512: the last chunk is shorter (H = 2816 -> 5 x 512 + 256).
    OCH = [(c, min(512, H - c)) for c in range(0, H, 512)]
    NT = len(OCH)
    CAP = min(top_k * R, E)
    S0 = CAP if static_slots is None else min(CAP, max(0, int(static_slots)) // NC * NC)
    tail = S0 < CAP
    # I may exceed 128 partitions, for example 192 -> [(0, 128), (128, 64)].
    I_TILES = [(o, min(128, I - o)) for o in range(0, I, 128)]

    # All transposes use nc_transpose (the bit-accurate PE transpose). A matmul
    # against an identity sums over the rows, so a NaN or Inf in one row (for
    # example a padded row of the step) would go into every row of the output.

    # The receive buffer of the LNC=2 exchange. The peer core writes it with a
    # remote DMA when it reaches its sendrecv, which can be before this core
    # leaves the slot loop. Write it here, so that it is live for the whole
    # kernel and the allocator cannot give its address to a buffer of the loop.
    if NC > 1:
        HW = H // NC
        peer = _sb((R, HW))
        nisa.memset(peer, 0.0)

    # Rows to partition-major K tiles: xP[p, kt * R + r] = x[r, h(p, kt)], with
    # h = kt * 128 + p, or h = p * KT + kt with k_major (a strided column view).
    xs = _sb((R, H), BF)
    nisa.dma_copy(dst=xs, src=x)
    xP = _sb((128, KT * R), BF)
    for kt in range(KT):
        pt = nl.ndarray((128, R), dtype=BF, buffer=nl.psum)
        xcols = xs[:, kt:H:KT] if k_major else xs[:, kt * 128 : (kt + 1) * 128]
        nisa.nc_transpose(dst=pt, data=xcols)
        nisa.tensor_copy(dst=xP[:, kt * R : (kt + 1) * R], src=pt)

    # Gate_up DMA source of K tiles [c * ksz, (c + 1) * ksz) for the expert at
    # index ref iref. SBUF layout: wgu[p, kt * 2I + col] = Wgu[e, h(p, kt), col].
    def gate_up_src(c, iref):
        if k_major:
            # Partition p: the rows p * KT + c * ksz ... in one contiguous run.
            return Wgu.ap(
                pattern=[[KT * I2, 128], [1, ksz * I2]],
                offset=c * ksz * I2,
                scalar_offset=iref,
                indirect_dim=0,
            )
        return Wgu.ap(
            pattern=[[I2, 128], [128 * I2, ksz], [1, I2]],
            offset=c * ksz * 128 * I2,
            scalar_offset=iref,
            indirect_dim=0,
        )

    # Routing weights, expert presence and the unique expert list.
    dense = _sb((R, E))
    nisa.dma_copy(dst=dense, src=aff)
    dm = _sb((R, E))
    nisa.tensor_scalar(
        dst=dm, data=dense, op0=nl.not_equal if signed_aff else nl.greater, operand0=0.0
    )
    onesr = _sb((R, 1))
    nisa.memset(onesr, 1.0)
    ppr = nl.ndarray((1, E), dtype=F32, buffer=nl.psum)
    nisa.nc_matmul(ppr, onesr, dm)
    pres = _sb((1, E))
    nisa.tensor_copy(dst=pres, src=ppr)
    u = nl.ndarray((1, E + 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.nonzero_with_count(dst=u, src=pres, index_offset=0, padding_val=E)

    # One-hot of the unique list, and Wsel = dense @ onehot  [R, CAP].
    uf = _sb((1, CAP))
    nisa.tensor_copy(dst=uf, src=u[:, 0:CAP])
    ones1 = _sb((1, 128))
    nisa.memset(ones1, 1.0)
    pub = nl.ndarray((128, CAP), dtype=F32, buffer=nl.psum)
    nisa.nc_matmul(pub, ones1, uf)
    ub = _sb((128, CAP))
    nisa.tensor_copy(dst=ub, src=pub)
    EC = min(128, E)
    pws = nl.ndarray((R, CAP), dtype=F32, buffer=nl.psum)
    for h in range(E // EC):
        ioe = _sb((EC, 1))
        nisa.iota(ioe, [[0, 1]], offset=EC * h, channel_multiplier=1)
        oh = _sb((EC, CAP))
        nisa.tensor_scalar(dst=oh, data=ub[0:EC, :], op0=nl.equal, operand0=ioe)
        pdt = nl.ndarray((EC, R), dtype=F32, buffer=nl.psum)
        nisa.nc_transpose(dst=pdt, data=dense[:, h * EC : (h + 1) * EC])
        dT = _sb((EC, R))
        nisa.tensor_copy(dst=dT, src=pdt)
        nisa.nc_matmul(pws, dT, oh)
    if not tail:
        wsel = _sb((R, CAP))
        nisa.tensor_copy(dst=wsel, src=pws)

    # Rotating weight buffers. A padded slot skips its DMA, so a buffer it can
    # reach must hold finite data: zero it once. Slots 0 .. min_unique - 1 are
    # always real, and buffers that only those slots use need no memset.
    buf_bytes = (1 if (FP8 and _FP8_RING) else 2) * (KT * I2 + len(I_TILES) * H)
    num_bufs = max(2, min(_NUM_WEIGHT_BUFFERS, _WEIGHT_RING_BYTES // buf_bytes))
    if tail:
        # Slot k of a tail iteration uses buffer k % num_bufs of the ring, so
        # the tail adds no weight buffers.
        U = tail_unroll if tail_unroll > 0 else num_bufs
        UNC = U * NC
        # Slot columns padded to a whole number of tail iterations. A column
        # past CAP has weight 0 and expert index E (its DMA is skipped).
        CAPP = S0 + -(-(CAP - S0) // UNC) * UNC
        wsel = _sb((R, CAPP))
        nisa.memset(wsel, 0.0)
        nisa.tensor_copy(dst=wsel[:, 0:CAP], src=pws)
        up = nl.ndarray((1, CAPP), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(up, E)
        nisa.tensor_copy(dst=up[:, 0:CAP], src=u[:, 0:CAP])
        cnt = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=cnt, src=u[:, E : E + 1])
    bufs = []
    for bi in range(num_bufs):
        wgu = _sb((128, KT * I2), WDT)
        wd = [_sb((n, H), WDT) for (_, n) in I_TILES]
        # Buffer bi is first used by slot NC * bi + pid. With the tail, a
        # buffer that no static slot uses is first used by a tail slot, which
        # can be padded.
        if NC * bi + NC - 1 >= min_unique or (tail and bi >= S0 // NC):
            nisa.memset(wgu, 0.0)
            for t in wd:
                nisa.memset(t, 0.0)
        bufs.append((wgu, wd))

    py = [nl.ndarray((R, w_), dtype=F32, buffer=nl.psum) for (_, w_) in OCH] if S0 else []
    ksz = KT // _GATE_UP_SPLIT
    for jj in range(S0 // NC):
        j = NC * jj + pid
        wgu, wd = bufs[jj % num_bufs]
        # Wgu[e] is [KT * 128, 2I]. SBUF layout: wgu[p, kt * 2I + c] = Wgu[e, h(p, kt), c].
        iv = u.ap(pattern=[[E + 1, 1], [1, 1]], offset=j)
        for c in range(_GATE_UP_SPLIT):
            nisa.dma_copy(
                dst=wgu[:, c * ksz * I2 : (c + 1) * ksz * I2],
                src=gate_up_src(c, iv),
                oob_mode=nisa.oob_mode.skip,
            )
        for ti, (o, n) in enumerate(I_TILES):
            nisa.dma_copy(
                dst=wd[ti],
                src=Wd.ap(pattern=[[H, n], [1, H]], offset=o * H, scalar_offset=iv, indirect_dim=0),
                oob_mode=nisa.oob_mode.skip,
            )
        if FP8:
            gsc = _sb((R, I2))
            dsc = _sb((R, 1))
            nisa.memset(gsc, 0.0)
            nisa.memset(dsc, 0.0)
            nisa.dma_copy(dst=gsc, src=gu_scale.ap(pattern=[[0, R], [1, I2]], offset=0, scalar_offset=iv, indirect_dim=0),
                          oob_mode=nisa.oob_mode.skip)
            nisa.dma_copy(dst=dsc, src=d_scale.ap(pattern=[[0, R], [1, 1]], offset=0, scalar_offset=iv, indirect_dim=0),
                          oob_mode=nisa.oob_mode.skip)
        if I2 <= 512:
            pgu = nl.ndarray((R, I2), dtype=F32, buffer=nl.psum)
            for kt in range(KT):
                nisa.nc_matmul(pgu, xP[:, kt * R : (kt + 1) * R], wgu[:, kt * I2 : (kt + 1) * I2])
        else:
            # 2I > 512 (TP2: I = 352): PSUM chunks of at most 512 columns.
            pgu = _sb((R, I2))
            for c0 in range(0, I2, 512):
                cw = min(512, I2 - c0)
                pc = nl.ndarray((R, cw), dtype=F32, buffer=nl.psum)
                for kt in range(KT):
                    nisa.nc_matmul(pc, xP[:, kt * R : (kt + 1) * R], wgu[:, kt * I2 + c0 : kt * I2 + c0 + cw])
                nisa.tensor_copy(dst=pgu[:, c0 : c0 + cw], src=pc)
        gu = _sb((R, I2), BF)
        if FP8:
            nisa.tensor_tensor(dst=gu, data1=pgu, data2=gsc, op=nl.multiply)
        else:
            nisa.tensor_copy(dst=gu, src=pgu)
        sg = _sb((R, I), BF)
        nisa.activation(dst=sg, data=gu[:, 0:I], op=act_op)
        hr = _sb((R, I), BF)
        nisa.tensor_tensor(dst=hr, data1=sg, data2=gu[:, I:I2], op=nl.multiply)
        hw = _sb((R, I), BF)
        wcol = wsel[:, j : j + 1]
        if FP8:
            wds = _sb((R, 1))
            nisa.tensor_tensor(dst=wds, data1=wcol, data2=dsc, op=nl.multiply)
            wcol = wds
        nisa.tensor_scalar(dst=hw, data=hr, op0=nl.multiply, operand0=wcol)
        for ti, (o, n) in enumerate(I_TILES):
            ph = nl.ndarray((n, R), dtype=BF, buffer=nl.psum)
            nisa.nc_transpose(dst=ph, data=hw[:, o : o + n])
            hs = _sb((n, R), BF)
            nisa.tensor_copy(dst=hs, src=ph)
            for t, (c0, w_) in enumerate(OCH):
                nisa.nc_matmul(py[t], hs, wd[ti][:, c0 : c0 + w_])

    y = nl.ndarray((R, H), dtype=F32, buffer=nl.shared_hbm)
    ys = _sb((R, H))
    if S0:
        for t, (c0, w_) in enumerate(OCH):
            nisa.tensor_copy(dst=ys[:, c0 : c0 + w_], src=py[t])
    else:
        nisa.memset(ys, 0.0)
    if tail:
        # Tail iterations start at slot iv = S0, S0 + UNC, ... while iv is less
        # than the unique count. Slot iv + NC * k + pid uses buffer k % num_bufs.
        n_unique = nisa.scalar_load(cnt)

        def tail_body(iv):
            uk = nl.ndarray((1, UNC), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_copy(
                dst=uk,
                src=up.ap(
                    pattern=[[CAPP, 1], [1, UNC]], offset=0, scalar_offset=iv, indirect_dim=1
                ),
            )
            wk = _sb((R, UNC))
            nisa.tensor_copy(
                dst=wk,
                src=wsel.ap(
                    pattern=[[CAPP, R], [1, UNC]], offset=0, scalar_offset=iv, indirect_dim=1
                ),
            )
            pyt = [nl.ndarray((R, w_), dtype=F32, buffer=nl.psum) for (_, w_) in OCH]
            for k in range(U):
                col = NC * k + pid
                twgu, twd = bufs[k % num_bufs]
                ix = uk.ap(pattern=[[UNC, 1], [1, 1]], offset=col)
                for c in range(_GATE_UP_SPLIT):
                    nisa.dma_copy(
                        dst=twgu[:, c * ksz * I2 : (c + 1) * ksz * I2],
                        src=gate_up_src(c, ix),
                        oob_mode=nisa.oob_mode.skip,
                    )
                for ti, (o, n) in enumerate(I_TILES):
                    nisa.dma_copy(
                        dst=twd[ti],
                        src=Wd.ap(
                            pattern=[[H, n], [1, H]],
                            offset=o * H,
                            scalar_offset=ix,
                            indirect_dim=0,
                        ),
                        oob_mode=nisa.oob_mode.skip,
                    )
                if FP8:
                    gsc = _sb((R, I2))
                    dsc = _sb((R, 1))
                    nisa.memset(gsc, 0.0)
                    nisa.memset(dsc, 0.0)
                    nisa.dma_copy(dst=gsc, src=gu_scale.ap(pattern=[[0, R], [1, I2]], offset=0, scalar_offset=ix, indirect_dim=0),
                                  oob_mode=nisa.oob_mode.skip)
                    nisa.dma_copy(dst=dsc, src=d_scale.ap(pattern=[[0, R], [1, 1]], offset=0, scalar_offset=ix, indirect_dim=0),
                                  oob_mode=nisa.oob_mode.skip)
                if I2 <= 512:
                    tpgu = nl.ndarray((R, I2), dtype=F32, buffer=nl.psum)
                    for kt in range(KT):
                        nisa.nc_matmul(tpgu, xP[:, kt * R : (kt + 1) * R], twgu[:, kt * I2 : (kt + 1) * I2])
                else:
                    # 2I > 512 (TP2: I = 352): PSUM chunks of at most 512 columns.
                    tpgu = _sb((R, I2))
                    for c0 in range(0, I2, 512):
                        cw = min(512, I2 - c0)
                        pc = nl.ndarray((R, cw), dtype=F32, buffer=nl.psum)
                        for kt in range(KT):
                            nisa.nc_matmul(pc, xP[:, kt * R : (kt + 1) * R], twgu[:, kt * I2 + c0 : kt * I2 + c0 + cw])
                        nisa.tensor_copy(dst=tpgu[:, c0 : c0 + cw], src=pc)
                tgu = _sb((R, I2), BF)
                if FP8:
                    nisa.tensor_tensor(dst=tgu, data1=tpgu, data2=gsc, op=nl.multiply)
                else:
                    nisa.tensor_copy(dst=tgu, src=tpgu)
                tsg = _sb((R, I), BF)
                nisa.activation(dst=tsg, data=tgu[:, 0:I], op=act_op)
                thr = _sb((R, I), BF)
                nisa.tensor_tensor(dst=thr, data1=tsg, data2=tgu[:, I:I2], op=nl.multiply)
                thw = _sb((R, I), BF)
                twcol = wk[:, col : col + 1]
                if FP8:
                    twds = _sb((R, 1))
                    nisa.tensor_tensor(dst=twds, data1=twcol, data2=dsc, op=nl.multiply)
                    twcol = twds
                nisa.tensor_scalar(dst=thw, data=thr, op0=nl.multiply, operand0=twcol)
                for ti, (o, n) in enumerate(I_TILES):
                    tph = nl.ndarray((n, R), dtype=BF, buffer=nl.psum)
                    nisa.nc_transpose(dst=tph, data=thw[:, o : o + n])
                    ths = _sb((n, R), BF)
                    nisa.tensor_copy(dst=ths, src=tph)
                    for t, (c0, w_) in enumerate(OCH):
                        nisa.nc_matmul(pyt[t], ths, twd[ti][:, c0 : c0 + w_])
            for t, (c0, w_) in enumerate(OCH):
                yt = ys[:, c0 : c0 + w_]
                nisa.tensor_tensor(dst=yt, data1=yt, data2=pyt[t], op=nl.add)

        nl.fori_loop(S0, n_unique, tail_body, step=UNC)
    if NC > 1:
        other = 1 - pid
        nisa.sendrecv(
            src=ys[:, nl.ds(other * HW, HW)],
            dst=peer,
            send_to_rank=other,
            recv_from_rank=other,
            pipe_id=0,
        )
        yh = _sb((R, HW))
        nisa.tensor_tensor(dst=yh, data1=ys[:, nl.ds(pid * HW, HW)], data2=peer, op=nl.add)
        nisa.dma_copy(dst=y[:, nl.ds(pid * HW, HW)], src=yh)
    else:
        nisa.dma_copy(dst=y, src=ys)
    return y
