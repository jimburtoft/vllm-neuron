# SPDX-License-Identifier: Apache-2.0
"""Expert-once MoE prefill kernel for one TP rank (Trn2, BF16).

Inputs:
    x    [T, H]      bf16, the post-norm tokens (T a multiple of 128).
    aff  [T, E]      fp32, dense routing weights: the renormalized top-k
                     weights (times any per-expert scale), 0 off the top-k.
    Wgu  [E, H, 2I]  bf16, gate in the first I columns, then up.
    Wd   [E, I, H]   bf16.
Output:
    y    [T, H]      fp32, the partial sum of this rank. The caller reduces it
                     over the TP group.

Algorithm (experts outer, token tiles inner):
    for each expert e (static order):
        load Wgu[e] and Wd[e] once into a rotating SBUF buffer
        for each 128-token tile t:
            gu [128, 2I] = x_t @ Wgu[e]
            h  [128, I]  = act(gu[:, :I]) * gu[:, I:]
            acc_t [128, H] += aff[t, e] * (h @ Wd[e])   (PSUM, scaled and
                                                         added into SBUF fp32)
    y_t = acc_t

The matmuls are dense over each token tile: a token with weight 0 for e adds
0. There is no token gather, no padding of tokens to blocks, and each expert's
weights are read once per call, however many tokens route to it. The cost is
dense compute: 2 * T * E * 3 * H * I FLOPs (E / top_k times the routed FLOPs).

With skip_absent=True the weight DMA of an expert that no token of this core
routes to is skipped at runtime (its index is pushed out of bounds, as in
moe_dedup_decode_kernel). Its matmuls still run, on the stale (finite) data of
the buffer, with weight 0. Per (expert, tile) compute is not skipped: at 128
tokens x top-8 of 128 experts a tile has an expert empty with probability
(1 - 8/128)^128 ~ 3e-4, and a runtime branch would stop the scheduler from
overlapping the next expert's work.

LNC=2 (grid of NC = 2): "experts" split -- each core takes every other
expert for all tokens, and the two partial outputs are summed with sendrecv;
each core then writes its half of H. Each expert is read once in total. It
needs a peer buffer of T * H / 2 fp32, so it fits SBUF only for small T.
"tokens" split -- each core takes T / NC tokens and all experts; each core
reads all expert weights (2x the HBM bytes) but there is no exchange. "auto"
takes "experts" when it fits the SBUF budget, else "tokens".

SBUF budget: the sum of the buffers per partition is asserted to be at most
_SBUF_BUDGET_BYTES. moe_dedup_decode_kernel showed on Trn2 that buffers past
~146 KB per partition gave run-to-run differences with no compiler error, and
the NKI simulator does not check SBUF capacity.
"""

import nki
import nki.isa as nisa
import nki.language as nl

F32, BF = nl.float32, nl.bfloat16

# Hard limit: the sum of all buffers per partition (asserted).
_SBUF_BUDGET_BYTES = 160 * 1024
# Soft target that sizes the weight ring: buffers past 2 are added only while
# the total stays at or below it. moe_dedup_decode_kernel was exact on Trn2 at
# ~122 KB per partition and changed from run to run at ~146 KB.
_SBUF_TARGET_BYTES = 128 * 1024
# Upper bound of the rotating expert-weight buffers (2 minimum).
_NUM_WEIGHT_BUFFERS = 4
# Split the gate_up load of each expert into this many DMAs.
_GATE_UP_SPLIT = 2

_ACTIVATIONS = {"silu": nl.silu, "gelu_tanh": nl.gelu_apprx_tanh}


def _sb(shape, dt=F32):
    return nl.ndarray(shape, dtype=dt, buffer=nl.sbuf)


def _plan_bytes(T, H, E, I, nc, split):
    """Fixed SBUF bytes per partition and one weight buffer's bytes."""
    NTT = T // 128
    KT = H // 128
    I2 = 2 * I
    n_it = -(-I // 128)
    my_tiles = NTT // nc if split == "tokens" else NTT
    TM = my_tiles * 128
    fixed = KT * TM * 2  # xP, bf16
    fixed += my_tiles * H * 4  # acc, fp32
    fixed += my_tiles * E * 4  # routing weights per tile, fp32
    fixed += E * 4  # presence mask (one tile at a time)
    fixed += H * 2  # x staging tile, bf16
    fixed += 2 * (2 * I * 2 + n_it * 128 * 2)  # sg, hr, hs (2 in flight)
    fixed += 6 * E * 4  # presence / index rows (partition 0)
    if split == "experts":
        fixed += NTT * (H // nc) * 4  # peer receive buffer
    buf = 2 * (KT * I2 + n_it * H)
    return fixed, buf


def sbuf_plan(T, H, E, I, nc=1, split="auto"):
    """Return (split, num_weight_buffers, fixed_bytes, buffer_bytes) per partition.

    split "auto" takes "experts" on a grid of 2 when it fits the budget (each
    expert's weights are read once in total), else "tokens" (each core reads
    all experts). Raises AssertionError when nothing fits 2 weight buffers.
    """
    NTT = T // 128
    if nc == 1:
        cands = ["none"]
    elif split == "auto":
        cands = ["experts"] + (["tokens"] if NTT % nc == 0 else [])
    else:
        cands = [split]
    if "tokens" in cands and NTT % nc != 0:
        raise ValueError(f"tokens split needs the {NTT} token tiles divisible by {nc}")
    msg = []
    for sp in cands:
        fixed, buf = _plan_bytes(T, H, E, I, nc, sp)
        if fixed + 2 * buf <= _SBUF_BUDGET_BYTES:
            nb = max(2, min(_NUM_WEIGHT_BUFFERS, (_SBUF_TARGET_BYTES - fixed) // buf))
            assert fixed + nb * buf <= _SBUF_BUDGET_BYTES
            return sp, nb, fixed, buf
        msg.append(f"{sp}: fixed {fixed} B + 2 x {buf} B")
    raise AssertionError(
        f"SBUF budget {_SBUF_BUDGET_BYTES} B per partition exceeded (T={T}, H={H}, "
        f"E={E}, I={I}, nc={nc}): " + "; ".join(msg)
    )


def moe_expert_once_prefill_kernel(
    x, aff, Wgu, Wd, activation="gelu_tanh", signed_aff=True, skip_absent=False,
    split="auto",
):
    """Return y [T, H] fp32. See the module docstring.

    activation: "silu" or "gelu_tanh".
    signed_aff: an expert is present where aff != 0 (a learned per-expert scale
        can make a weight negative), not where aff > 0. Used by skip_absent.
    skip_absent: skip the weight DMA of experts with no token on this core.
    split: "auto", "tokens" or "experts" (LNC=2 work split, see the docstring).
    """
    act_op = _ACTIVATIONS[activation]
    T, H = x.shape
    NC = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    E = aff.shape[1]
    I2 = Wgu.shape[2]
    I = I2 // 2
    KT = H // 128
    NT = H // 512
    assert T % 128 == 0 and H % 512 == 0
    NTT = T // 128
    I_TILES = [(o, min(128, I - o)) for o in range(0, I, 128)]
    split, num_bufs, _, _ = sbuf_plan(T, H, E, I, NC, split)

    if split == "tokens":
        per = NTT // NC
        tiles = list(range(pid * per, (pid + 1) * per))
        experts = list(range(E))
    elif split == "experts":
        tiles = list(range(NTT))
        experts = list(range(pid, E, NC))
    else:
        tiles = list(range(NTT))
        experts = list(range(E))
    MT = len(tiles)
    TM = MT * 128

    # The LNC=2 receive buffer is written by the peer core whenever it reaches
    # its sendrecv. Allocate and write it first, so that it is live for the
    # whole kernel and no buffer of the expert loop shares its address.
    if split == "experts":
        HW = H // NC
        peer = _sb((128, NTT, HW))
        nisa.memset(peer, 0.0)

    # Tokens to partition-major K tiles: xP[p, kt * TM + l * 128 + r] = x[tiles[l] * 128 + r, kt * 128 + p].
    # nc_transpose (bit-accurate) keeps a NaN or Inf of one token in its own row.
    xP = _sb((128, KT * TM), BF)
    for l, t in enumerate(tiles):
        xs = _sb((128, H), BF)
        nisa.dma_copy(dst=xs, src=x[t * 128 : (t + 1) * 128, :])
        for kt in range(KT):
            pt = nl.ndarray((128, 128), dtype=BF, buffer=nl.psum)
            nisa.nc_transpose(dst=pt, data=xs[:, kt * 128 : (kt + 1) * 128])
            nisa.tensor_copy(dst=xP[:, kt * TM + l * 128 : kt * TM + (l + 1) * 128], src=pt)

    # Routing weights per tile (tokens on partitions); column e is the
    # per-token scale of expert e.
    affs = []
    for l, t in enumerate(tiles):
        a = _sb((128, E))
        nisa.dma_copy(dst=a, src=aff[t * 128 : (t + 1) * 128, :])
        affs.append(a)

    # Runtime weight index per expert: e if any token of this core routes to
    # it, else E (out of bounds: the DMA is skipped).
    if skip_absent:
        ones = _sb((128, 1))
        nisa.memset(ones, 1.0)
        ppr = nl.ndarray((1, E), dtype=F32, buffer=nl.psum)
        for l in range(MT):
            dm = _sb((128, E))
            nisa.tensor_scalar(
                dst=dm, data=affs[l], op0=nl.not_equal if signed_aff else nl.greater, operand0=0.0
            )
            nisa.nc_matmul(ppr, ones, dm)
        pres = _sb((1, E))
        nisa.tensor_copy(dst=pres, src=ppr)
        io = _sb((1, E))
        nisa.iota(io, [[1, E]], offset=0)
        rem = _sb((1, E))  # E - e
        nisa.tensor_scalar(dst=rem, data=io, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=float(E))
        absent = _sb((1, E))
        nisa.tensor_scalar(dst=absent, data=pres, op0=nl.equal, operand0=0.0)
        shift = _sb((1, E))
        nisa.tensor_tensor(dst=shift, data1=absent, data2=rem, op=nl.multiply)
        idxf = _sb((1, E))
        nisa.tensor_tensor(dst=idxf, data1=io, data2=shift, op=nl.add)
        idx = nl.ndarray((1, E), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=idx, src=idxf)

    # Rotating weight buffers. With skip_absent a skipped DMA leaves the
    # previous contents, which must be finite: zero each buffer once.
    bufs = []
    for bi in range(num_bufs):
        wgu = _sb((128, KT * I2), BF)
        wd = [_sb((n, H), BF) for (_, n) in I_TILES]
        if skip_absent:
            nisa.memset(wgu, 0.0)
            for w in wd:
                nisa.memset(w, 0.0)
        bufs.append((wgu, wd))

    acc = _sb((128, MT, H))
    ksz = KT // _GATE_UP_SPLIT
    for i, e in enumerate(experts):
        wgu, wd = bufs[i % num_bufs]
        # SBUF layout: wgu[p, kt * 2I + c] = Wgu[e, kt * 128 + p, c].
        for c in range(_GATE_UP_SPLIT):
            if skip_absent:
                src = Wgu.ap(
                    pattern=[[I2, 128], [128 * I2, ksz], [1, I2]],
                    offset=c * ksz * 128 * I2,
                    scalar_offset=idx.ap(pattern=[[E, 1], [1, 1]], offset=e),
                    indirect_dim=0,
                )
                nisa.dma_copy(
                    dst=wgu[:, c * ksz * I2 : (c + 1) * ksz * I2], src=src,
                    oob_mode=nisa.oob_mode.skip,
                )
            else:
                src = Wgu.ap(
                    pattern=[[I2, 128], [128 * I2, ksz], [1, I2]],
                    offset=e * H * I2 + c * ksz * 128 * I2,
                )
                nisa.dma_copy(dst=wgu[:, c * ksz * I2 : (c + 1) * ksz * I2], src=src)
        for ti, (o, n) in enumerate(I_TILES):
            if skip_absent:
                nisa.dma_copy(
                    dst=wd[ti],
                    src=Wd.ap(
                        pattern=[[H, n], [1, H]], offset=o * H,
                        scalar_offset=idx.ap(pattern=[[E, 1], [1, 1]], offset=e),
                        indirect_dim=0,
                    ),
                    oob_mode=nisa.oob_mode.skip,
                )
            else:
                nisa.dma_copy(
                    dst=wd[ti], src=Wd.ap(pattern=[[H, n], [1, H]], offset=e * I * H + o * H)
                )

        for l in range(MT):
            pgu = nl.ndarray((128, I2), dtype=F32, buffer=nl.psum)
            for kt in range(KT):
                nisa.nc_matmul(
                    pgu,
                    xP[:, kt * TM + l * 128 : kt * TM + (l + 1) * 128],
                    wgu[:, kt * I2 : (kt + 1) * I2],
                )
            # The activation reads the gate from PSUM, and the product with up
            # reads up from PSUM: no PSUM -> SBUF copy of gate_up.
            sg = _sb((128, I), BF)
            nisa.activation(dst=sg, data=pgu[:, 0:I], op=act_op)
            hr = _sb((128, I), BF)
            nisa.tensor_tensor(dst=hr, data1=sg, data2=pgu[:, I:I2], op=nl.multiply)
            py = [nl.ndarray((128, 512), dtype=F32, buffer=nl.psum) for _ in range(NT)]
            for ti, (o, n) in enumerate(I_TILES):
                ph = nl.ndarray((n, 128), dtype=BF, buffer=nl.psum)
                nisa.nc_transpose(dst=ph, data=hr[:, o : o + n])
                hs = _sb((n, 128), BF)
                nisa.tensor_copy(dst=hs, src=ph)
                for t in range(NT):
                    nisa.nc_matmul(py[t], hs, wd[ti][:, t * 512 : (t + 1) * 512])
            # POST_SCALE: the routing weight of each token (one per partition)
            # is applied in fp32 while the PSUM is added into the accumulator.
            w = affs[l][:, e : e + 1]
            for t in range(NT):
                dst = acc[:, l, t * 512 : (t + 1) * 512]
                if i == 0:
                    nisa.tensor_scalar(dst=dst, data=py[t], op0=nl.multiply, operand0=w)
                else:
                    nisa.scalar_tensor_tensor(
                        dst=dst, data=py[t], op0=nl.multiply, operand0=w, op1=nl.add, operand1=dst
                    )

    y = nl.ndarray((T, H), dtype=F32, buffer=nl.shared_hbm)
    if split == "experts":
        other = 1 - pid
        nisa.sendrecv(
            src=acc[:, :, nl.ds(other * HW, HW)],
            dst=peer,
            send_to_rank=other,
            recv_from_rank=other,
            pipe_id=0,
        )
        nisa.tensor_tensor(dst=peer, data1=acc[:, :, nl.ds(pid * HW, HW)], data2=peer, op=nl.add)
        nisa.dma_copy(
            dst=y.ap(pattern=[[H, 128], [128 * H, NTT], [1, HW]], offset=pid * HW), src=peer
        )
    else:
        for l, t in enumerate(tiles):
            nisa.dma_copy(dst=y[t * 128 : (t + 1) * 128, :], src=acc[:, l, :])
    return y
