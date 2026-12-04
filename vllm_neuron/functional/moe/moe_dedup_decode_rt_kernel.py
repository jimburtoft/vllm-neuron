# SPDX-License-Identifier: Apache-2.0
"""Unique-expert MoE decode kernel with row tiles (R > 128), for one TP rank (Trn2, BF16).

Same math as moe_dedup_decode_kernel.py, for R up to 128 * RT rows. The rows are
split into RT row tiles of up to 128 rows. Each unique expert's weights are loaded
once per step (as in the 128-row kernel); its matmuls run once per row tile. The
output of each row tile accumulates in SBUF (fp32), because the PSUM banks of more
than one row tile do not fit at the same time.

Inputs / output as moe_dedup_decode_kernel, with R = any multiple of RT <= 128 * RT.
No runtime-bounded tail (static_slots): every slot of CAP = min(top_k * R, E) runs.
At R >= 16 and top_k = 8, CAP = E = 128, so this is all experts, each read once.

Down projection, packed tails: with I = 128 + IT (IT <= 64, e.g. 176 = 128 + 48)
the two experts of a slot pair share one contraction tile for their IT-row tails,
[h0_tail | h1_tail] @ [Wd0_tail ; Wd1_tail], which is exact because the output
sums over the experts. A pair runs 3 down contraction tiles instead of 4 (the
48-row tile alone used 37 % of the PE array). Measured on Trn2 at the Gemma4 TP4
rank shapes: 966 -> 805 us at R=256, 2328 -> 1810 us at R=512.

h_valid (the real hidden size when H is zero-padded, 2816 of 3072) skips the
zero K tiles of gate_up and the zero output columns of down: 805 -> 762 us at R=256.
"""

import nki
import nki.isa as nisa
import nki.language as nl

F32, BF = nl.float32, nl.bfloat16
_WEIGHT_RING_BYTES = 96 * 1024
_NUM_WEIGHT_BUFFERS = 4
_ACTIVATIONS = {"silu": nl.silu, "gelu_tanh": nl.gelu_apprx_tanh}


def _sb(shape, dt=F32):
    return nl.ndarray(shape, dtype=dt, buffer=nl.sbuf)


def moe_dedup_decode_rt_kernel(
    x, aff, Wgu, Wd, top_k=8, min_unique=0, activation="silu", signed_aff=False, h_valid=0,
    gu_scale=None, d_scale=None, x_fp8=False,
):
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
    NT = H // 512
    # h_valid: the real hidden size when H is zero-padded (2816 of 3072). The
    # padded K tiles of gate_up and the padded output columns of down are zero /
    # dropped by the caller, so their matmuls are skipped (exact).
    HV = H if not h_valid else int(h_valid)
    assert HV % 128 == 0 and HV <= H
    KTV = HV // 128
    OT = [(t * 512, min(512, HV - t * 512)) for t in range(-(-HV // 512))]
    RT = -(-R // 128)
    TR = R // RT
    assert TR * RT == R and TR <= 128, f"R={R} must split into {RT} equal tiles <= 128"
    CAP = min(top_k * R, E)
    I_TILES = [(o, min(128, I - o)) for o in range(0, I, 128)]

    if NC > 1:
        HW = H // NC
        peers = []
        for rt in range(RT):
            pr = _sb((TR, HW))
            nisa.memset(pr, 0.0)
            peers.append(pr)

    # Per row tile: x transposed to K tiles, the dense routing weights.
    xPs, denses = [], []
    pres_ps = nl.ndarray((1, E), dtype=F32, buffer=nl.psum)
    onesr = _sb((TR, 1))
    nisa.memset(onesr, 1.0)
    # x_fp8 (FP8 experts only): gate/up runs FP8 x FP8 in double_row mode (two K
    # tiles per matmul). x is quantized per row: xq = x * 240 / amax_row(|x|);
    # the gate/up output row is rescaled by amax_row / 240 with the column scales.
    DR = bool(x_fp8) and FP8
    xscs = []
    for rt in range(RT):
        xs = _sb((TR, H), BF)
        nisa.dma_copy(dst=xs, src=x[rt * TR : (rt + 1) * TR, :])
        if DR:
            # |x| and its row max in one ACT instruction; scale on ACT (per-row scale operand).
            xa = _sb((TR, H), BF)
            amx = _sb((TR, 1))
            nisa.activation(dst=xa, op=nl.abs, data=xs)
            nisa.tensor_reduce(dst=amx, op=nl.maximum, data=xa, axis=1)
            nisa.tensor_scalar(dst=amx, data=amx, op0=nl.maximum, operand0=1e-6)
            inv = _sb((TR, 1))
            nisa.reciprocal(dst=inv, data=amx)
            nisa.tensor_scalar(dst=inv, data=inv, op0=nl.multiply, operand0=240.0)
            xsc = _sb((TR, 1))
            nisa.tensor_scalar(dst=xsc, data=amx, op0=nl.multiply, operand0=1.0 / 240.0)
            xscs.append(xsc)
            xq = _sb((TR, H), BF)
            nisa.activation(dst=xq, op=nl.copy, data=xs, scale=inv)
            xs = xq
        xP = _sb((128, KT * TR), nl.float8_e4m3 if DR else BF)
        for kt in range(KT):
            pt = nl.ndarray((128, TR), dtype=BF, buffer=nl.psum)
            nisa.nc_transpose(dst=pt, data=xs[:, kt * 128 : (kt + 1) * 128])
            nisa.tensor_copy(dst=xP[:, kt * TR : (kt + 1) * TR], src=pt)
        xPs.append(xP)
        dense = _sb((TR, E))
        nisa.dma_copy(dst=dense, src=aff[rt * TR : (rt + 1) * TR, :])
        denses.append(dense)
        dm = _sb((TR, E))
        nisa.tensor_scalar(
            dst=dm, data=dense, op0=nl.not_equal if signed_aff else nl.greater, operand0=0.0
        )
        nisa.nc_matmul(pres_ps, onesr, dm)  # accumulates over row tiles
    pres = _sb((1, E))
    nisa.tensor_copy(dst=pres, src=pres_ps)
    u = nl.ndarray((1, E + 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.nonzero_with_count(dst=u, src=pres, index_offset=0, padding_val=E)

    uf = _sb((1, CAP))
    nisa.tensor_copy(dst=uf, src=u[:, 0:CAP])
    ones1 = _sb((1, 128))
    nisa.memset(ones1, 1.0)
    pub = nl.ndarray((128, CAP), dtype=F32, buffer=nl.psum)
    nisa.nc_matmul(pub, ones1, uf)
    ub = _sb((128, CAP))
    nisa.tensor_copy(dst=ub, src=pub)
    EC = min(128, E)
    wsels = []
    for rt in range(RT):
        pws = nl.ndarray((TR, CAP), dtype=F32, buffer=nl.psum)
        for h in range(E // EC):
            ioe = _sb((EC, 1))
            nisa.iota(ioe, [[0, 1]], offset=EC * h, channel_multiplier=1)
            oh = _sb((EC, CAP))
            nisa.tensor_scalar(dst=oh, data=ub[0:EC, :], op0=nl.equal, operand0=ioe)
            pdt = nl.ndarray((EC, TR), dtype=F32, buffer=nl.psum)
            nisa.nc_transpose(dst=pdt, data=denses[rt][:, h * EC : (h + 1) * EC])
            dT = _sb((EC, TR))
            nisa.tensor_copy(dst=dT, src=pdt)
            nisa.nc_matmul(pws, dT, oh)
        ws = _sb((TR, CAP))
        nisa.tensor_copy(dst=ws, src=pws)
        wsels.append(ws)

    # Down projection, packed: I = IM + IT (176 = 128 + 48). The experts of a
    # pair (slots 2q, 2q+1 of this core) share one contraction tile for their
    # IT-row tails: [h0_tail | h1_tail] @ [Wd0_tail ; Wd1_tail] = h0_tail @ Wd0_tail
    # + h1_tail @ Wd1_tail, which is exact because y sums over the experts.
    # A pair then needs 3 down contraction tiles instead of 4. Each stationary
    # stays loaded for all NT output tiles (NT PSUM accumulators).
    # IM = whole 128-row tiles of I, IT = the tail (176 = 128 + 48, TP2: 352 = 256 + 96).
    # The tails of a slot pair share one tile when 2 * IT <= 128 (PACK); otherwise
    # each expert's tail is its own tile.
    IM = I // 128 * 128
    IT = I - IM
    MT = [(o, 128) for o in range(0, IM, 128)]
    PACK = 0 < IT and 2 * IT <= 128
    assert IM >= 128 and (CAP // NC) % 2 == 0, (I, CAP, NC)
    eb_bytes = 2 * (KT * I2 + H * len(MT)) + (0 if PACK else 2 * IT * H)
    num_bufs = max(2, min(_NUM_WEIGHT_BUFFERS, (_WEIGHT_RING_BYTES - 2 * 2 * H) // eb_bytes))
    ebufs = []
    for bi in range(num_bufs):
        wgu = _sb((128, KT * I2), WDT)
        wdm = [_sb((128, H), WDT) for _ in MT]
        wdt = _sb((IT, H), WDT) if (IT and not PACK) else None
        if NC * bi + NC - 1 >= min_unique:
            nisa.memset(wgu, 0.0)
            for t_ in wdm:
                nisa.memset(t_, 0.0)
            if wdt is not None:
                nisa.memset(wdt, 0.0)
        ebufs.append((wgu, wdm, wdt))
    tbufs = []
    for qb in range(2 if PACK else 0):
        tb = _sb((2 * IT, H), WDT)
        if NC * (2 * qb + 1) + NC - 1 >= min_unique:
            nisa.memset(tb, 0.0)
        tbufs.append(tb)

    yss = []
    for rt in range(RT):
        ys = _sb((TR, H))
        nisa.memset(ys, 0.0)
        yss.append(ys)

    for q in range(CAP // NC // 2):
        tb = tbufs[q % 2] if PACK else None
        pq = []
        for sl in range(2):
            jj = 2 * q + sl
            j = NC * jj + pid
            wgu, wdm, wdt = ebufs[jj % num_bufs]
            iv = u.ap(pattern=[[E + 1, 1], [1, 1]], offset=j)
            nisa.dma_copy(
                dst=wgu[:, 0 : KTV * I2],
                src=Wgu.ap(
                    pattern=[[I2, 128], [128 * I2, KTV], [1, I2]],
                    offset=0,
                    scalar_offset=iv,
                    indirect_dim=0,
                ),
                oob_mode=nisa.oob_mode.skip,
            )
            for mi, (o, n) in enumerate(MT):
                nisa.dma_copy(
                    dst=wdm[mi],
                    src=Wd.ap(pattern=[[H, n], [1, H]], offset=o * H, scalar_offset=iv, indirect_dim=0),
                    oob_mode=nisa.oob_mode.skip,
                )
            if IT:
                nisa.dma_copy(
                    dst=tb[sl * IT : (sl + 1) * IT, :] if PACK else wdt,
                    src=Wd.ap(pattern=[[H, IT], [1, H]], offset=IM * H, scalar_offset=iv, indirect_dim=0),
                    oob_mode=nisa.oob_mode.skip,
                )
            if FP8:
                # Per-slot dequant scales. A padded slot (DMA skipped) keeps the
                # memset zeros; its routing weight is 0 too.
                gsc = _sb((TR, I2))
                dsc = _sb((TR, 1))
                nisa.memset(gsc, 0.0)
                nisa.memset(dsc, 0.0)
                nisa.dma_copy(
                    dst=gsc,
                    src=gu_scale.ap(pattern=[[0, TR], [1, I2]], offset=0, scalar_offset=iv, indirect_dim=0),
                    oob_mode=nisa.oob_mode.skip,
                )
                nisa.dma_copy(
                    dst=dsc,
                    src=d_scale.ap(pattern=[[0, TR], [1, 1]], offset=0, scalar_offset=iv, indirect_dim=0),
                    oob_mode=nisa.oob_mode.skip,
                )
                pq.append((wgu, wdm, j, gsc, dsc, wdt))
            else:
                pq.append((wgu, wdm, j, None, None, wdt))
        for rt in range(RT):
            xP = xPs[rt]
            stats, movs = [], []
            hcat = _sb((TR, 2 * IT), BF) if PACK else None
            for sl, (wgu, wdm, j, gsc, dsc, wdt) in enumerate(pq):
                if DR and I2 <= 512:
                    pgu = nl.ndarray((TR, I2), dtype=F32, buffer=nl.psum)
                    for k2 in range(KTV // 2):
                        st2 = xP[:, 2 * k2 * TR : (2 * k2 + 2) * TR].reshape((128, 2, TR))
                        mv2 = wgu[:, 2 * k2 * I2 : (2 * k2 + 2) * I2].reshape((128, 2, I2))
                        nisa.nc_matmul(pgu, st2, mv2, perf_mode=nisa.matmul_perf_mode.double_row)
                    if KTV % 2:
                        kt = KTV - 1
                        nisa.nc_matmul(pgu, xP[:, kt * TR : (kt + 1) * TR], wgu[:, kt * I2 : (kt + 1) * I2])
                elif I2 <= 512:
                    pgu = nl.ndarray((TR, I2), dtype=F32, buffer=nl.psum)
                    for kt in range(KTV):
                        nisa.nc_matmul(pgu, xP[:, kt * TR : (kt + 1) * TR], wgu[:, kt * I2 : (kt + 1) * I2])
                else:
                    # 2I > 512 (TP2: I = 352): PSUM chunks of at most 512 columns.
                    pgu = _sb((TR, I2))
                    for c0 in range(0, I2, 512):
                        cw = min(512, I2 - c0)
                        pc = nl.ndarray((TR, cw), dtype=F32, buffer=nl.psum)
                        for kt in range(KTV):
                            nisa.nc_matmul(pc, xP[:, kt * TR : (kt + 1) * TR], wgu[:, kt * I2 + c0 : kt * I2 + c0 + cw])
                        nisa.tensor_copy(dst=pgu[:, c0 : c0 + cw], src=pc)
                gu = _sb((TR, I2), BF)
                if DR:
                    nisa.scalar_tensor_tensor(
                        dst=gu, data=pgu, op0=nl.multiply, operand0=xscs[rt], op1=nl.multiply, operand1=gsc
                    )
                elif FP8:
                    nisa.tensor_tensor(dst=gu, data1=pgu, data2=gsc, op=nl.multiply)
                else:
                    nisa.tensor_copy(dst=gu, src=pgu)
                sg = _sb((TR, I), BF)
                nisa.activation(dst=sg, data=gu[:, 0:I], op=act_op)
                hw = _sb((TR, I), BF)
                wcol = wsels[rt][:, j : j + 1]
                if FP8:
                    wds = _sb((TR, 1))
                    nisa.tensor_tensor(dst=wds, data1=wcol, data2=dsc, op=nl.multiply)
                    wcol = wds
                # hw = (act(gate) * w) * up in one instruction (was two passes).
                nisa.scalar_tensor_tensor(
                    dst=hw, data=sg, op0=nl.multiply, operand0=wcol, op1=nl.multiply, operand1=gu[:, I:I2]
                )
                for mi, (o, n) in enumerate(MT):
                    ph = nl.ndarray((n, TR), dtype=BF, buffer=nl.psum)
                    nisa.nc_transpose(dst=ph, data=hw[:, o : o + n])
                    hm = _sb((n, TR), BF)
                    nisa.tensor_copy(dst=hm, src=ph)
                    stats.append(hm)
                    movs.append(wdm[mi])
                if IT and PACK:
                    nisa.tensor_copy(dst=hcat[:, sl * IT : (sl + 1) * IT], src=hw[:, IM:I])
                elif IT:
                    ph = nl.ndarray((IT, TR), dtype=BF, buffer=nl.psum)
                    nisa.nc_transpose(dst=ph, data=hw[:, IM:I])
                    hq = _sb((IT, TR), BF)
                    nisa.tensor_copy(dst=hq, src=ph)
                    stats.append(hq)
                    movs.append(wdt)
            if IT and PACK:
                pht = nl.ndarray((2 * IT, TR), dtype=BF, buffer=nl.psum)
                nisa.nc_transpose(dst=pht, data=hcat)
                ht = _sb((2 * IT, TR), BF)
                nisa.tensor_copy(dst=ht, src=pht)
                stats.append(ht)
                movs.append(tb)
            pys = [nl.ndarray((TR, w), dtype=F32, buffer=nl.psum) for (_, w) in OT]
            for ti in range(len(stats)):
                for t, (o, w) in enumerate(OT):
                    nisa.nc_matmul(pys[t], stats[ti], movs[ti][:, o : o + w])
            for t, (o, w) in enumerate(OT):
                yt = yss[rt][:, o : o + w]
                nisa.tensor_tensor(dst=yt, data1=yt, data2=pys[t], op=nl.add)

    y = nl.ndarray((R, H), dtype=F32, buffer=nl.shared_hbm)
    for rt in range(RT):
        ys = yss[rt]
        if NC > 1:
            other = 1 - pid
            nisa.sendrecv(
                src=ys[:, nl.ds(other * HW, HW)],
                dst=peers[rt],
                send_to_rank=other,
                recv_from_rank=other,
                pipe_id=rt,
            )
            yh = _sb((TR, HW))
            nisa.tensor_tensor(dst=yh, data1=ys[:, nl.ds(pid * HW, HW)], data2=peers[rt], op=nl.add)
            nisa.dma_copy(dst=y[rt * TR : (rt + 1) * TR, nl.ds(pid * HW, HW)], src=yh)
        else:
            nisa.dma_copy(dst=y[rt * TR : (rt + 1) * TR, :], src=ys)
    return y
