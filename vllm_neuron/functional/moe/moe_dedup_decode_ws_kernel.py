# SPDX-License-Identifier: Apache-2.0
"""Unique-expert MoE decode kernel, weights stationary (R in 129..512 rows), one TP rank (Trn2, BF16).

Same math as moe_dedup_decode_kernel.py. The row-tiled kernel
(moe_dedup_decode_rt_kernel.py) runs each expert's matmuls once per 128-row tile
with the activations stationary, so at 512 rows an expert costs 4 x 24
LDWEIGHTS + 4 x 24 matmuls (gate/up) and as many again for down. Here the expert
weights are stationary and all R rows move (moving free size R <= 512):

  gate/up:  guT[2I, R]  = sum_kt  Wgu[kt-tile, c-tile]^T  @  xT[kt-tile, R]
            (stationary [128 K, <=128 cols of 2I], moving [128 K, R])
  act:      hT[I, R]    = act(guT[:I]) * guT[I:] * wselT[e, R]   (I on partitions)
  down:     y[R, H]    += hT^T @ Wd                 (stationary hT [I-tile, R<=128 tile],
                                                      moving Wd [I-tile, 512])

so each weight tile is loaded into the array once per expert, whatever R is. The
down matmul keeps the R tiles on the stationary side (H is the long dim).
Inputs / output as moe_dedup_decode_rt_kernel. No runtime-bounded tail.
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


def moe_dedup_decode_ws_kernel(
    x, aff, Wgu, Wd, top_k=8, min_unique=0, activation="silu", signed_aff=False
):
    act_op = _ACTIVATIONS[activation]
    R, H = x.shape
    NC = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    E = aff.shape[1]
    I2 = Wgu.shape[2]
    I = I2 // 2
    KT = H // 128
    NT = H // 512
    RT = -(-R // 128)
    TR = R // RT
    assert TR * RT == R and TR <= 128 and R <= 512, f"R={R}"
    CAP = min(top_k * R, E)
    I_TILES = [(o, min(128, I - o)) for o in range(0, I, 128)]

    if NC > 1:
        HW = H // NC
        peers = []
        for rt in range(RT):
            pr = _sb((TR, HW))
            nisa.memset(pr, 0.0)
            peers.append(pr)

    # xT: [128, KT * R]  (K on partitions, all rows on the free axis)
    xT = _sb((128, KT * R), BF)
    denses = []
    pres_ps = nl.ndarray((1, E), dtype=F32, buffer=nl.psum)
    onesr = _sb((TR, 1))
    nisa.memset(onesr, 1.0)
    for rt in range(RT):
        xs = _sb((TR, H), BF)
        nisa.dma_copy(dst=xs, src=x[rt * TR : (rt + 1) * TR, :])
        for kt in range(KT):
            pt = nl.ndarray((128, TR), dtype=BF, buffer=nl.psum)
            nisa.nc_transpose(dst=pt, data=xs[:, kt * 128 : (kt + 1) * 128])
            nisa.tensor_copy(dst=xT[:, kt * R + rt * TR : kt * R + (rt + 1) * TR], src=pt)
        dense = _sb((TR, E))
        nisa.dma_copy(dst=dense, src=aff[rt * TR : (rt + 1) * TR, :])
        denses.append(dense)
        dm = _sb((TR, E))
        nisa.tensor_scalar(
            dst=dm, data=dense, op0=nl.not_equal if signed_aff else nl.greater, operand0=0.0
        )
        nisa.nc_matmul(pres_ps, onesr, dm)
    pres = _sb((1, E))
    nisa.tensor_copy(dst=pres, src=pres_ps)
    u = nl.ndarray((1, E + 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.nonzero_with_count(dst=u, src=pres, index_offset=0, padding_val=E)

    # wselT [CAP, R]: routing weight of slot j for each row (slot on partitions).
    uf = _sb((1, CAP))
    nisa.tensor_copy(dst=uf, src=u[:, 0:CAP])
    ones1 = _sb((1, 128))
    nisa.memset(ones1, 1.0)
    pub = nl.ndarray((128, CAP), dtype=F32, buffer=nl.psum)
    nisa.nc_matmul(pub, ones1, uf)
    ub = _sb((128, CAP))
    nisa.tensor_copy(dst=ub, src=pub)
    EC = min(128, E)
    # wsel rows per tile [TR, CAP] (as rt kernel), then build per-slot row vectors
    # wselT_j [1, R] by transposing: wselT [CAP, R].
    # wsel rows per tile [TR, CAP]; per-slot routing row j is wsel[:, j] over the
    # rows, i.e. a column. Broadcast it over 128 partitions with a matmul whose
    # stationary is the [TR, 128] ones (contracts over TR = the row tile) and
    # moving is diag-free: we instead keep wsel tiles and multiply h^T by a
    # broadcast built as ones^T @ (wsel_tile * onehot_j) -- one matmul per slot.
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
    # diag_ones [TR, TR] identity-free broadcast: bcast[p, r] = w[r] for all p
    # is ones[TR(k), 128]^T @ diag(w)[TR(k), TR] -- build diag(w) per slot from an
    # identity mask times the column w (tensor_scalar with a per-partition scalar).
    ident = _sb((TR, TR))
    iota_p = _sb((TR, 1))
    nisa.iota(iota_p, [[0, 1]], offset=0, channel_multiplier=1)
    iota_f = _sb((TR, TR))
    nisa.iota(iota_f, [[1, TR]], offset=0, channel_multiplier=0)
    nisa.tensor_scalar(dst=ident, data=iota_f, op0=nl.equal, operand0=iota_p)
    ones_k = _sb((TR, 128))
    nisa.memset(ones_k, 1.0)

    buf_bytes = 2 * (KT * I2 + len(I_TILES) * H)
    num_bufs = max(2, min(_NUM_WEIGHT_BUFFERS, _WEIGHT_RING_BYTES // buf_bytes))
    bufs = []
    for bi in range(num_bufs):
        wgu = _sb((128, KT * I2), BF)
        wd = [_sb((n, H), BF) for (_, n) in I_TILES]
        if NC * bi + NC - 1 >= min_unique:
            nisa.memset(wgu, 0.0)
            for t in wd:
                nisa.memset(t, 0.0)
        bufs.append((wgu, wd))

    yss = []
    for rt in range(RT):
        ys = _sb((TR, H))
        nisa.memset(ys, 0.0)
        yss.append(ys)

    for jj in range(CAP // NC):
        j = NC * jj + pid
        wgu, wd = bufs[jj % num_bufs]
        iv = u.ap(pattern=[[E + 1, 1], [1, 1]], offset=j)
        nisa.dma_copy(
            dst=wgu,
            src=Wgu.ap(
                pattern=[[I2, 128], [128 * I2, KT], [1, I2]],
                offset=0,
                scalar_offset=iv,
                indirect_dim=0,
            ),
            oob_mode=nisa.oob_mode.skip,
        )
        for ti, (o, n) in enumerate(I_TILES):
            nisa.dma_copy(
                dst=wd[ti],
                src=Wd.ap(pattern=[[H, n], [1, H]], offset=o * H, scalar_offset=iv, indirect_dim=0),
                oob_mode=nisa.oob_mode.skip,
            )
        # routing row of slot j broadcast over 128 partitions: wb [128, R]
        wb = _sb((128, R))
        for rt in range(RT):
            dg = _sb((TR, TR))
            nisa.tensor_scalar(
                dst=dg, data=ident, op0=nl.multiply, operand0=wsels[rt][:, j : j + 1]
            )
            pwb = nl.ndarray((128, TR), dtype=F32, buffer=nl.psum)
            nisa.nc_matmul(pwb, ones_k, dg)
            nisa.tensor_copy(dst=wb[:, rt * TR : (rt + 1) * TR], src=pwb)
        # gate / up transposed, per I tile: [n, R] each, partition start 0
        hts = []
        for (o, n) in I_TILES:
            pg = nl.ndarray((n, R), dtype=F32, buffer=nl.psum)
            pu = nl.ndarray((n, R), dtype=F32, buffer=nl.psum)
            for kt in range(KT):
                xm = xT[:, kt * R : (kt + 1) * R]
                nisa.nc_matmul(pg, wgu[:, kt * I2 + o : kt * I2 + o + n], xm)
                nisa.nc_matmul(pu, wgu[:, kt * I2 + I + o : kt * I2 + I + o + n], xm)
            g = _sb((n, R), BF)
            nisa.tensor_copy(dst=g, src=pg)
            up = _sb((n, R), BF)
            nisa.tensor_copy(dst=up, src=pu)
            sg = _sb((n, R), BF)
            nisa.activation(dst=sg, data=g, op=act_op)
            hr = _sb((n, R), BF)
            nisa.tensor_tensor(dst=hr, data1=sg, data2=up, op=nl.multiply)
            hw = _sb((n, R), BF)
            nisa.tensor_tensor(dst=hw, data1=hr, data2=wb[0:n, :], op=nl.multiply)
            hts.append(hw)
        # down: y[rt rows, H] += hT[:, rt]^T @ Wd
        for rt in range(RT):
            for t in range(NT):
                py = nl.ndarray((TR, 512), dtype=F32, buffer=nl.psum)
                for ti in range(len(I_TILES)):
                    nisa.nc_matmul(py, hts[ti][:, rt * TR : (rt + 1) * TR], wd[ti][:, t * 512 : (t + 1) * 512])
                yt = yss[rt][:, t * 512 : (t + 1) * 512]
                nisa.tensor_tensor(dst=yt, data1=yt, data2=py, op=nl.add)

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
