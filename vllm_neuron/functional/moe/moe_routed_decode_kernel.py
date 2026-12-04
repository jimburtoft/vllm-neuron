# SPDX-License-Identifier: Apache-2.0
"""Routed-row MoE decode kernel: compute only the rows routed to each expert.

Per LNC core, for each of its E / NC experts (e = NC * j + pid):
  gather    x_e [NP, H] = x[rows_e]               (indirect DMA; pad rows -> row R of x, zeros)
  transpose x_e^T [128, KT * NP]                  (PE transposes)
  gate/up   g^T, u^T [n, NP] per 128-wide I tile  (expert weights stationary, routed rows moving)
  h^T       gelu_tanh(g) * u * routing weight     (FP8: gate scale on g, up * down scale on u)
  down      z [NP, 512] per H tile                (h^T stationary, Wd moving)
  write     Y[slot] = z                           (indirect DMA into slot rows r * K + k; pad slot = R * K, skipped)
Each (row, k) slot is written once, so no scatter-add is needed; the caller sums Y over K.
Weights and the x gather are prefetched ``pf`` experts ahead in ``nbuf`` buffer sets.

The cost is ~flat in rows (weight DMA bound): Trn2, Gemma4 TP4 rank, FP8 weights:
0.72 / 0.74 / 0.80 / 0.91 / 0.97 ms per layer at 128 / 256 / 512 / 768 / 1024 rows
(row-tiled dedup kernel bf16: 0.48 / 0.76 / 1.71 ms at 128 / 256 / 512).

Inputs:
  x     [R + 1, H] bf16, row R zeros (padding)
  rows  [E, NP] int32 routed rows per expert (pad = R)
  wts   [E, NP] f32 routing weight per (expert, slot) (pad = 0)
  slots [E, NP] int32 output slot r * K + k (pad = R * K, out of bounds -> skipped)
  Wgu   [E, H, 2I] bf16 / fp8, Wd [E, I, H] bf16 / fp8 (gate in the first I columns)
  eids  [1, E] int32 = arange(E)
Output: Y [R * K, H] bf16.
"""
import nki
import nki.isa as nisa
import nki.language as nl

BF, F32, I32 = nl.bfloat16, nl.float32, nl.int32



def _sb(shape, dt=F32):
    return nl.ndarray(shape, dtype=dt, buffer=nl.sbuf)


def moe_routed_decode_kernel(x, rows, wts, slots, Wgu, Wd, eids, K=8, h_valid=0, gu_scale=None, d_scale=None, nbuf=3, pf=2, split=2, pmaj=False):
    Rp1, H = x.shape
    E, NP = rows.shape
    I2 = 2 * Wd.shape[1]
    I = I2 // 2
    HV = h_valid or H
    KT = HV // 128
    # pmaj: Wgu stored partition-major [E, 128, KTW * 2I] (row p holds k = kt * 128 + p
    # for all kt), so each partition reads one contiguous run per expert (~4 % faster).
    KTW = (Wgu.shape[2] // I2) if pmaj else 0
    NC = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    I_TILES = [(o, min(128, I - o)) for o in range(0, I, 128)]
    OT = [(o, min(512, HV - o)) for o in range(0, HV, 512)]
    R = Rp1 - 1
    y = nl.ndarray((R * K, H), dtype=BF, buffer=nl.shared_hbm)

    WDT = Wgu.dtype
    FP8 = gu_scale is not None
    bufs = []
    for b in range(nbuf):
        wgu_b = _sb((128, KT * I2), WDT)
        wd_b = [_sb((n, H), WDT) for (_, n) in I_TILES]
        xe_b = _sb((NP, H), BF)
        bufs.append((wgu_b, wd_b, xe_b))
    # The routing rows / weights / slots of this core are loaded once, up front (below).
    PF = min(pf, nbuf - 1)
    zbufs = []
    for b in range(2):
        zb = _sb((NP, H), BF)
        if HV < H:
            nisa.memset(zb[:, HV:H], 0.0)
        zbufs.append(zb)

    def issue_loads(j):
        e = NC * j + pid
        wgu, wd, xe = bufs[j % nbuf]
        # Core pid owns experts e = NC * j + pid; the expert base offset comes from
        # u[e] as a scalar_offset (HW-DGE weight loads, as in the rt kernel).
        ksz = -(-KT // split)
        for c0 in range(0, KT, ksz):
            kn = min(ksz, KT - c0)
            nisa.dma_copy(
                dst=wgu[:, c0 * I2:(c0 + kn) * I2],
                src=(Wgu.ap(pattern=[[KTW * I2, 128], [1, kn * I2]], offset=c0 * I2, scalar_offset=u.ap(pattern=[[E, 1], [1, 1]], offset=e), indirect_dim=0)
                     if pmaj else
                     Wgu.ap(pattern=[[I2, 128], [128 * I2, kn], [1, I2]], offset=c0 * 128 * I2, scalar_offset=u.ap(pattern=[[E, 1], [1, 1]], offset=e), indirect_dim=0)),
            )
        for ti, (o, n) in enumerate(I_TILES):
            nisa.dma_copy(dst=wd[ti], src=Wd.ap(pattern=[[H, n], [1, H]], offset=o * H, scalar_offset=u.ap(pattern=[[E, 1], [1, 1]], offset=e), indirect_dim=0))
        nisa.dma_copy(
            dst=xe, src=x.ap(pattern=[[H, NP], [1, H]], offset=0, vector_offset=ridx_all[:, j:j + 1], indirect_dim=0),
        )

    u = nl.ndarray((1, E), dtype=I32, buffer=nl.sbuf)
    nisa.dma_copy(dst=u, src=eids)
    EJ = E // NC
    ridx_all = nl.ndarray((NP, EJ), dtype=I32, buffer=nl.sbuf)
    yidx_all = nl.ndarray((NP, EJ), dtype=I32, buffer=nl.sbuf)
    wrow_all = _sb((128, EJ * NP))
    # rows/slots/wts are [E, NP] with e = NC*j + pid -> stride NC*NP over j
    nisa.dma_copy(dst=ridx_all, src=rows.ap(pattern=[[1, NP], [NC * NP, EJ]], offset=pid * NP))
    nisa.dma_copy(dst=yidx_all, src=slots.ap(pattern=[[1, NP], [NC * NP, EJ]], offset=pid * NP))
    nisa.dma_copy(dst=wrow_all, src=wts.ap(pattern=[[0, 128], [NC * NP, EJ], [1, NP]], offset=pid * NP))
    if FP8:
        # all scales of this core once: gsc_all[p, j*2T + 2ti + {0,1}] = gu_scale[e_j, {o_ti, I + o_ti} + p]
        NTI = len(I_TILES)
        gsc_all = _sb((128, EJ * 2 * NTI))
        nisa.memset(gsc_all, 0.0)
        for ti, (o, n) in enumerate(I_TILES):
            for half in range(2):
                nisa.dma_copy(
                    dst=gsc_all.ap(pattern=[[EJ * 2 * NTI, n], [2 * NTI, EJ]], offset=2 * ti + half),
                    src=gu_scale.ap(pattern=[[1, n], [NC * I2, EJ]], offset=pid * I2 + half * I + o),
                )
        dsc_all = _sb((128, EJ))
        nisa.dma_copy(dst=dsc_all, src=d_scale.ap(pattern=[[0, 128], [NC, EJ]], offset=pid))
    for j in range(PF):
        issue_loads(j)
    for j in range(E // NC):
        if j + PF < E // NC:
            issue_loads(j + PF)
        e = NC * j + pid
        wgu, wd, xe = bufs[j % nbuf]
        ridx = ridx_all[:, j:j + 1]
        yidx = yidx_all[:, j:j + 1]
        wrow = wrow_all[:, j * NP:(j + 1) * NP]
        xT = _sb((128, KT * NP), BF)
        for kt in range(KT):
            pt = nl.ndarray((128, NP), dtype=BF, buffer=nl.psum)
            nisa.nc_transpose(dst=pt, data=xe[:, kt * 128:(kt + 1) * 128])
            nisa.tensor_copy(dst=xT[:, kt * NP:(kt + 1) * NP], src=pt, engine=nisa.scalar_engine if kt % 2 else nisa.vector_engine)
        if FP8:
            gsc = gsc_all[:, j * 2 * len(I_TILES):(j + 1) * 2 * len(I_TILES)]
            dsc = dsc_all[:, j:j + 1]
        hts = []
        for ti_, (o, n) in enumerate(I_TILES):
            pg = nl.ndarray((n, NP), dtype=F32, buffer=nl.psum)
            pu = nl.ndarray((n, NP), dtype=F32, buffer=nl.psum)
            for kt in range(KT):
                xm = xT[:, kt * NP:(kt + 1) * NP]
                nisa.nc_matmul(pg, wgu[:, kt * I2 + o: kt * I2 + o + n], xm)
                nisa.nc_matmul(pu, wgu[:, kt * I2 + I + o: kt * I2 + I + o + n], xm)
            sg = _sb((n, NP), BF)
            if FP8:
                gs = _sb((n, NP))
                nisa.tensor_scalar(dst=gs, data=pg, op0=nl.multiply, operand0=gsc[0:n, 2 * ti_:2 * ti_ + 1])
                nisa.activation(dst=sg, data=gs, op=nl.gelu_apprx_tanh)
                us_ = _sb((n, NP))
                # up scale * down scale (per expert) folded into one per-partition multiply
                usd = _sb((n, 1))
                nisa.tensor_tensor(dst=usd, data1=gsc[0:n, 2 * ti_ + 1:2 * ti_ + 2], data2=dsc[0:n, :], op=nl.multiply)
                nisa.tensor_scalar(dst=us_, data=pu, op0=nl.multiply, operand0=usd)
                pu = us_
            else:
                nisa.activation(dst=sg, data=pg, op=nl.gelu_apprx_tanh)
            hu = _sb((n, NP))
            nisa.tensor_tensor(dst=hu, data1=pu, data2=wrow[0:n, :], op=nl.multiply)
            hb = _sb((n, NP), BF)
            nisa.tensor_tensor(dst=hb, data1=sg, data2=hu, op=nl.multiply)
            hts.append(hb)
        z = zbufs[j % 2]
        for (o2, w2) in OT:
            pz = nl.ndarray((NP, w2), dtype=F32, buffer=nl.psum)
            for ti in range(len(I_TILES)):
                nisa.nc_matmul(pz, hts[ti], wd[ti][:, o2:o2 + w2])
            nisa.tensor_copy(dst=z[:, o2:o2 + w2], src=pz, engine=nisa.scalar_engine if (o2 // 512) % 2 else nisa.vector_engine)
        nisa.dma_copy(
            dst=y.ap(pattern=[[H, NP], [1, H]], offset=0, vector_offset=yidx, indirect_dim=0),
            src=z, oob_mode=nisa.oob_mode.skip,
        )
    return y
