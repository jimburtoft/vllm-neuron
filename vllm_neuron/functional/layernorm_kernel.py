"""LayerNorm over the last dim (affine), one NKI call: x [T, D] (bf16) -> y [T, D] (x.dtype).

Statistics in fp32 (bn_stats / bn_aggr over 512-wide chunks), rsqrt(var + eps) on the scalar
engine, (x - mean) * rstd on the vector engine, then * gamma + beta. Token tiles of 128 are
split over the LNC cores. Rows past T (T % 128) are handled with a partial tile.
"""

import nki.isa as nisa
import nki.language as nl

F32 = nl.float32
FMAX = 512  # bn_stats free-size limit


def layernorm_kernel(x, gamma, beta, eps: float = 1e-5):
    T, D = x.shape
    NC = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    y = nl.ndarray((T, D), dtype=x.dtype, buffer=nl.shared_hbm)
    g = nl.ndarray((128, D), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=g, src=gamma.ap(pattern=[[0, 128], [1, D]], offset=0))
    bt = nl.ndarray((128, D), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bt, src=beta.ap(pattern=[[0, 128], [1, D]], offset=0))
    epsv = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
    nisa.memset(dst=epsv, value=float(eps))
    nch = (D + FMAX - 1) // FMAX
    tiles = [t for i, t in enumerate(range(0, T, 128)) if NC == 1 or i % NC == pid]
    for t0 in tiles:
        p = min(128, T - t0)
        xt = nl.ndarray((128, D), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xt[0:p, :], src=x[t0:t0 + p, :])
        st = nl.ndarray((128, nch * 6), dtype=F32, buffer=nl.sbuf)
        for c in range(nch):
            w = min(FMAX, D - c * FMAX)
            nisa.bn_stats(dst=st[0:p, c * 6:(c + 1) * 6], data=xt[0:p, c * FMAX:c * FMAX + w])
        mv = nl.ndarray((128, 2), dtype=F32, buffer=nl.sbuf)
        nisa.bn_aggr(dst=mv[0:p, :], data=st[0:p, :])
        nisa.activation(dst=mv[0:p, 1:2], op=nl.rsqrt, data=mv[0:p, 1:2], bias=epsv[0:p, :])
        xn = nl.ndarray((128, D), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=xn[0:p, :], data=xt[0:p, :], op0=nl.subtract, operand0=mv[0:p, 0:1],
                           op1=nl.multiply, operand1=mv[0:p, 1:2])
        nisa.tensor_tensor(dst=xn[0:p, :], data1=xn[0:p, :], data2=g[0:p, :], op=nl.multiply)
        yt = nl.ndarray((128, D), dtype=x.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=yt[0:p, :], data1=xn[0:p, :], data2=bt[0:p, :], op=nl.add)
        nisa.dma_copy(dst=y[t0:t0 + p, :], src=yt[0:p, :])
    return y


_wrapped = None
try:
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    _wrapped = wrap_nki(nki.jit()(layernorm_kernel))
except Exception:  # noqa: BLE001
    _wrapped = None
