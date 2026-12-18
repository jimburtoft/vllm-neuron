# SPDX-License-Identifier: Apache-2.0
"""Small-T relu^2 MLP with weight-only FP8 (per-output-column scale): y = relu(x W1 * s1)^2 W2 * s2 (TP partial).

x [T, H] bf16 (T <= 128) is the stationary operand; FP8 weights stream as the moving operand in [128, 512] tiles.
W1 [H, I] fp8 e4m3 (as stored by the Ergo loader, (in, out)), s1 [1, I] f32; W2 [I, H] fp8, s2 [1, H] f32.
"""

import nki
import nki.isa as nisa
import nki.language as nl

P = 128
NCH = 512


def _xT_tiles(dst, src_hbm_or_sb, T, K, from_hbm):
    for kt in range(K // P):
        if from_hbm:
            nisa.dma_copy(dst=dst[0:P, kt, 0:T], src=src_hbm_or_sb.ap(pattern=[[1, P], [K, T]], offset=kt * P))
        else:
            tp = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=src_hbm_or_sb[0:T, kt * P:(kt + 1) * P])
            nisa.tensor_copy(dst=dst[0:P, kt, 0:T], src=tp)


def _proj(out_sb, lhsT, w, s, K, N, T, relu2):
    for c in range(N // NCH):
        ps = nl.ndarray((T, NCH), dtype=nl.float32, buffer=nl.psum)
        for kt in range(K // P):
            wt = nl.ndarray((P, NCH), dtype=w.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=wt, src=w[kt * P:(kt + 1) * P, c * NCH:(c + 1) * NCH])
            nisa.nc_matmul(dst=ps, stationary=lhsT[0:P, kt, 0:T], moving=wt, accumulate=(kt > 0))
        sc = nl.ndarray((T, NCH), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sc, src=s.ap(pattern=[[0, T], [1, NCH]], offset=c * NCH))
        o32 = nl.ndarray((T, NCH), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=o32, data1=ps, data2=sc, op=nl.multiply)
        if relu2:
            nisa.tensor_scalar(dst=o32, data=o32, op0=nl.maximum, operand0=0.0)
            nisa.tensor_tensor(dst=out_sb[0:T, c * NCH:(c + 1) * NCH], data1=o32, data2=o32, op=nl.multiply)
        else:
            nisa.tensor_copy(dst=out_sb[0:T, c * NCH:(c + 1) * NCH], src=o32)


@nki.jit
def fp8_relu2_mlp(x, w1, s1, w2, s2):
    """x [T, H] bf16; w1 [H, I] fp8; s1 [1, I] f32; w2 [I, H] fp8; s2 [1, H] f32 -> y [T, H] f32 (TP partial)."""
    T, H = x.shape
    I = w1.shape[1]
    assert T <= P and H % NCH == 0 and I % NCH == 0
    y = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.shared_hbm)
    xT = nl.ndarray((P, H // P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    _xT_tiles(xT, x, T, H, True)
    h = nl.ndarray((T, I), dtype=nl.bfloat16, buffer=nl.sbuf)
    _proj(h, xT, w1, s1, H, I, T, True)
    hT = nl.ndarray((P, I // P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    _xT_tiles(hT, h, T, I, False)
    ysb = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    _proj(ysb, hT, w2, s2, I, H, T, False)
    nisa.dma_copy(dst=y, src=ysb)
    return y
