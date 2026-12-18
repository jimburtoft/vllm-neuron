# SPDX-License-Identifier: Apache-2.0
"""Decode LM head for small T: logits[T, V] (fp32) = x[T, H] (bf16) @ W[V, H]^T (bf16).

x is the stationary operand (T columns); W streams as the moving operand in [128 (H), 512 (V)] tiles, so one
nc_matmul covers 512 vocab rows (vs 128 when the compiler makes W stationary). W is pre-transposed on the host to
WT [H, V] (bf16) so each tile is a contiguous-row DMA.
"""

import nki
import nki.isa as nisa
import nki.language as nl

P = 128
NCH = 512
VBLK = 4096  # vocab columns per DMA block (8 PSUM chunks)


@nki.jit
def lm_head_small_t(x, wT):
    """x [T, H] bf16, wT [H, V] bf16 -> logits [T, V] fp32. T <= 128, H % 128 == 0, V % VBLK == 0."""
    T, H = x.shape
    V = wT.shape[1]
    assert T <= P and H % P == 0 and V % VBLK == 0
    out = nl.ndarray((T, V), dtype=nl.float32, buffer=nl.shared_hbm)
    xT = nl.ndarray((P, H // P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    for kt in range(H // P):
        nisa.dma_copy(dst=xT[0:P, kt, 0:T], src=x.ap(pattern=[[1, P], [H, T]], offset=kt * P))

    def body(b):
        v0 = b * VBLK
        acc = nl.ndarray((T, VBLK), dtype=nl.float32, buffer=nl.sbuf)
        for c in range(VBLK // NCH):
            ps = nl.ndarray((T, NCH), dtype=nl.float32, buffer=nl.psum)
            for kt in range(H // P):
                w = nl.ndarray((P, NCH), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.dma_copy(dst=w, src=wT.ap(pattern=[[V, P], [1, NCH]], offset=kt * P * V + c * NCH,
                                               scalar_offset=v0, indirect_dim=1))
                nisa.nc_matmul(dst=ps, stationary=xT[0:P, kt, 0:T], moving=w, accumulate=(kt > 0))
            nisa.tensor_copy(dst=acc[0:T, c * NCH:(c + 1) * NCH], src=ps)
        nisa.dma_copy(dst=out.ap(pattern=[[V, T], [1, VBLK]], offset=0, scalar_offset=v0, indirect_dim=1), src=acc)

    nl.fori_loop(0, V // VBLK, body)
    return out
