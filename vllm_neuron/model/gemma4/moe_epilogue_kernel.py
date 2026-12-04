# SPDX-License-Identifier: Apache-2.0
"""Fused Gemma4 MoE-layer decode epilogue (Task 058).

    d, m = both[:, :H], both[:, H:]                     # all-reduced dense / MoE partials
    t    = rms(d) * w1 + rms(m) * w2                    # post_feedforward_layernorm_1 / _2
    out  = (residual + rms(t) * w) * layer_scalar       # post_feedforward_layernorm + residual

rms(x) = x * rsqrt(mean(x^2) + eps), computed in fp32 per row; each norm's output is
rounded to bf16 as the torch reference does (`(x * w.float()).to(bf16)`).
Rows on partitions (T <= 128 per tile); H on the free axis.
"""

import nki
import nki.isa as nisa
import nki.language as nl

F32, BF = nl.float32, nl.bfloat16


def _sb(shape, dt=F32):
    return nl.ndarray(shape, dtype=dt, buffer=nl.sbuf)


def _rms_scale(x, rows, H, eps):
    """[rows, 1] fp32 = rsqrt(mean(x^2) + eps) (sum of squares on ACT, rsqrt on ACT)."""
    sq = _sb((rows, H))
    ss = _sb((rows, 1))
    nisa.activation_reduce(dst=sq, op=nl.square, data=x, reduce_op=nl.add, reduce_res=ss)
    r = _sb((rows, 1))
    nisa.tensor_scalar(dst=r, data=ss, op0=nl.multiply, operand0=1.0 / H, op1=nl.add, operand1=eps)
    nisa.activation(dst=r, op=nl.rsqrt, data=r)
    return r


@nki.jit
def gemma4_moe_epilogue_kernel(both, residual, w1, w2, w, layer_scalar, eps: float = 1e-6):
    T, H2 = both.shape
    H = H2 // 2
    out = nl.ndarray((T, H), dtype=residual.dtype, buffer=nl.shared_hbm)
    P = 128
    # LNC2: each core takes half of the rows (T is a multiple of 2 at every decode bucket).
    NC = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    TC = T // NC if T % NC == 0 else T
    if TC == T and NC > 1 and pid > 0:
        return out
    r_lo = pid * TC if TC != T else 0
    # weights broadcast over partitions once: [P, H] each (stride-0 partition DMA)
    wt = []
    PR = min(P, TC)
    for wv in (w1, w2, w):
        wb = _sb((PR, H), BF)
        nisa.dma_copy(dst=wb, src=wv.ap(pattern=[[0, PR], [1, H]], offset=0))
        wt.append(wb)
    w1t, w2t, wtt = wt
    ls = _sb((PR, 1))
    lsb = _sb((PR, 1), BF)
    nisa.dma_copy(dst=lsb, src=layer_scalar.ap(pattern=[[0, PR], [1, 1]], offset=0))
    nisa.tensor_copy(dst=ls, src=lsb)
    for t0 in range(r_lo, r_lo + TC, P):
        rows = min(P, r_lo + TC - t0)
        bb = _sb((rows, H2), BF)
        nisa.dma_copy(dst=bb, src=both[t0 : t0 + rows, :])
        rs = _sb((rows, H), BF)
        nisa.dma_copy(dst=rs, src=residual[t0 : t0 + rows, :])
        d = bb[:, 0:H]
        m = bb[:, H:H2]
        rd = _rms_scale(d, rows, H, eps)
        rm = _rms_scale(m, rows, H, eps)
        # norm outputs rounded to bf16 (torch: (x * rsqrt * w.float()).to(bf16))
        a = _sb((rows, H), BF)
        nisa.scalar_tensor_tensor(dst=a, data=d, op0=nl.multiply, operand0=rd, op1=nl.multiply, operand1=w1t[0:rows, :])
        b = _sb((rows, H), BF)
        nisa.scalar_tensor_tensor(dst=b, data=m, op0=nl.multiply, operand0=rm, op1=nl.multiply, operand1=w2t[0:rows, :])
        t = _sb((rows, H), BF)
        nisa.tensor_tensor(dst=t, data1=a, data2=b, op=nl.add)
        tf = t
        rt = _rms_scale(tf, rows, H, eps)
        n = _sb((rows, H), BF)
        nisa.scalar_tensor_tensor(dst=n, data=tf, op0=nl.multiply, operand0=rt, op1=nl.multiply, operand1=wtt[0:rows, :])
        hsum = _sb((rows, H), BF)
        nisa.tensor_tensor(dst=hsum, data1=rs, data2=n, op=nl.add)
        o = _sb((rows, H), BF)
        nisa.tensor_scalar(dst=o, data=hsum, op0=nl.multiply, operand0=ls[0:rows, :])
        nisa.dma_copy(dst=out[t0 : t0 + rows, :], src=o)
    return out


@nki.jit
def gemma4_norm_residual_kernel(x, residual, w, eps: float = 1e-6):
    """out = residual + rms(x) * w  (post_attention_layernorm + residual), rows over LNC2."""
    T, H = x.shape
    out = nl.ndarray((T, H), dtype=residual.dtype, buffer=nl.shared_hbm)
    P = 128
    NC = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    TC = T // NC if T % NC == 0 else T
    if TC == T and NC > 1 and pid > 0:
        return out
    r_lo = pid * TC if TC != T else 0
    PR = min(P, TC)
    wb = _sb((PR, H), BF)
    nisa.dma_copy(dst=wb, src=w.ap(pattern=[[0, PR], [1, H]], offset=0))
    for t0 in range(r_lo, r_lo + TC, P):
        rows = min(P, r_lo + TC - t0)
        xb = _sb((rows, H), BF)
        nisa.dma_copy(dst=xb, src=x[t0 : t0 + rows, :])
        rs = _sb((rows, H), BF)
        nisa.dma_copy(dst=rs, src=residual[t0 : t0 + rows, :])
        r = _rms_scale(xb, rows, H, eps)
        n = _sb((rows, H), BF)
        nisa.scalar_tensor_tensor(dst=n, data=xb, op0=nl.multiply, operand0=r, op1=nl.multiply, operand1=wb[0:rows, :])
        o = _sb((rows, H), BF)
        nisa.tensor_tensor(dst=o, data1=rs, data2=n, op=nl.add)
        nisa.dma_copy(dst=out[t0 : t0 + rows, :], src=o)
    return out


@nki.jit
def gemma4_rmsnorm_kernel(x, w, eps: float = 1e-6, out_cols: int = 0):
    """out = rms(x) * w as bf16 [T, out_cols or H] (columns past H are zero), rows over LNC2."""
    T, H = x.shape
    OC = out_cols if out_cols else H
    out = nl.ndarray((T, OC), dtype=x.dtype, buffer=nl.shared_hbm)
    P = 128
    NC = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    TC = T // NC if T % NC == 0 else T
    if TC == T and NC > 1 and pid > 0:
        return out
    r_lo = pid * TC if TC != T else 0
    PR = min(P, TC)
    wb = _sb((PR, H), BF)
    nisa.dma_copy(dst=wb, src=w.ap(pattern=[[0, PR], [1, H]], offset=0))
    for t0 in range(r_lo, r_lo + TC, P):
        rows = min(P, r_lo + TC - t0)
        xb = _sb((rows, H), BF)
        nisa.dma_copy(dst=xb, src=x[t0 : t0 + rows, :])
        r = _rms_scale(xb, rows, H, eps)
        n = _sb((rows, OC), BF)
        if OC > H:
            nisa.memset(n[:, H:OC], 0.0)
        nisa.scalar_tensor_tensor(dst=n[:, 0:H], data=xb, op0=nl.multiply, operand0=r, op1=nl.multiply, operand1=wb[0:rows, :])
        nisa.dma_copy(dst=out[t0 : t0 + rows, :], src=n)
    return out
