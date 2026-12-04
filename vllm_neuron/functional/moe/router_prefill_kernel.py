"""Gemma4 MoE router for a prefill in one NKI call (``Gemma4MoE.route`` with the top-8 loop):

    xn = x * rsqrt(mean(x^2) + eps) * (router_scale / sqrt(H))      (fp32)
    probs = softmax(xn @ Wr^T)                                       (fp32)
    idx = top-8 of probs (larger first, larger index first on ties)
    aff = probs * sel / sum(probs * sel) * per_expert_scale          [T, E]

Inputs:  x [T, H] (bf16), wr_t [H, E] fp32 (router_proj_weight^T), rscale [1, H] fp32
         (router_scale / sqrt(H)), pes [1, E] fp32 (per_expert_scale).
Outputs: aff [T, E] fp32, idx [T, 8] int32.
"""

import nki.isa as nisa
import nki.language as nl

F32 = nl.float32
U32 = nl.uint32
I32 = nl.int32


def router_prefill_kernel(x, wr_t, rscale, pes, eps: float = 1e-6):
    T, H = x.shape
    E = wr_t.shape[1]
    KT = H // 128
    NC = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    aff_o = nl.ndarray((T, E), dtype=F32, buffer=nl.shared_hbm)
    idx_o = nl.ndarray((T, 8), dtype=I32, buffer=nl.shared_hbm)
    # router weights [128, KT, E] (row h = kt * 128 + p), scales broadcast to 128 rows
    w = nl.ndarray((128, KT, E), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w, src=wr_t.ap(pattern=[[E, 128], [128 * E, KT], [1, E]], offset=0))
    rs = nl.ndarray((128, H), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rs, src=rscale.ap(pattern=[[0, 128], [1, H]], offset=0))
    pe = nl.ndarray((128, E), dtype=F32, buffer=nl.sbuf)
    nisa.dma_copy(dst=pe, src=pes.ap(pattern=[[0, 128], [1, E]], offset=0))
    ident = nl.ndarray((128, 128), dtype=F32, buffer=nl.sbuf)
    nisa.iota(dst=ident, pattern=[[1, 128]], offset=0, channel_multiplier=-1)
    nisa.tensor_scalar(dst=ident, data=ident, op0=nl.equal, operand0=0.0)
    eid = nl.ndarray((128, 8, E), dtype=F32, buffer=nl.sbuf)
    nisa.iota(dst=eid, pattern=[[0, 8], [1, E]], offset=0, channel_multiplier=0)
    tiles = [t for i, t in enumerate(range(0, T, 128)) if NC == 1 or i % NC == pid]
    for t0 in tiles:
        xb = nl.ndarray((128, H), dtype=x.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xb, src=x[t0:t0 + 128, :])
        xf = nl.ndarray((128, H), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=xf, src=xb)
        sq = nl.ndarray((128, H), dtype=F32, buffer=nl.sbuf)
        ss = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
        nisa.activation(dst=sq, op=nl.square, data=xf, reduce_op=nl.add, reduce_res=ss, reduce_cmd=nisa.reduce_cmd.reset_reduce)
        r = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=r, data=ss, op0=nl.multiply, operand0=1.0 / H, op1=nl.add, operand1=eps)
        nisa.activation(dst=r, op=nl.rsqrt, data=r)
        xn = nl.ndarray((128, H), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=xn, data=xf, op0=nl.multiply, operand0=r)
        nisa.tensor_tensor(dst=xn, data1=xn, data2=rs, op=nl.multiply)
        # logits = xn @ W: transpose xn per K tile (fp32 matmul transposes), then accumulate
        xT = nl.ndarray((128, KT, 128), dtype=F32, buffer=nl.sbuf)
        for kt in range(KT):
            pt = nl.ndarray((128, 128), dtype=F32, buffer=nl.psum)
            nisa.nc_matmul(dst=pt, stationary=xn[:, kt * 128:(kt + 1) * 128], moving=ident)
            nisa.tensor_copy(dst=xT[:, kt, :], src=pt)
        pl = nl.ndarray((128, E), dtype=F32, buffer=nl.psum)
        for kt in range(KT):
            nisa.nc_matmul(dst=pl, stationary=xT[:, kt, :], moving=w[:, kt, :], accumulate=(kt > 0))
        lg = nl.ndarray((128, E), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=lg, src=pl)
        # softmax over E
        mx = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=mx, op=nl.maximum, data=lg, axis=1, keepdims=True)
        nmx = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=nmx, data=mx, op0=nl.multiply, operand0=-1.0)
        ex = nl.ndarray((128, E), dtype=F32, buffer=nl.sbuf)
        se = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
        nisa.activation(dst=ex, op=nl.exp, data=lg, bias=nmx, reduce_op=nl.add, reduce_res=se, reduce_cmd=nisa.reduce_cmd.reset_reduce)
        rse = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rse, data=se)
        pr = nl.ndarray((128, E), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=pr, data=ex, op0=nl.multiply, operand0=rse)
        # top-8 on the reversed expert axis (ties -> larger index, as the loop)
        prr = nl.ndarray((128, E), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=prr, src=pr.ap(pattern=[[E, 128], [-1, E]], offset=E - 1))
        v = nl.ndarray((128, 8), dtype=F32, buffer=nl.sbuf)
        nisa.max8(dst=v, src=prr)
        ix = nl.ndarray((128, 8), dtype=U32, buffer=nl.sbuf)
        nisa.nc_find_index8(dst=ix, data=prr, vals=v)
        ixf = nl.ndarray((128, 8), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ixf, src=ix)
        nisa.tensor_scalar(dst=ixf, data=ixf, op0=nl.multiply, operand0=-1.0, op1=nl.add, operand1=float(E - 1))
        ixi = nl.ndarray((128, 8), dtype=I32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ixi, src=ixf)
        nisa.dma_copy(dst=idx_o[t0:t0 + 128, :], src=ixi)
        # selection mask, renormalize, per-expert scale
        oh = nl.ndarray((128, 8, E), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=oh, data1=eid, data2=ixf.ap(pattern=[[8, 128], [1, 8], [0, E]], offset=0), op=nl.equal)
        sel = nl.ndarray((128, E), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=sel, op=nl.add, data=oh.ap(pattern=[[8 * E, 128], [1, E], [E, 8]], offset=0), axis=2)
        wsel = nl.ndarray((128, E), dtype=F32, buffer=nl.sbuf)
        ws = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=wsel, data1=pr, data2=sel, op=nl.multiply)
        nisa.tensor_reduce(dst=ws, op=nl.add, data=wsel, axis=1, keepdims=True)
        rws = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rws, data=ws)
        nisa.tensor_scalar(dst=wsel, data=wsel, op0=nl.multiply, operand0=rws)
        nisa.tensor_tensor(dst=wsel, data1=wsel, data2=pe, op=nl.multiply)
        nisa.dma_copy(dst=aff_o[t0:t0 + 128, :], src=wsel)
    return aff_o, idx_o


_wrapped = None
try:
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    _wrapped = wrap_nki(nki.jit()(router_prefill_kernel))
except Exception:  # noqa: BLE001
    _wrapped = None
