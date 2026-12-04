"""Router top-8 selection on device (NKI): ``nisa.max8`` + ``nisa.nc_find_index8``.

Same experts and slot order as ``Gemma4MoE._top_k_loop``: larger probability first,
then larger expert index among equal probabilities. ``nc_find_index8`` returns the
first occurrence of a value, so the search runs on the reversed expert axis.
"""

import nki.isa as nisa
import nki.language as nl

F32 = nl.float32
U32 = nl.uint32
I32 = nl.int32


def router_top8_kernel(probs):
    """probs [T, E] fp32 (T % 128 == 0, 8 <= E <= 16384) -> idx [T, 8] int32."""
    T, E = probs.shape
    NC = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    idx_out = nl.ndarray((T, 8), dtype=I32, buffer=nl.shared_hbm)
    # LNC2: core pid takes every other 128-token tile (each tile written once).
    tiles = [t for i, t in enumerate(range(0, T, 128)) if NC == 1 or i % NC == pid]
    for t0 in tiles:
        p = nl.ndarray((128, E), dtype=F32, buffer=nl.sbuf)
        nisa.dma_copy(dst=p, src=probs[t0:t0 + 128, :])
        pr = nl.ndarray((128, E), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=pr, src=p.ap(pattern=[[E, 128], [-1, E]], offset=E - 1))
        v = nl.ndarray((128, 8), dtype=F32, buffer=nl.sbuf)
        nisa.max8(dst=v, src=pr)
        ix = nl.ndarray((128, 8), dtype=U32, buffer=nl.sbuf)
        nisa.nc_find_index8(dst=ix, data=pr, vals=v)
        ixi = nl.ndarray((128, 8), dtype=I32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ixi, src=ix)
        io = nl.ndarray((128, 8), dtype=I32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=io, data=ixi, op0=nl.multiply, operand0=-1, op1=nl.add, operand1=E - 1)
        nisa.dma_copy(dst=idx_out[t0:t0 + 128, :], src=io)
    return idx_out


_wrapped = None
try:
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    # Wrapped at import (not lazily inside a trace): the parallel-trace fork
    # resolves the registered kernel by name.
    _wrapped = wrap_nki(nki.jit()(router_top8_kernel))
except Exception:  # noqa: BLE001
    _wrapped = None
