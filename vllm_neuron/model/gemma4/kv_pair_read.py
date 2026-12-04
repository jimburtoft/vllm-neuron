# SPDX-License-Identifier: Apache-2.0
"""Gather rows of a KV cache by row index (Task 037 B, packed-K pair read).

Same function as vllm_neuron._kernels.state_cache.recurrent_state_rows.read_rows,
but SBUF tiles are auto-allocated: the state-cache kernel pins its buffers at a
fixed SBUF address, which serializes it against neighbouring attention kernels.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import torch

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

P = 128


@nki.jit
def _kv_pair_read_kernel(base, row_index, width: int):
    n = 1
    for s in base.shape:
        n *= s
    rows = base.reshape((n // width, width))
    tiles = row_index.shape[0] // P
    out = nl.ndarray((P * tiles, width), dtype=base.dtype, buffer=nl.shared_hbm)
    if nl.program_ndim() != 0 and nl.num_programs(0) > 1:
        if nl.program_id(axis=0) == 1:
            return out
    for t in range(tiles):
        idx = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx, src=row_index[t * P:(t + 1) * P, 0:1])
        buf = nl.ndarray((P, width), dtype=base.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=buf,
            src=rows.ap(pattern=[[width, P], [1, width]], offset=0, vector_offset=idx, indirect_dim=0),
        )
        nisa.dma_copy(dst=out[t * P:(t + 1) * P, 0:width], src=buf)
    return out


def kv_pair_read(cache: torch.Tensor, row_index: torch.Tensor, width: int) -> torch.Tensor:
    """[n] row indices (all valid) into ``cache`` viewed as [-1, width] -> [n, width]."""
    n = row_index.shape[0]
    if not can_run_kernel(cache):
        return cache.reshape(-1, width).index_select(0, row_index.to(torch.int64))
    pad = (-n) % P
    idx = row_index.to(torch.int32)
    if pad:
        idx = torch.cat((idx, idx[:1].expand(pad)))
    out = wrap_nki(_kv_pair_read_kernel)[get_logical_nc_config()](
        base=cache, row_index=idx.reshape(-1, 1), width=width
    )
    return out[:n]


# ---------------------------------------------------------------------------
# Packed-K decode write as ONE aliased NKI call (Task 037 B, round 3).
# Any XLA-side read or scatter of the pooled K buffer next to the attention
# NKI calls made neuronx-cc copy the whole pool (126.9 MB) once per global
# layer. Here the pair rows are read, merged and written inside one kernel
# whose output aliases the cache operand, as the recurrent-state row kernels do.
# ---------------------------------------------------------------------------


@nki.jit
def _packed_k_rmw_kernel(base, chunk_idx, new_words, keep_words, width: int):
    """base rows (width bytes) at chunk_idx: row = (row & keep) | new. Returns base (aliased)."""
    if nl.program_ndim() != 0 and nl.num_programs(0) > 1:
        if nl.program_id(axis=0) == 1:
            return base
    n = 1
    for s in base.shape:
        n *= s
    rows = base.reshape((n // width, width))
    words = width // 4
    tiles = chunk_idx.shape[0] // P
    t_list = range(tiles) if nl.program_ndim() < 2 else [nl.program_id(axis=1)]
    for t in t_list:
        idx = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=idx, src=chunk_idx[t * P:(t + 1) * P, 0:1])
        buf = nl.ndarray((P, width), dtype=base.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=buf,
            src=rows.ap(pattern=[[width, P], [1, width]], offset=0, vector_offset=idx, indirect_dim=0),
            oob_mode=nisa.oob_mode.skip,
        )
        kp = nl.ndarray((P, words), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=kp, src=keep_words[t * P:(t + 1) * P, 0:words])
        nw = nl.ndarray((P, words), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=nw, src=new_words[t * P:(t + 1) * P, 0:words])
        bi = buf.view(nl.int32)
        nisa.tensor_tensor(dst=bi, data1=bi, data2=kp, op=nl.bitwise_and)
        nisa.tensor_tensor(dst=bi, data1=bi, data2=nw, op=nl.bitwise_or)
        nisa.dma_copy(
            dst=rows.ap(pattern=[[width, P], [1, width]], offset=0, vector_offset=idx, indirect_dim=0),
            src=buf,
            oob_mode=nisa.oob_mode.skip,
        )
    return base


_RMW_SHIMS: dict = {}


def prewarm_packed_k_rmw(width: int) -> None:
    """Build the trace shim before graph capture (one per row width)."""
    if width in _RMW_SHIMS:
        return
    import hashlib
    import inspect

    import sys

    digest = hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode()).hexdigest()[:12]
    kern = _packed_k_rmw_kernel

    def trace(base, chunk_idx, new_words, keep_words):
        return kern(base, chunk_idx, new_words, keep_words, width=width)

    name = f"packed_k_rmw_w{width}_{digest}"
    trace.__name__ = trace.__qualname__ = name
    _RMW_SHIMS[width] = nki.jit(mode="trace")(trace)


def packed_k_rmw(cache, chunk_idx, new_bytes, keep_bytes, width: int) -> None:
    """In place: cache rows (viewed [-1, width]) at chunk_idx = (row & keep) | new.

    new_bytes / keep_bytes: [n, width] uint8 (keep is 0x00 or 0xFF per byte).
    """
    n = chunk_idx.shape[0]
    num_rows = cache.numel() // width
    if not can_run_kernel(cache):
        view = cache.view(torch.uint8).reshape(-1, width)
        ok = chunk_idx < num_rows
        idx = chunk_idx[ok].to(torch.int64)
        old = view.index_select(0, idx)
        view.index_put_((idx,), (old & keep_bytes[ok]) | new_bytes[ok])
        return
    from libtorch_neuronx_lite.nki.nki_hop import nki_kernel_wrapper

    pad = (-n) % P
    idx = chunk_idx.to(torch.int32)
    nw = new_bytes.contiguous().view(torch.int32)
    kp = keep_bytes.contiguous().view(torch.int32)
    if pad:
        idx = torch.cat((idx, idx.new_full((pad,), num_rows + 1)))
        nw = torch.cat((nw, nw.new_zeros(pad, nw.shape[1])))
        kp = torch.cat((kp, kp.new_zeros(pad, kp.shape[1])))
    shim = _RMW_SHIMS.get(width)
    if shim is None:
        raise RuntimeError(f"packed_k_rmw: no trace shim for width {width}; call prewarm_packed_k_rmw first")
    tiles = (n + pad) // P
    caller = wrap_nki(shim)[(get_logical_nc_config(), tiles)]
    nki_kernel_wrapper(
        kernel_idx=caller.kernel_idx,
        grid=caller.grid,
        backend_config="",
        operand_output_aliases={0: 0},
        args=(cache, idx.reshape(-1, 1), nw, kp),
        arg_names=caller.kernel_arg_names,
        constant_args_key=-1,
    )
