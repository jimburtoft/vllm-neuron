# SPDX-License-Identifier: Apache-2.0
"""Gathered expert-once MoE prefill for one TP rank.

Each expert's weights are read once per call, and each expert runs only on the
tokens routed to it (gathered by indirect DMA, in tiles of 128 rows):

    y[t] = sum_{e in topk(t)} aff[t, e] * (act(x[t] @ Wg_e) * (x[t] @ Wu_e)) @ Wd_e

The kernel writes each (token, k) output to its own row of an expanded output
[T * K, H] (no scatter-add, no race between experts), and this module sums the
K rows of each token. The torch part also builds the per-(token, expert) table
of routing weights and output rows, and the overflow mask of experts with more
than static_tiles * 128 tokens. The NKI kernel is in
moe_gather_prefill_kernel.py; moe_gather_prefill_ref is the torch reference
that CPU mode and unsupported shapes use.
"""

from __future__ import annotations

import logging

import torch
from torch import Tensor

from vllm_neuron.functional.mlp import gelu_tanh
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

logger = logging.getLogger(__name__)

ACTIVATIONS = ("silu", "gelu_tanh")

_wrapped = None
_sbuf_plan = None
_default_static_tiles = None
try:
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from .moe_gather_prefill_kernel import (
        default_static_tiles as _default_static_tiles,
        moe_gather_prefill_kernel,
        sbuf_plan as _sbuf_plan,
    )

    _wrapped = wrap_nki(nki.jit()(moe_gather_prefill_kernel))
except Exception as e:  # noqa: BLE001
    logger.debug("moe_gather_prefill kernel unavailable, torch fallback only: %s", e)


def static_tiles_for(T: int, E: int, K: int) -> int:
    """Unrolled tiles per expert (the mean load + 4 standard deviations)."""
    m = T * K / E
    s = -(-int(m + 4.0 * m**0.5) // 128)
    return max(1, min(T // 128, s))


def kernel_fits(T: int, H: int, E: int, I: int, K: int = 8, nc: int | None = None, wbytes: int = 2) -> bool:
    """Return whether the kernel's SBUF plan fits these shapes."""
    if _sbuf_plan is None:
        return False
    try:
        _sbuf_plan(T, H, E, I, K, nc=get_logical_nc_config() if nc is None else nc, wbytes=wbytes)
    except AssertionError:
        return False
    return True


def can_use_moe_gather_prefill(x: Tensor, gate_up: Tensor, top_k: int) -> bool:
    """Return whether the NKI kernel supports these inputs."""
    if _wrapped is None or not can_run_kernel(x):
        return False
    T, H = x.shape
    E, _, I2 = gate_up.shape
    nc = get_logical_nc_config()
    return (
        T % 128 == 0
        and H % 512 == 0
        and E % (8 * nc) == 0
        and gate_up.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and kernel_fits(T, H, E, I2 // 2, top_k, wbytes=gate_up.element_size())
    )


def gather_tables(aff: Tensor, top_k: int, static_tiles: int):
    """Return (maskT [E, T], meta [E * (T + 16), 2], ovm [E, NO], used [T, K]) fp32.

    meta[e * (T + 16) + t] = (aff[t, e], t * K + r) for the r-th routed expert of t
    (ascending expert order), else (0, T * K) (out of bounds: not written).
    A row with more than K routed experts drops the extra ones. used[t, r] is
    1 where row t * K + r of the expanded output is written.
    """
    T, E = aff.shape
    K = top_k
    a = aff.float()
    mask = (a != 0).float()
    # rank[t, e] = number of routed experts e' < e of token t (exact in fp32).
    ids = torch.arange(E, device=aff.device)
    upper = (ids.unsqueeze(1) < ids.unsqueeze(0)).float()  # [e', e] = e' < e
    rank = mask @ upper
    keep = (mask > 0) & (rank < K)
    tk = torch.arange(T, device=aff.device, dtype=torch.float32).unsqueeze(1) * K
    row = torch.where(keep, tk + rank, torch.full_like(rank, float(T * K)))
    w = torch.where(keep, a, torch.zeros_like(a))
    meta = torch.stack([w, row], dim=-1)  # [T, E, 2]
    pad = torch.stack(
        [torch.zeros(16, E, device=aff.device), torch.full((16, E), float(T * K), device=aff.device)],
        dim=-1,
    )
    meta = torch.cat([meta, pad], dim=0).transpose(0, 1).reshape(E * (T + 16), 2).contiguous()
    keepf = keep.float()
    maskT = keepf.t().contiguous()
    cnt = keepf.sum(0)  # [E]
    NTT = T // 128
    NO = max(NTT - static_tiles, 1)
    thr = (static_tiles + torch.arange(NO, device=aff.device, dtype=torch.float32)) * 128
    ovm = (cnt.unsqueeze(1) > thr.unsqueeze(0)).float()
    if static_tiles >= NTT:
        ovm = torch.zeros_like(ovm)
    used = (keepf.sum(1, keepdim=True) > torch.arange(K, device=aff.device)).float()
    return maskT, meta, ovm.contiguous(), used


def overflow_table(T: int, E: int, static_tiles: int, nc: int, device=None) -> Tensor:
    """Return the [nc * (LQ + 1), 2] int32 table of overflow items (constant
    per shape). Row LQ of each core is the no-op item (E, E * (T + 1))."""
    NO = max(T // 128 - static_tiles, 1)
    Ec = E // nc
    p = torch.arange(nc, device=device).view(nc, 1, 1)
    i = torch.arange(Ec, device=device).view(1, Ec, 1)
    j = torch.arange(NO, device=device).view(1, 1, NO)
    e = (nc * i + p).expand(nc, Ec, NO)
    off = e * (T + 1) + (static_tiles + j) * 128
    tab = torch.stack([e, off], dim=-1).reshape(nc, Ec * NO, 2)
    noop = torch.tensor([E, E * (T + 1)], device=device).view(1, 1, 2).expand(nc, 1, 2)
    return torch.cat([tab, noop], dim=1).reshape(nc * (Ec * NO + 1), 2).to(torch.int32).contiguous()


def overflow_count(ovm: Tensor, nc: int) -> Tensor:
    """The largest overflow item count of the nc cores, [1, 1] int32 (core p
    takes the experts e with e % nc == p)."""
    E, NO = ovm.shape
    per_core = ovm.view(E // nc, nc, NO).sum(dim=(0, 2))
    return per_core.max().view(1, 1).to(torch.int32)


def reduce_expanded(yexp: Tensor, used: Tensor) -> Tensor:
    """Sum the used K rows of each token: [T * K, H] -> [T, H] fp32."""
    T, K = used.shape
    y = yexp.view(T, K, -1).float()
    y = torch.where(used.unsqueeze(-1) > 0, y, torch.zeros_like(y))
    return y.sum(1)


def moe_gather_prefill_ref(
    x: Tensor,
    aff: Tensor,
    gate_up: Tensor,
    down: Tensor,
    activation: str = "gelu_tanh",
) -> Tensor:
    """Torch reference: [T, H] fp32, the routed experts of each token, weighted."""
    I = down.shape[1]
    y = torch.zeros(x.shape[0], down.shape[2], dtype=torch.float32, device=x.device)
    xf = x.float()
    act = torch.nn.functional.silu if activation == "silu" else gelu_tanh
    for e in range(gate_up.shape[0]):
        rows = torch.nonzero(aff[:, e] != 0).flatten()
        if rows.numel() == 0:
            continue
        gu = xf[rows] @ gate_up[e].float()
        h = act(gu[:, :I]) * gu[:, I:]
        y[rows] += (h * aff[rows, e : e + 1].float()) @ down[e].float()
    return y


def moe_gather_prefill(
    x: Tensor,
    aff: Tensor,
    gate_up: Tensor,
    down: Tensor,
    top_k: int = 8,
    activation: str = "gelu_tanh",
    static_tiles: int | None = None,
    out_bf16: bool = False,
    num_weight_buffers: int = 0,
    prefetch_index: bool = False,
    gu_scale: Tensor | None = None,
    d_scale: Tensor | None = None,
) -> Tensor:
    """Run the routed experts of a prefill on one TP rank, each expert once.

    Args:
        x: [T, H] bf16, the post-norm tokens (T % 128 == 0 for the kernel).
        aff: [T, E] dense routing weights, 0 off each token's top-k (any sign).
        gate_up: [E, H, 2I] bf16, gate in the first I columns.
        down: [E, I, H] bf16.
        top_k: The experts per token.
        activation: The gate activation, "silu" or "gelu_tanh".
        static_tiles: Unrolled 128-row tiles per expert (None: mean load + 4
            standard deviations). Tiles past it run in a runtime-bounded loop,
            so the result does not depend on it.
        out_bf16: Write the expanded output in bf16 (half the bytes; each
            expert output is rounded before the sum).
        num_weight_buffers: Rotating expert-weight buffers of the kernel (0:
            the SBUF plan, 2 at the Gemma4 rank shape).
        prefetch_index: Load the token lists of all unrolled tiles in two
            DMAs before the expert loop (same result).

    Returns:
        [T, H] fp32, the partial sum of this rank.
    """
    if activation not in ACTIVATIONS:
        raise ValueError(f"activation must be one of {ACTIVATIONS}, got {activation!r}")
    if can_use_moe_gather_prefill(x, gate_up, top_k):
        T, E = aff.shape
        S = static_tiles_for(T, E, top_k) if static_tiles is None else int(static_tiles)
        S = max(0, min(T // 128, S))
        maskT, meta, ovm, used = gather_tables(aff, top_k, S)
        nc = get_logical_nc_config()
        ovtab = overflow_table(T, E, S, nc, device=aff.device)
        novf = overflow_count(ovm, nc)
        extra = {"num_weight_buffers": int(num_weight_buffers)} if num_weight_buffers else {}
        if prefetch_index:
            extra["prefetch_index"] = True
        if gu_scale is not None:
            extra["gu_scale"] = gu_scale.float().contiguous()
            extra["d_scale"] = d_scale.float().contiguous()
        yexp = _wrapped[nc](
            x.contiguous(),
            maskT,
            meta,
            ovm,
            ovtab,
            novf,
            gate_up,
            down,
            top_k=top_k,
            static_tiles=S,
            activation=activation,
            out_bf16=out_bf16,
            **extra,
        )
        return reduce_expanded(yexp, used)
    if gu_scale is not None:
        gate_up = gate_up.to(torch.bfloat16) * gu_scale.to(torch.bfloat16).unsqueeze(1)
        down = down.to(torch.bfloat16) * d_scale.to(torch.bfloat16).view(-1, 1, 1)
    return moe_gather_prefill_ref(x, aff, gate_up, down, activation)
