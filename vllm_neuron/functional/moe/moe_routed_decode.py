# SPDX-License-Identifier: Apache-2.0
"""Routed-row MoE decode (see moe_routed_decode_kernel.py): torch wrapper.

Builds the per-expert row tables on device from the affinities (``aff [R, E]``,
non-zero where an expert is routed, the POST_SCALE weight as the value), then
calls the kernel. NP (table slots per expert) is static per call shape:
``np_rows`` = mean + 5 sigma (a multiple of 8, at most 128 and at most R).

A (row, expert) pair past an expert's first NP list positions (a hot expert)
is not in the first table; ``overflow_passes`` extra passes cover the next
positions (128 each). The caller should zero the affinities of padded decode
rows (they are copies of a row and would all route to the same experts).
"""

from __future__ import annotations

import logging
import math
import os

import torch
from torch import Tensor

from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

logger = logging.getLogger(__name__)

_wrapped = None
try:
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from .moe_routed_decode_kernel import moe_routed_decode_kernel

    _wrapped = wrap_nki(nki.jit()(moe_routed_decode_kernel))
except Exception as e:  # noqa: BLE001
    logger.debug("moe_routed_decode kernel unavailable: %s", e)

# Upper bound on the table slots per expert (VLLM_NEURON_MOE_ROUTED_NP_MAX).
_NP_MAX = int(os.environ.get("VLLM_NEURON_MOE_ROUTED_NP_MAX", "128"))
# Lower bound on the table slots per expert (VLLM_NEURON_MOE_ROUTED_NP_MIN). A
# larger first table is nearly free (the kernel is weight-DMA bound) and lets
# the overflow pass, which reads every expert's weights again, be turned off.
_NP_MIN = int(os.environ.get("VLLM_NEURON_MOE_ROUTED_NP_MIN", "8"))


def np_rows(R: int, E: int, K: int) -> int:
    m = R * K / E
    n = int(math.ceil(m + 5.0 * math.sqrt(max(m, 1.0))))
    return max(8, min(128, _NP_MAX, R, max(_NP_MIN, -(-n // 8) * 8)))


def _rank_pos(aff: Tensor):
    """Exclusive prefix counts of the routing mask, as matmuls with strictly
    triangular 0/1 matrices (exact in fp32; a long cumsum does not lower)."""
    R, E = aff.shape
    mask = aff != 0
    m = mask.to(torch.float32)
    ie = torch.arange(E, device=aff.device)
    ir = torch.arange(R, device=aff.device)
    before_e = (ie.view(E, 1) < ie.view(1, E)).to(torch.float32)  # [E, E]: j < i
    before_r = (ir.view(R, 1) > ir.view(1, R)).to(torch.float32)  # [R, R]: r' < r
    rank = torch.matmul(m, before_e).to(torch.int32)  # slot of (r, e) among the row's experts
    pos = torch.matmul(before_r, m).to(torch.int32)  # position of r in expert e's row list
    return mask, rank, pos


def routed_tables(aff: Tensor, K: int, NP: int, start: int = 0):
    """aff [R, E] -> rows, wts, slots [E, NP] for list positions [start, start + NP).

    Scatter-free (a torch scatter lowers to one small DMA per element on Neuron):
    a one-hot over list positions O[e, s, r] = (pos[r, e] - start == s) & routed,
    then one batched matmul O[e] [NP, R] @ V[e] [R, 3] gives the row id, the
    weight and the slot of every table entry (exact in fp32: ids < 2**24).
    """
    R, E = aff.shape
    mask, rank, pos = _rank_pos(aff)
    dev = aff.device
    keep = mask & (rank < K)
    s_ids = torch.arange(NP, device=dev, dtype=torch.float32).view(1, NP, 1) + float(start)  # [1, NP, 1]
    posT = pos.t().to(torch.float32).unsqueeze(1)  # [E, 1, R]
    O = ((posT == s_ids) & keep.t().unsqueeze(1)).to(torch.float32)  # [E, NP, R]
    r_ids = torch.arange(R, device=dev, dtype=torch.float32).view(R, 1).expand(R, E)
    V = torch.stack([r_ids, aff.float(), r_ids * K + rank.to(torch.float32)], dim=-1)  # [R, E, 3]
    T = torch.bmm(O, V.permute(1, 0, 2).contiguous())  # [E, NP, 3]
    used = O.sum(dim=-1) > 0  # [E, NP]
    rows = torch.where(used, T[..., 0], torch.full_like(T[..., 0], float(R))).to(torch.int32)
    wts = torch.where(used, T[..., 1], torch.zeros_like(T[..., 1]))
    slots = torch.where(used, T[..., 2], torch.full_like(T[..., 2], float(R * K))).to(torch.int32)
    return rows.contiguous(), wts.contiguous(), slots.contiguous()


def slot_written(aff: Tensor, K: int, NP: int, start: int = 0) -> Tensor:
    """[R, K] bool: slot k of row r is written by the pass over list positions [start, start + NP).

    Scatter-free: slot k of row r holds the k-th routed expert of the row
    (rank == k), so written[r, k] = any_e (rank[r, e] == k) & in_pass[r, e],
    a [R, E] x [E]-reduction per k (one comparison and a sum over E).
    """
    R, E = aff.shape
    mask, rank, pos = _rank_pos(aff)
    hit = mask & (rank < K) & (pos >= start) & (pos < start + NP)  # [R, E]
    k_ids = torch.arange(K, device=aff.device, dtype=torch.int32).view(1, K, 1)
    oh = (rank.unsqueeze(1) == k_ids) & hit.unsqueeze(1)  # [R, K, E]
    return oh.to(torch.float32).sum(dim=-1) > 0


def can_use_moe_routed_decode(x: Tensor, gate_up: Tensor) -> bool:
    """Whether the routed kernel runs these inputs.

    The kernel assigns expert e to core e % NC, so E must split evenly over the
    LNC cores, and it tiles H in 512-column output tiles.
    """
    if _wrapped is None or not can_run_kernel(x):
        return False
    R, H = x.shape
    E = gate_up.shape[0]
    return (
        H % 512 == 0
        and E % get_logical_nc_config() == 0
        and gate_up.dtype in (torch.bfloat16, torch.float8_e4m3fn)
    )


def table_overflows(aff: Tensor, K: int, NP: int) -> Tensor:
    """0-dim bool: some expert has more routed rows than the NP table slots.

    Those (row, expert) pairs are not in the first table; without an overflow
    pass they are dropped. Identical rows route identically, so a step with many
    duplicate real rows can push one expert past NP even when the mean is low.
    """
    mask = (aff != 0).to(torch.float32)
    return mask.sum(dim=0).amax() > NP


def moe_routed_decode(
    x: Tensor,
    aff: Tensor,
    gate_up: Tensor,
    down: Tensor,
    top_k: int = 8,
    h_valid: int = 0,
    gu_scale: Tensor | None = None,
    d_scale: Tensor | None = None,
    overflow_passes: int = 0,
    fallback=None,
) -> Tensor:
    """y [R, H] = sum_e aff[:, e] * expert_e(x) over routed experts (gelu_tanh MLP).

    ``overflow_passes`` extra kernel calls cover experts with more than NP routed
    rows (each pass reads every expert's weights again). With
    ``overflow_passes=0`` a hot expert would lose rows; pass ``fallback`` (a
    callable returning the same ``[R, H]`` result, e.g. the dedup kernel) to
    take its output for the whole step whenever any expert overflows. The
    fallback runs every step (static graph) and is selected by ``torch.where``.
    """
    R, H = x.shape
    E = aff.shape[1]
    NP = np_rows(R, E, top_k)
    nc = get_logical_nc_config()
    rows, wts, slots = routed_tables(aff, top_k, NP)
    xp = torch.cat([x.to(torch.bfloat16), torch.zeros(1, H, dtype=torch.bfloat16, device=x.device)], dim=0)
    eids = torch.arange(E, dtype=torch.int32, device=x.device).view(1, E)
    extra = {}
    if gu_scale is not None:
        extra = {"gu_scale": gu_scale.float().contiguous(), "d_scale": d_scale.float().contiguous()}
    y = _wrapped[nc](xp, rows, wts, slots, gate_up, down, eids, K=top_k, h_valid=int(h_valid), **extra)
    y = y.view(R, top_k, H)
    # Only the slots of tabled (row, expert) pairs are written; mask the others
    # (uninitialized HBM).
    y = torch.where(slot_written(aff, top_k, NP).unsqueeze(-1), y, torch.zeros((), dtype=y.dtype, device=y.device))
    if overflow_passes and R > NP:
        # A hot expert (more than NP routed rows): extra passes over list
        # positions [p * NP2, (p + 1) * NP2) after the first NP. Each pass reads
        # all expert weights again (~0.7 ms), so keep NP covering the common case.
        NP2 = min(128, R)
        for p in range(overflow_passes):
            start = NP + p * NP2
            if start >= R:
                break
            r2, w2, s2 = routed_tables(aff, top_k, NP2, start=start)
            y2 = _wrapped[nc](xp, r2, w2, s2, gate_up, down, eids, K=top_k, h_valid=int(h_valid), **extra).view(R, top_k, H)
            y = torch.where(slot_written(aff, top_k, NP2, start=start).unsqueeze(-1), y2, y)
    out = y.float().sum(dim=1)
    if fallback is not None and not overflow_passes and R > NP:
        out = torch.where(table_overflows(aff, top_k, NP), fallback().float(), out)
    return out
