# SPDX-License-Identifier: Apache-2.0
"""Item-loop MoE prefill for one TP rank (bf16).

    y[t] = sum_{e in topk(t)} aff[t, e] * (act(x[t] @ Wg_e) * (x[t] @ Wu_e)) @ Wd_e

An item is a block of 128 token slots of one expert. An expert with c routed
tokens has ceil(c / 128) items, in expert order. The kernel
(moe_itemloop_prefill_kernel.py) runs the items in one dynamic loop: each
core has two roles (A, B), and while one role computes, the other loads the
weights and token rows of its next item. A role does not load the weights
again when its next item has the same expert. Each item adds its weighted
output rows into the core's partial with a scatter read-modify-write.

This module builds the item tables in torch (static shapes, no host sync),
and has the torch reference that CPU mode and unsupported shapes use.
"""

from __future__ import annotations

import logging

import os

import torch
from torch import Tensor

from vllm_neuron.functional.mlp import gelu_tanh
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

logger = logging.getLogger(__name__)

ACTIVATIONS = ("silu", "gelu_tanh")

_wrapped = None
_sbuf_plan = None
try:
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from .moe_itemloop_prefill_kernel import moe_itemloop_prefill_kernel
    from .moe_itemloop_prefill_kernel import sbuf_plan as _sbuf_plan

    _wrapped = wrap_nki(nki.jit()(moe_itemloop_prefill_kernel))
except Exception as e:  # noqa: BLE001
    logger.debug("moe_itemloop_prefill kernel unavailable, torch fallback only: %s", e)


# VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_TABLES=v2 builds the tables with fewer device
# ops (item_tables_v2). The tables are equal.
_TABLES_V2 = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_TABLES", "v1") == "v2"
# "router": build the tables from the router's expert indices (no top-k).
_TABLES_R = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_TABLES", "v1") in ("router", "nz")
# "nz": per-expert token lists from the nkilib find_nonzero_indices kernel (on chip),
# then gathers only (no scatter).
_TABLES_NZ = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_TABLES", "v1") == "nz"
# "nz" tables only above this many tokens (the nonzero kernel's fixed cost loses at 512).
_TABLES_NZ_MIN_TOKENS = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_TABLES_NZ_MIN_TOKENS", "2048"))
# Token slots per item (router tables only): 128 (default), 64 or 32.
_SLOTS = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_SLOTS", "128"))
# Prefill steps of up to this many tokens use _SLOTS; longer ones use 128 slots.
_SLOTS_MAX_TOKENS = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_SLOTS_MAX_TOKENS", "1000000"))
# Lane-major item order (router tables): the items of one expert stay on one lane.
_LANE_MAJOR = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_LANE_MAJOR", "0") == "1"
# Lane-major is used for prefills of more than this many tokens (it loses at 512).
_LANE_MAJOR_MIN_TOKENS = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_LANE_MAJOR_MIN_TOKENS", "0"))
# Router-table build options: one-hot matmul gathers, and index_copy for the slot scatter.
_TABLES_PLANES = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_TABLES_PLANES", "0") == "1"
_META_ARITH = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_META_ARITH", "0") == "1"
# VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_DEINT_ARITH=1: split the (token, weight) scatter
# buffer with multiply-reduces instead of strided column reads.
_TABLES_DEINT_ARITH = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_DEINT_ARITH", "0") == "1"
# VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_ONE_GATHER=1: gather the K weights and slots of
# each token in one call (router tables).
_TABLES_ONE_GATHER = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_ONE_GATHER", "0") == "1"
_TABLES_ONEHOT = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_TABLES_ONEHOT", "0") == "1"
_TABLES_INDEX_COPY = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_TABLES_INDEX_COPY", "0") == "1"
# Kernel options (profile-driven, task 020): trips per loop iteration, gate_up
# DMA pieces per item, and role B's loads on the Activation DMA queue.
_UNROLL = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_UNROLL", "2"))
_GU_SPLIT = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_GU_SPLIT", "2"))
_B_QUEUE_ACT = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_B_QUEUE_ACT", "0") == "1"
_EARLY_META = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_EARLY_META", "0") == "1"
_NROLES = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_ROLES", "2"))
_SPLIT_Q = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_SPLIT_QUEUES", "0") == "1"
_SCALE_H = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_SCALE_H", "0") == "1"
_GATHER_T = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_GATHER_T", "0") == "1"
_X_MOVING = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_X_MOVING", "0") == "1"
_NO_FOLD = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_NO_FOLD", "0") == "1"
_TWO_PARTIALS = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_TWO_PARTIALS", "0") == "1"
_META_SBUF = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_META_SBUF", "0") == "1"
_TAIL_DYN = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_TAIL_DYN", "0") == "1"
_COL_TILE_GU = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_COL_TILE_GU", "0") == "1"
# VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_FP8_ACT=1 (APPROXIMATION, with FP8 weights):
# per-token power-of-2 scaled e4m3 activations and FP8 double_row gate_up matmuls.
_FP8_ACT = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_FP8_ACT", "0") == "1"
# VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_PAIR=1 (exact): items of two half-items, each with
# its own expert, so two thin experts share one item (needs META_SBUF, 2 roles,
# applies to the SLOTS_MAX_TOKENS buckets).
_PAIR = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_PAIR", "0") == "1"
_NO_REUSE = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_NO_REUSE", "0") == "1"  # debug
# VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_TABLES_KERNEL=1 (exact): the counts / ranks / slot
# gathers of item_tables_r in one NKI kernel (item_tables_kernel.py).
_TABLES_KERNEL = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_TABLES_KERNEL", "0") == "1"
_ITK = None
try:
    import nki as _nki_itk
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki as _wrap_itk

    from .item_tables_kernel import item_tables_kernel as _itk_fn

    _ITK = _wrap_itk(_nki_itk.jit()(_itk_fn))
except Exception:  # noqa: BLE001
    _ITK = None
# VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_WEIGHT_RING=1 (needs META_SBUF, 2 roles): two
# weight buffers per role, the next trip's weights load during this trip.
_WEIGHT_RING = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_WEIGHT_RING", "0") == "1"
_SAME_DIST = 2 if _WEIGHT_RING else 1
_RING_NO_CROSS = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_RING_NO_CROSS", "0") == "1"
# VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_ROW_PAIRS=1 (needs META_SBUF, 2 roles, no ring):
# the main loop runs two table rows per iteration and the tail runs in 0/1-
# iteration chunks of U/2, U/4, ..., 1 trips, so a prefill has fewer loop edges.
_ROW_PAIRS = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_ROW_PAIRS", "0") == "1"


def table_sizes(T: int, E: int, K: int, nc: int, unroll: int = 2, nroles: int = 2,
                slots: int = 128) -> tuple[int, int, int]:
    """Return (NI, NPR, G): the static item bound, the loop iterations bound and
    the lanes (2 roles x nc cores).

    sum_e ceil(c_e / 128) <= T * K / 128 + E (and <= E * T / 128). The tables
    have NPR + 1 rows of ``unroll`` trips of G items: the rows of the loop, the
    last row (the trips past the loop and the next trip of the last loop
    iteration) and padding trips of no-op items.
    """
    G = nroles * nc
    SL = int(slots)
    NI = min(-(-T * K // SL) + E, E * (-(-T // SL)))
    ntr = -(-NI // G)
    NPR = -(-ntr // unroll)
    return NI, NPR, G


def _interleave_meta(tok: Tensor, ld: Tensor, NIT: int, SL: int) -> Tensor:
    """[NIT, SL, 2] int32 with (token, load index) pairs.

    ``torch.stack`` of the two planes lowers to a slow strided interleave on the
    device (~235 us per call at 512 tokens, 64-slot items). With
    VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_META_ARITH=1 the pairs are built with one
    broadcast multiply-add instead (exact in int32).
    """
    if ld.dim() == 1:
        ld = ld.unsqueeze(1).expand(NIT, SL)
    if _META_ARITH:
        sel = torch.arange(2, device=tok.device, dtype=torch.int32)  # [0, 1]
        t = tok.to(torch.int32).unsqueeze(-1)
        e = ld.to(torch.int32).unsqueeze(-1)
        return t * (1 - sel) + e * sel
    return torch.stack([tok, ld], dim=-1)


def _loop_counts(n_items: Tensor, G: int, U: int) -> Tensor:
    """[1, U] int32: the loop iterations (trips // U) and one 0/1 flag per tail trip.

    With VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_ROW_PAIRS (U a power of 2): [row pairs,
    odd row (0/1), then one 0/1 bit per tail chunk of U/2, U/4, ..., 1 trips, 0...].
    """
    trips = torch.floor((n_items + (G - 1)) / G)
    full = torch.floor(trips / float(U))
    rem = trips - float(U) * full
    if _ROW_PAIRS:
        npair = torch.floor(full / 2.0)
        cols = [npair, full - 2.0 * npair]
        c = U // 2
        while c >= 1:
            b = torch.floor(rem / float(c))
            cols.append(b)
            rem = rem - float(c) * b
            c //= 2
        cols += [torch.zeros_like(full)] * (U - len(cols))
        return torch.stack(cols, dim=-1).view(1, U).to(torch.int32)
    flags = [(rem > float(s_)).float() for s_ in range(U - 1)]
    return torch.stack([full] + flags, dim=-1).view(1, U).to(torch.int32)


def item_tables(aff: Tensor, top_k: int, nc: int, unroll: int = 2, nroles: int = 2):
    """Build the kernel tables from the dense routing weights.

    Args:
        aff: [T, E] routing weights, 0 where a token does not route to an
            expert (any sign). A row with more than top_k nonzero weights
            keeps the first top_k experts (ascending expert id).
        top_k: The experts per token.
        nc: The cores of the kernel (LNC).

    Returns:
        meta  [NPR + 1, U, G, 128, 2] int32 (U = unroll): for trip U j + s and lane l, the
              token of each slot (T = empty slot) and the weight index of the
              item (the expert, or >= E: the weights are not loaded, because
              the lane's previous item has the same expert or the item is a
              no-op).
        wts   [NPR + 1, U, G, 128, 1] fp32: the routing weight of each slot
              (0 for an empty slot).
        nloop [1, U] int32: (trips // U, then for s in 0..U-2: 1 if s < trips % U
              else 0), trips = ceil(items / G). For U = 2: (trips // 2, trips % 2).
        Item k is in trip k // G, lane k % G. Core p runs lane p (role A) and
        lane nc + p (role B).
    """
    T, E = aff.shape
    K = top_k
    dev = aff.device
    U = int(unroll)
    NI, NPR, G = table_sizes(T, E, K, nc, U, nroles)
    NIT = (NPR + 1) * U * G  # items in the tables
    NS = NIT * 128  # slots
    a = aff.float()
    m = (a != 0).float()
    ids = torch.arange(E, device=dev)
    upper = (ids.unsqueeze(1) < ids.unsqueeze(0)).float()  # [e', e] = e' < e
    keep = m * ((m @ upper) < K).float()  # the first K routed experts of each token
    cnt = keep.sum(0)  # [E]
    nb = torch.floor((cnt + 127.0) / 128.0)  # items per expert
    lower_inc = (ids.unsqueeze(1) <= ids.unsqueeze(0)).float()
    end = nb @ lower_inc  # inclusive prefix sum over experts [E]
    start = end - nb
    # rank of token t in the token list of expert e: exclusive prefix sum over
    # t, blocked by 128 (exact in fp32).
    TP = -(-T // 128) * 128
    kp = torch.nn.functional.pad(keep, (0, 0, 0, TP - T))
    TB = TP // 128
    kb = kp.view(TB, 128, E)
    i128 = torch.arange(128, device=dev)
    sl = (i128.unsqueeze(0) < i128.unsqueeze(1)).float()  # [i, i'] = i' < i
    intra = torch.einsum("ij,bje->bie", sl, kb)
    ib = torch.arange(TB, device=dev)
    slb = (ib.unsqueeze(0) < ib.unsqueeze(1)).float()
    pre = slb @ kb.sum(1)  # [TB, E]
    rank = (intra + pre.unsqueeze(1)).reshape(TP, E)[:T]
    # The K experts of each token (ascending id); unused positions are invalid.
    key = keep * (E - ids).float()
    val, esel = key.topk(K, dim=1)
    valid = val > 0
    slot = 128.0 * start[esel] + rank.gather(1, esel)
    tk = torch.arange(T, device=dev).unsqueeze(1)
    dump = NS + tk * K + torch.arange(K, device=dev).unsqueeze(0)
    dest = torch.where(valid, slot.long(), dump).flatten()
    tok_slot = torch.full((NS + T * K,), T, dtype=torch.int32, device=dev)
    tok_slot = tok_slot.scatter(0, dest, tk.expand(T, K).flatten().to(torch.int32))
    wsel = torch.where(valid, a.gather(1, esel), torch.zeros_like(val))
    w_slot = torch.zeros(NS + T * K, dtype=torch.float32, device=dev)
    w_slot = w_slot.scatter(0, dest, wsel.flatten())
    # Per item: the expert (E = no-op item) and the weight index.
    kidx = torch.arange(NIT, device=dev, dtype=torch.float32)
    ek = (end.unsqueeze(0) <= kidx.unsqueeze(1)).float().sum(1)  # [NIT]
    # A lane keeps its weights when its item has the expert of the item that last
    # used the same weight buffer: the previous trip, or two trips back with the
    # kernel's weight ring (VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_WEIGHT_RING).
    GD = G * _SAME_DIST
    same = torch.cat([torch.zeros(GD, device=dev, dtype=torch.bool), ek[GD:] == ek[:-GD]])
    ld = torch.where((ek >= E) | same, ek + E, ek).to(torch.int32)
    tok = tok_slot[:NS].view(NIT, 128)
    meta = torch.stack([tok, ld.unsqueeze(1).expand(NIT, 128)], dim=-1)
    meta = meta.reshape(NPR + 1, U, G, 128, 2).contiguous()
    wts = w_slot[:NS].reshape(NPR + 1, U, G, 128, 1).contiguous()
    nloop = _loop_counts(end[-1:], G, U)
    return meta, wts, nloop


def item_tables_r(aff: Tensor, index: Tensor, top_k: int, nc: int, unroll: int = 2, nroles: int = 2,
                  slots: int = 128, lane_major: bool = False, pair: bool = False):
    """``item_tables`` from the router's expert indices [T, K] (no top-k here).

    Each token routes to K distinct experts (``index`` holds them in any order;
    ``aff`` is nonzero at exactly those experts, or 0 on a padding row). The
    tables are equal to ``item_tables(aff, ...)``: a slot depends only on the
    (token, expert) pair, not on the order of a token's experts.
    """
    T, E = aff.shape
    K = top_k
    dev = aff.device
    U = int(unroll)
    SL_item = int(slots)
    if pair:
        # Two half-items per item: each half holds up to SL/2 tokens of one expert
        # (its own weights in the kernel), so two thin experts share one item.
        # Half-items are laid out consecutively in expert order; item k holds
        # halves 2k and 2k + 1. The slot arithmetic below runs on halves.
        assert not lane_major, "pair items need the default lane order"
        SL = SL_item // 2
        NIh, _, G = table_sizes(T, E, K, nc, U, nroles, SL)
        ntr = -(-(-(-NIh // 2)) // G)
        NPR = -(-ntr // U)
        NIT = (NPR + 1) * U * G  # items
        NH = 2 * NIT  # halves
    else:
        SL = SL_item
        NI, NPR, G = table_sizes(T, E, K, nc, U, nroles, SL)
        NIT = (NPR + 1) * U * G
        NH = NIT
    NS = NH * SL
    a = aff.float()
    if _TABLES_KERNEL and _ITK is not None and T % 128 == 0 and can_run_kernel(aff):
        # One NKI call for the counts, item offsets, ranks and the (slot, weight)
        # of every (token, k) pair (item_tables_kernel.py); torch keeps the scatter.
        dest_i, wv2, end2 = _ITK[get_logical_nc_config()](a.contiguous(), index.to(torch.int32).contiguous(), SL=SL, NS=NS)
        dest = dest_i.flatten().long()
        wv = wv2.flatten()
        end = end2.flatten()
        tk = torch.arange(T, device=dev).unsqueeze(1)
        return _tables_from_dest(dest, wv, end, tk, T, E, K, G, U, NIT, NH, NS, NPR, SL, SL_item, pair, lane_major, dev)
    keep = (a != 0).float()
    ids = torch.arange(E, device=dev)
    cnt = keep.sum(0)
    nb = torch.floor((cnt + float(SL - 1)) / float(SL))
    lower_inc = (ids.unsqueeze(1) <= ids.unsqueeze(0)).float()
    end = nb @ lower_inc
    start = end - nb
    TP = -(-T // 128) * 128
    kp = torch.nn.functional.pad(keep, (0, 0, 0, TP - T))
    TB = TP // 128
    kb = kp.view(TB, 128, E)
    i128 = torch.arange(128, device=dev)
    sl = (i128.unsqueeze(0) < i128.unsqueeze(1)).float()
    intra = torch.einsum("ij,bje->bie", sl, kb)
    ib = torch.arange(TB, device=dev)
    slb = (ib.unsqueeze(0) < ib.unsqueeze(1)).float()
    pre = slb @ kb.sum(1)
    # slot of (t, e) for every e, then pick the K routed experts of each token
    slot_te = float(SL) * start.unsqueeze(0) + (intra + pre.unsqueeze(1)).reshape(TP, E)[:T]
    esel = index.long().clamp(0, E - 1)
    if _TABLES_ONEHOT:
        # Gather the K (slot, weight) pairs of each token with a one-hot matmul
        # instead of gathers over [T, E] (exact: one nonzero term per sum; slots
        # are below 2^24 so fp32 holds them exactly).
        oh = (esel.unsqueeze(-1) == ids.view(1, 1, E)).float()  # [T, K, E]
        wsel = torch.einsum("tke,te->tk", oh, a)
        slot = torch.einsum("tke,te->tk", oh, slot_te)
    elif _TABLES_ONE_GATHER:
        # One [T, 2K] gather from [T, 2E] = [weights | slots] instead of two
        # [T, K] gathers (each is a separate GpSimd indirect DMA).
        both = torch.cat([a, slot_te], dim=-1).gather(1, torch.cat([esel, esel + E], dim=-1))
        wsel, slot = both[:, :K], both[:, K:]
    else:
        wsel = a.gather(1, esel)
        slot = slot_te.gather(1, esel)
    valid = wsel != 0
    tk = torch.arange(T, device=dev).unsqueeze(1)
    # Destination slot of each (token, k) pair; invalid pairs go to their own dump
    # slot past NS. In int32 (int64 index math is slow on the device; the values
    # are below 2^31).
    dump = (NS + tk * K + torch.arange(K, device=dev).unsqueeze(0)).to(torch.int32)
    dest = torch.where(valid, slot.to(torch.int32), dump).flatten().long()
    wv = torch.where(valid, wsel, torch.zeros_like(wsel)).flatten()
    return _tables_from_dest(dest, wv, end, tk, T, E, K, G, U, NIT, NH, NS, NPR, SL, SL_item, pair, lane_major, dev)


_NZ = None
if _TABLES_NZ:
    # Built at import: a lazy build inside the compiled forward changes a global
    # that Dynamo guards on, so the next bucket recompiles.
    try:
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki as _wrap_nki_nz

        from vllm_neuron.functional.moe.moe_blockwise import find_nonzero_indices_jit as _fnz_jit

        _NZ = _wrap_nki_nz(_fnz_jit)
    except Exception as e:  # noqa: BLE001
        logger.debug("find_nonzero_indices unavailable for nz tables: %s", e)


def _nonzero_lists(aff: Tensor):
    """[E, T] ascending token lists (-1 padded) and [E] counts of the routing mask, on chip."""
    T, E = aff.shape
    idx, cnt = _NZ[2](input_tensor=(aff != 0).to(torch.float32), chunk_size=min(T, 8192))
    return idx, cnt


def item_tables_nz(aff: Tensor, nz_idx: Tensor, nz_cnt: Tensor, top_k: int, nc: int, unroll: int = 2,
                   nroles: int = 2, slots: int = 128, lane_major: bool = False):
    """``item_tables_r`` from each expert's ascending token list (no scatter).

    ``nz_idx`` [E, T] int32 holds, for expert e, the tokens routed to e in
    ascending order followed by -1 (the output of nkilib find_nonzero_indices on
    the routing mask) and ``nz_cnt`` [E] their count. Slot s of item j holds
    token nz_idx[e, (j - start_e) * slots + s] for the expert e of item j: one
    gather from [E, T], the same order as the rank of item_tables. The tables
    are equal to ``item_tables_r``.
    """
    T, E = aff.shape
    K = top_k
    dev = aff.device
    U = int(unroll)
    SL = int(slots)
    NI, NPR, G = table_sizes(T, E, K, nc, U, nroles, SL)
    NIT = (NPR + 1) * U * G
    cnt = nz_cnt.float()
    nb = torch.floor((cnt + float(SL - 1)) / float(SL))
    ids = torch.arange(E, device=dev)
    lower_inc = (ids.unsqueeze(1) <= ids.unsqueeze(0)).float()
    end = nb @ lower_inc
    start = end - nb
    kidx = torch.arange(NIT, device=dev, dtype=torch.float32)
    ek = torch.bucketize(kidx, end, right=True)  # [NIT] long, E = past the last item
    ekc = ek.clamp(max=E - 1)
    pos = ((kidx - start[ekc]) * float(SL)).long().unsqueeze(1) + torch.arange(SL, device=dev).unsqueeze(0)  # [NIT, SL]
    live = (ek < E).unsqueeze(1) & (pos < cnt.long()[ekc].unsqueeze(1))
    flat = (ekc.unsqueeze(1) * T + pos.clamp(max=T - 1)).flatten()
    tok = nz_idx.reshape(-1)[flat].view(NIT, SL)
    tok = torch.where(live, tok, torch.full_like(tok, T))
    wsl = aff.float().reshape(-1)[(tok.clamp(max=T - 1).long() * E + ekc.unsqueeze(1)).flatten()].view(NIT, SL)
    wsl = torch.where(live, wsl, torch.zeros_like(wsl))
    ek = ek.float()
    if lane_major:
        n_items = end[-1:]
        trips = torch.floor((n_items + (G - 1)) / G)
        NTR = NIT // G
        kk = torch.arange(NTR, device=dev, dtype=torch.float32).unsqueeze(1)
        ll = torch.arange(G, device=dev, dtype=torch.float32).unsqueeze(0)
        src = ll * trips + kk
        lv = (kk < trips) & (src < n_items)
        srci = torch.where(lv, src, torch.full_like(src, float(NIT - 1))).long().flatten()
        ek = torch.where(lv.flatten(), ek[srci], torch.full_like(ek[srci], float(E)))
        tok = torch.where(lv.flatten().unsqueeze(1), tok[srci], torch.full_like(tok[srci], T))
        wsl = torch.where(lv.flatten().unsqueeze(1), wsl[srci], torch.zeros_like(wsl[srci]))
        nloop = _loop_counts(trips * G, G, U)
    else:
        nloop = _loop_counts(end[-1:], G, U)
    # A lane keeps its weights when its item has the expert of the item that last
    # used the same weight buffer: the previous trip, or two trips back with the
    # kernel's weight ring (VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_WEIGHT_RING).
    GD = G * _SAME_DIST
    same = torch.cat([torch.zeros(GD, device=dev, dtype=torch.bool), ek[GD:] == ek[:-GD]])
    ld = torch.where((ek >= E) | same, ek + E, ek).to(torch.int32)
    meta = torch.stack([tok.to(torch.int32), ld.unsqueeze(1).expand(NIT, SL)], dim=-1)
    meta = meta.reshape(NPR + 1, U, G, SL, 2).contiguous()
    wts = wsl.reshape(NPR + 1, U, G, SL, 1).contiguous()
    return meta, wts, nloop


def item_tables_v2(aff: Tensor, top_k: int, nc: int):
    """Build the same tables as ``item_tables`` with fewer device ops.

    The slot of a kept (token, expert) pair is ``128 * start[e] + rank[t, e]``.
    This builder scatters the [T, E] pairs directly, so it has no top-k and no
    gathers over the [T, K] selection. The item expert comes from a scatter of
    the item boundaries and one cumulative sum over the items, not from a
    compare over [items, E]. The tables are equal to ``item_tables``.
    """
    T, E = aff.shape
    K = top_k
    dev = aff.device
    NI, NPR, G = table_sizes(T, E, K, nc)
    NIT = (NPR + 1) * 2 * G
    NS = NIT * 128
    a = aff.float()
    m = (a != 0).float()
    ids = torch.arange(E, device=dev)
    upper = (ids.unsqueeze(1) < ids.unsqueeze(0)).float()
    keep = m * ((m @ upper) < K).float()
    cnt = keep.sum(0)
    nb = torch.floor((cnt + 127.0) / 128.0)
    lower_inc = (ids.unsqueeze(1) <= ids.unsqueeze(0)).float()
    end = nb @ lower_inc
    start = end - nb
    TP = -(-T // 128) * 128
    kp = torch.nn.functional.pad(keep, (0, 0, 0, TP - T))
    TB = TP // 128
    kb = kp.view(TB, 128, E)
    i128 = torch.arange(128, device=dev)
    sl = (i128.unsqueeze(0) < i128.unsqueeze(1)).float()
    intra = torch.einsum("ij,bje->bie", sl, kb)
    ib = torch.arange(TB, device=dev)
    slb = (ib.unsqueeze(0) < ib.unsqueeze(1)).float()
    pre = slb @ kb.sum(1)
    rank = (intra + pre.unsqueeze(1)).reshape(TP, E)[:T]
    # Slot of each (t, e) pair; pairs that are not kept go to one dump slot.
    slot = 128.0 * start.unsqueeze(0) + rank  # [T, E]
    dest = torch.where(keep > 0, slot, torch.full_like(slot, float(NS))).long().flatten()
    tk = torch.arange(T, device=dev, dtype=torch.int32).unsqueeze(1).expand(T, E).flatten()
    tok_slot = torch.full((NS + 1,), T, dtype=torch.int32, device=dev)
    tok_slot = tok_slot.scatter(0, dest, tk)
    w_slot = torch.zeros(NS + 1, dtype=torch.float32, device=dev)
    w_slot = w_slot.scatter(0, dest, (a * keep).flatten())
    # Item expert: +1 at the first item of each expert with items, then a
    # cumulative sum; items past the last expert's items are no-ops (E).
    has = nb > 0
    first = torch.where(has, start, torch.full_like(start, float(NIT))).long()
    bump = torch.zeros(NIT + 1, dtype=torch.float32, device=dev)
    # The value added at the first item of expert e is the gap in expert ids.
    prev_id = torch.cummax(torch.where(has, ids.float(), torch.full_like(start, -1.0)), 0).values
    prev_id = torch.cat([torch.full((1,), -1.0, device=dev), prev_id[:-1]])
    bump = bump.scatter_add(0, first, torch.where(has, ids.float() - prev_id, torch.zeros_like(start)))
    ek = torch.cumsum(bump[:NIT], 0) - 1.0
    ek = torch.where(torch.arange(NIT, device=dev, dtype=torch.float32) < end[-1], ek,
                     torch.full_like(ek, float(E)))
    # A lane keeps its weights when its item has the expert of the item that last
    # used the same weight buffer: the previous trip, or two trips back with the
    # kernel's weight ring (VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_WEIGHT_RING).
    GD = G * _SAME_DIST
    same = torch.cat([torch.zeros(GD, device=dev, dtype=torch.bool), ek[GD:] == ek[:-GD]])
    ld = torch.where((ek >= E) | same, ek + E, ek).to(torch.int32)
    tok = tok_slot[:NS].view(NIT, 128)
    meta = torch.stack([tok, ld.unsqueeze(1).expand(NIT, 128)], dim=-1)
    meta = meta.reshape(NPR + 1, 2, G, 128, 2).contiguous()
    wts = w_slot[:NS].reshape(NPR + 1, 2, G, 128, 1).contiguous()
    nloop = _loop_counts(end[-1:], G, 2)
    return meta, wts, nloop


def itemloop_emulate(x: Tensor, meta: Tensor, wts: Tensor, nloop: Tensor, gate_up: Tensor,
                     down: Tensor, activation: str = "gelu_tanh") -> Tensor:
    """What the kernel computes from the tables (torch, fp32; for tests).

    It runs the trips that the kernel runs (2 * pairs + tail) and the items of
    every lane, with the lane's weight buffer kept across items (a weight
    index >= E keeps the previous weights).
    """
    T, H = x.shape
    E, _, I2 = gate_up.shape
    I = I2 // 2
    _, _, G, _, _ = meta.shape
    act = torch.nn.functional.silu if activation == "silu" else gelu_tanh
    trips = int(nloop[0, 0]) * 2 + int(nloop[0, 1])
    m = meta.reshape(-1, G, 128, 2)
    w = wts.reshape(-1, G, 128)
    y = torch.zeros(T, H, dtype=torch.float32)
    held = [None] * G
    xf = torch.cat([x.float(), torch.zeros(1, H)])
    for i in range(trips):
        for lane in range(G):
            ld = int(m[i, lane, 0, 1])
            if ld < E:
                held[lane] = ld
            tok = m[i, lane, :, 0].long()
            ok = tok < T
            if not bool(ok.any()):
                continue
            e = held[lane]
            assert e is not None, "an item with tokens has no weights"
            gu = xf[tok[ok]] @ gate_up[e].float()
            h = act(gu[:, :I]) * gu[:, I:]
            y.index_add_(0, tok[ok], (h @ down[e].float()) * w[i, lane, ok].unsqueeze(1))
    return y


def moe_itemloop_prefill_ref(x: Tensor, aff: Tensor, gate_up: Tensor, down: Tensor,
                             activation: str = "gelu_tanh") -> Tensor:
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


def kernel_fits(H: int, I: int, out_bf16: bool = False, fp8: bool = False) -> bool:
    """Return whether the kernel's SBUF plan fits these shapes."""
    if _sbuf_plan is None:
        return False
    try:
        _sbuf_plan(H, I, out_bf16, slots=_SLOTS, wbytes=1 if fp8 else 2, pair=_PAIR)
    except AssertionError:
        return False
    return True


def can_use_moe_itemloop_prefill(x: Tensor, gate_up: Tensor, out_bf16: bool = False) -> bool:
    """Return whether the NKI kernel supports these inputs."""
    if _wrapped is None or not can_run_kernel(x):
        return False
    T, H = x.shape
    E, _, I2 = gate_up.shape
    return (
        T % 128 == 0
        and H % 128 == 0
        and I2 % 2 == 0
        and I2 // 2 <= 256
        and gate_up.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and kernel_fits(H, I2 // 2, out_bf16, fp8=gate_up.dtype == torch.float8_e4m3fn)
    )


def fp8_act_prescale(x: Tensor, h_valid: int) -> Tensor:
    """[T, H] bf16 -> x * 2^-e per token (exact), |x| <= 240, with 2^e in column
    H - 1 (a zero-weight pad column). The kernel rounds the scaled x to e4m3."""
    xf = x.float()
    amax = xf[:, :h_valid].abs().amax(-1, keepdim=True).clamp(min=1e-30)
    e = torch.ceil(torch.log2(amax / 240.0))
    sc = torch.exp2(e)
    xs = (xf * torch.exp2(-e))[:, : x.shape[1] - 1]
    return torch.cat([xs, sc], dim=-1).to(torch.bfloat16).contiguous()



def _tables_from_dest(dest, wv, end, tk, T, E, K, G, U, NIT, NH, NS, NPR, SL, SL_item, pair, lane_major, dev):
    """Scatter the (token, weight) pairs to their slots and build meta / wts / nloop
    (the second half of ``item_tables_r``)."""
    if _TABLES_PLANES:
        # Two plain scatters into separate planes: no [N, 2] interleave and no
        # strided de-interleave afterwards (the de-interleave was ~140 us/layer).
        tok_slot = torch.full((NS + T * K,), T, dtype=torch.int32, device=dev).scatter(
            0, dest, tk.expand(T, K).flatten().to(torch.int32))
        w_slot = torch.zeros(NS + T * K, dtype=torch.float32, device=dev).scatter(0, dest, wv)
    else:
        # tok and w in one scatter: both are fp32 values (tokens < 2^24 are exact).
        vals = torch.stack([tk.expand(T, K).float(), wv.view(T, K)], -1).view(-1, 2)
        tw = torch.stack([torch.full((NS + T * K,), float(T), device=dev), torch.zeros(NS + T * K, device=dev)], -1)
        tw = tw.index_copy(0, dest, vals) if _TABLES_INDEX_COPY else tw.scatter(0, dest.unsqueeze(1).expand(-1, 2), vals)
        if _TABLES_DEINT_ARITH:
            # De-interleave on a compute engine: a strided [:, 1] column read lowers
            # to an element-wise DMA (~165 us per call at 512 tokens, 64-slot items).
            # One nonzero term per sum, so the result is exact. A NaN/inf weight
            # (warmup garbage) would turn the token column into NaN through
            # NaN * 0 and send the kernel's x gather out of bounds, so the buffer
            # is made finite first (no-op on real routing).
            twn = torch.nan_to_num(tw[:NS], nan=0.0, posinf=0.0, neginf=0.0)
            # The selector comes from arange: a torch.tensor(list) constant arrived
            # uninitialized under parallel trace (out-of-bounds gather at warmup).
            sel = torch.arange(2, device=dev, dtype=torch.float32)  # [0, 1]
            tok_slot = (twn * (1.0 - sel)).sum(-1).clamp(0.0, float(T)).to(torch.int32)
            w_slot = (twn * sel).sum(-1)
        else:
            tok_slot = tw[:, 0].to(torch.int32)
            w_slot = tw[:, 1].contiguous()
    # Expert of item k: the number of experts whose items end at or before k.
    # A bucketize over the [E] end offsets ([NIT] work, not [NIT, E]).
    kidx = torch.arange(NH, device=dev, dtype=torch.float32)
    ek = torch.bucketize(kidx, end, right=True).float()
    tok = tok_slot[:NS].view(NIT, SL_item)
    wsl = w_slot[:NS].view(NIT, SL_item)
    if lane_major:
        # Lane l takes the items [l * TR, (l + 1) * TR) in expert order (TR trips,
        # the same for every lane), so the items of one expert stay on one lane
        # and its weights load once. Table position (trip k, lane l) = item l * TR + k.
        n_items = end[-1:]
        trips = torch.floor((n_items + (G - 1)) / G)  # [1]
        NTR = NIT // G
        kk = torch.arange(NTR, device=dev, dtype=torch.float32).unsqueeze(1)  # trip
        ll = torch.arange(G, device=dev, dtype=torch.float32).unsqueeze(0)  # lane
        src = ll * trips + kk  # item index for (trip, lane)
        live = (kk < trips) & (src < n_items)
        srci = torch.where(live, src, torch.full_like(src, float(NIT - 1))).long().flatten()
        # The last table item is always a no-op (the tables hold a spare row).
        ek_t = torch.where(live.flatten(), ek[srci], torch.full_like(ek[srci], float(E)))
        tok = torch.where(live.flatten().unsqueeze(1), tok[srci], torch.full_like(tok[srci], T))
        wsl = torch.where(live.flatten().unsqueeze(1), wsl[srci], torch.zeros_like(wsl[srci]))
        ek = ek_t
        nloop = _loop_counts(trips * G, G, U)
    elif pair:
        nloop = _loop_counts(torch.floor((end[-1:] + 1.0) / 2.0), G, U)
    else:
        nloop = _loop_counts(end[-1:], G, U)
    # A lane keeps its weights when its item has the expert of the item that last
    # used the same weight buffer: the previous trip, or two trips back with the
    # kernel's weight ring (VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_WEIGHT_RING). With
    # pair items each half has its own buffer: half h of item k follows half h of
    # item k - G (2G halves back).
    GD = G * _SAME_DIST * (2 if pair else 1)
    if _NO_REUSE:  # debug: always reload weights
        same = torch.zeros_like(ek, dtype=torch.bool)
    else:
        same = torch.cat([torch.zeros(GD, device=dev, dtype=torch.bool), ek[GD:] == ek[:-GD]])
    ld = torch.where((ek >= E) | same, ek + E, ek).to(torch.int32)
    if pair:
        ld = ld.view(NIT, 2, 1).expand(NIT, 2, SL).reshape(NIT, SL_item)
    meta = _interleave_meta(tok, ld, NIT, SL_item)
    meta = meta.reshape(NPR + 1, U, G, SL_item, 2).contiguous()
    wts = wsl.reshape(NPR + 1, U, G, SL_item, 1).contiguous()
    return meta, wts, nloop

def moe_itemloop_tables(T: int, aff: Tensor, top_k: int, expert_index: Tensor | None = None) -> tuple:
    """The kernel tables (meta, wts, nloop) for a [T, E] routing; ``T`` is the
    padded token count. Lets a caller build them ahead of the kernel call."""
    nc = get_logical_nc_config()
    if _TABLES_V2:
        return item_tables_v2(aff, top_k, nc)
    if _TABLES_R and expert_index is not None:
        sl = _SLOTS if T <= _SLOTS_MAX_TOKENS else 128
        lm = _LANE_MAJOR and T > _LANE_MAJOR_MIN_TOKENS
        if _NZ is not None and nc == 2 and T > _TABLES_NZ_MIN_TOKENS:
            nz_idx, nz_cnt = _nonzero_lists(aff)
            return item_tables_nz(aff, nz_idx, nz_cnt, top_k, nc, _UNROLL, _NROLES, sl, lm)
        return item_tables_r(aff, expert_index, top_k, nc, _UNROLL, _NROLES, sl, lm,
                             pair=_PAIR and T <= _SLOTS_MAX_TOKENS)
    return item_tables(aff, top_k, nc, _UNROLL, _NROLES)


def moe_itemloop_prefill(
    x: Tensor,
    aff: Tensor,
    gate_up: Tensor,
    down: Tensor,
    top_k: int = 8,
    activation: str = "gelu_tanh",
    h_valid: int | None = None,
    out_bf16: bool = False,
    expert_index: Tensor | None = None,
    tables: tuple | None = None,
    gu_scale: Tensor | None = None,
    d_scale: Tensor | None = None,
) -> Tensor:
    """Run the routed experts of a prefill on one TP rank, item by item.

    Args:
        x: [T, H] bf16 post-norm tokens (T % 128 == 0 for the kernel).
        aff: [T, E] dense routing weights, 0 off each token's top-k (any sign).
        gate_up: [E, H, 2I] bf16, gate in the first I columns.
        down: [E, I, H] bf16.
        top_k: The experts per token.
        activation: "silu" or "gelu_tanh".
        h_valid: Output columns (default H). The kernel computes and adds only
            the first h_valid columns (the rest of a padded hidden size is 0).
        out_bf16: Keep the partials and the output in bf16 (half the bytes;
            rounds after each expert add).

    Returns:
        [T, h_valid] fp32 (bf16 with out_bf16), the partial sum of this rank.
    """
    if activation not in ACTIVATIONS:
        raise ValueError(f"activation must be one of {ACTIVATIONS}, got {activation!r}")
    HV = x.shape[1] if h_valid is None else int(h_valid)
    if can_use_moe_itemloop_prefill(x, gate_up, out_bf16):
        nc = get_logical_nc_config()
        if tables is None:
            tables = moe_itemloop_tables(x.shape[0], aff, top_k, expert_index)
        meta, wts, nloop = tables
        kw = {}
        if _GU_SPLIT != 2:
            kw["gu_split"] = _GU_SPLIT
        if _B_QUEUE_ACT:
            kw["b_queue_act"] = True
        if _EARLY_META:
            kw["early_meta"] = True
        if _NROLES != 2:
            kw["nroles"] = _NROLES
        if _SPLIT_Q:
            kw["split_queues"] = True
        if _SCALE_H:
            kw["scale_h"] = True
        if _GATHER_T:
            kw["gather_t"] = True
        if _X_MOVING:
            kw["x_moving"] = True
        if _NO_FOLD and nc > 1:
            kw["no_fold"] = True
        if _TWO_PARTIALS:
            kw["two_partials"] = True
        if _META_SBUF:
            kw["meta_sbuf"] = True
            if _TAIL_DYN:
                kw["tail_dyn"] = True
        if _COL_TILE_GU:
            kw["col_tile_gu"] = True
        if _ROW_PAIRS:
            kw["row_pairs"] = True
        if _WEIGHT_RING:
            kw["weight_ring"] = True
            if _RING_NO_CROSS:
                kw["ring_no_cross"] = True
        if _PAIR and x.shape[0] <= _SLOTS_MAX_TOKENS:
            kw["pair"] = True
        if gu_scale is not None:
            kw["gu_scale"] = gu_scale.float().contiguous()
            kw["d_scale"] = d_scale.float().reshape(-1, 1).contiguous()
            if _FP8_ACT and HV < x.shape[1]:
                kw["fp8_act"] = True
                x = fp8_act_prescale(x, HV)
        res = _wrapped[nc](
            x.contiguous(), meta, wts, nloop, gate_up, down,
            activation=activation, h_valid=HV, out_bf16=out_bf16, **kw,
        )
        # At LNC2 the kernel also returns the two core partials (scratch).
        if kw.get("no_fold"):
            # The two core partials, added here (one torch add, fused by the compiler).
            return res[1] + res[2]
        return res[0] if isinstance(res, (tuple, list)) else res
    if gu_scale is not None:
        gate_up = gate_up.float() * gu_scale.float().unsqueeze(1)
        down = down.float() * d_scale.float().view(-1, 1, 1)
    y = moe_itemloop_prefill_ref(x, aff, gate_up, down, activation)[:, :HV]
    return y.to(torch.bfloat16) if out_bf16 else y
