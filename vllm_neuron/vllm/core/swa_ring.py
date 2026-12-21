# SPDX-License-Identifier: Apache-2.0
"""SWA ring buffer (VLLM_NEURON_SWA_RING=1) for sliding-window KV groups.

Each sliding-window (SWA) KV group of a request keeps a fixed ring of
``ring_blocks = cdiv(window, block_size)`` blocks. The ring is the first
``ring_blocks`` blocks that vLLM allocated to the request for that group, in
block-table order. For Gemma3 (window 1024, block 32) the ring has 32 blocks and
``ring_slots = 1024`` slots.

Ring modulus
------------
The decode kernel (nkilib ``attention_tkg``) always places the K/V of the
active token at the last table slot ``s_prior - 1``. The decode mask also marks
that slot as the active slot. The ring therefore reserves the last slot. A
position ``p`` maps to the ring slot ``p % R`` with ``R = ring_slots - 1``
(1023 for Gemma3). The ``R`` ring slots then hold exactly the prior window
``[p - R, p - 1]`` at decode position ``p``. Gemma3 attends ``k >= p - 1023``,
so ``R = window - 1`` is sufficient when ``ring_slots == window``.

The write of position ``p`` overwrites the slot of position ``p - R``. The
decode step reads the cache before it writes it (the in-kernel update runs after
the attention, and the external scatter runs after the layer loop). Position
``p - R`` is inside the window of ``p``, so the step reads it first and then
replaces it.

Decode mask
-----------
Prior slot ``s`` is valid if ``s < min(p, R)``. Before the ring is full the
valid slots are ``[0, p)``, which is the linear layout. After that every ring
slot is valid. Pass ``pos_ids = min(p, R)`` and ``start_pos = 0``.

Prefill
-------
Prefill writes only the last ``R`` positions of the prompt to the ring, at
``p % R``. All earlier positions go to the null block. Single-shot prefill
attends the raw K/V, so it never reads this layout. Segmented prefill and
prefix caching read the linear layout, so the ring refuses them.

Block management
----------------
vLLM's ``SlidingWindowManager`` allocates blocks for the whole sequence and
frees out-of-window head blocks (``remove_skipped_blocks``). The ring blocks are
those head blocks, so the scheduler must keep them. ``RingSlidingWindowManager``
below replaces the SWA manager when the ring is on:

* ``get_num_skipped_tokens`` returns 0, so vLLM never frees a ring block, and
  ``remove_skipped_blocks`` frees nothing.
* ``get_num_blocks_to_allocate`` / ``allocate_new_blocks`` clamp the request to
  ``hold_blocks = ring_blocks + 1`` blocks (33 for Gemma3). The ring uses only
  the first ``ring_blocks`` blocks. The extra block is the "+1" of the planned
  admission charge (6 x 33 + full); it is held but not written.

A request then holds at most ``hold_blocks`` blocks for each SWA group, in both
the prefill phase and the decode phase. Admission charges exactly that.

This module imports nothing from vLLM at module level, so the arithmetic can be
checked on any CPU.
"""

from __future__ import annotations

import numpy as np


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def ring_blocks(sliding_window: int, block_size: int) -> int:
    """Blocks in the ring of one SWA group.

    Example:
        >>> ring_blocks(1024, 32)
        32
    """
    return cdiv(sliding_window, block_size)


def ring_slots(sliding_window: int, block_size: int) -> int:
    """Slots in the ring table (the decode ``s_prior``).

    Example:
        >>> ring_slots(1024, 32)
        1024
    """
    return ring_blocks(sliding_window, block_size) * block_size


def ring_modulus(sliding_window: int, block_size: int) -> int:
    """Ring modulus R. The last table slot is kept for the active token.

    Example:
        >>> ring_modulus(1024, 32)
        1023
    """
    return ring_slots(sliding_window, block_size) - 1


def hold_blocks(sliding_window: int, block_size: int) -> int:
    """Blocks one request holds for one SWA group when the ring is on.

    Example:
        >>> hold_blocks(1024, 32)
        33
    """
    return ring_blocks(sliding_window, block_size) + 1


def check_ring_geometry(sliding_window: int, block_size: int) -> None:
    """Raise unless the block size divides the sliding window.

    The ring holds R = ring_slots - 1 prior tokens, and the decode offset is
    max(0, p - R). The models compute their window start from the shifted
    position (clamp(min(p, R) - W + 1, 0)), which selects exactly the R prior
    slots only when ring_slots == W. With W % block_size != 0 the ring is
    longer than the window, and after the wrap the mask keeps up to
    ring_slots - W stale positions that are outside the window.

    Example:
        >>> check_ring_geometry(1024, 32)
        >>> check_ring_geometry(1000, 32)
        Traceback (most recent call last):
        ...
        ValueError: VLLM_NEURON_SWA_RING=1 needs the KV block size (32) to divide the sliding window (1000).
    """
    if sliding_window % block_size:
        raise ValueError(
            f"VLLM_NEURON_SWA_RING=1 needs the KV block size ({block_size}) to divide "
            f"the sliding window ({sliding_window})."
        )


def ring_slot_mapping(
    positions: np.ndarray,
    req_indices: np.ndarray,
    block_table: np.ndarray,
    block_size: int,
    sliding_window: int,
    null_slot: int = 0,
) -> np.ndarray:
    """Map the SWA positions of one step to ring slots in the paged cache.

    In one step each request keeps only its last R positions; earlier positions
    of the same step go to ``null_slot``. A single-shot prefill of L tokens then
    writes ``[L - R, L)`` and a decode step writes its one token. Distinct kept
    positions of one request never share a ring slot.

    Args:
        positions: Absolute token positions, one per scheduled token.
        req_indices: Row in ``block_table`` for each token.
        block_table: Raw host block table of the SWA group [rows, width].
        block_size: Tokens per block.
        sliding_window: Window of the group.
        null_slot: Discard slot (vLLM null block 0).

    Returns:
        int64 slot per token.

    Example:
        >>> bt = np.arange(1, 41).reshape(1, 40)
        >>> ring_slot_mapping(np.array([1023]), np.array([0]), bt, 32, 1024).tolist()
        [32]
    """
    R = ring_modulus(sliding_window, block_size)
    nb = ring_blocks(sliding_window, block_size)
    positions = np.asarray(positions, dtype=np.int64)
    req_indices = np.asarray(req_indices, dtype=np.int64)
    if positions.size == 0:
        return positions.copy()
    assert block_table.shape[1] >= nb, (block_table.shape, nb)
    r = positions % R
    blocks = block_table[req_indices, r // block_size].astype(np.int64)
    slots = blocks * block_size + (r % block_size)
    # Step end per request: keep [end - R, end).
    end = np.zeros(int(req_indices.max()) + 1, dtype=np.int64)
    np.maximum.at(end, req_indices, positions + 1)
    drop = positions < end[req_indices] - R
    # A ring block that is still the null block (not allocated) also discards.
    drop |= blocks == 0
    return np.where(drop, null_slot, slots)


def ring_table(
    block_table: np.ndarray, sliding_window: int, block_size: int
) -> np.ndarray:
    """Fixed decode table: the first ``ring_blocks`` columns of the block table.

    Example:
        >>> ring_table(np.arange(80).reshape(2, 40), 1024, 32).shape
        (2, 32)
    """
    return block_table[:, : ring_blocks(sliding_window, block_size)]


def ring_mask_pos(
    positions: np.ndarray, sliding_window: int, block_size: int
) -> np.ndarray:
    """Decode-mask end position: prior slot s is valid iff s < min(p, R).

    Example:
        >>> ring_mask_pos(np.array([0, 5, 1023, 4000]), 1024, 32).tolist()
        [0, 5, 1023, 1023]
    """
    return np.minimum(np.asarray(positions), ring_modulus(sliding_window, block_size))


def ring_table_width(
    sliding_window: int,
    block_size: int,
    num_decode_rows: int,
    lnc: int,
    full_ctx_blocks: int,
    p_max: int = 128,
) -> int:
    """Decode table width (blocks) of an SWA group with the ring on.

    The fixed ring of ``ring_blocks`` blocks, rounded up to ``2 * P_MAX`` tokens
    (each s_prior shard of the decode kernel must be a multiple of P_MAX at
    LNC=2), with the LNC floor of the trimmed table for a row bucket that does
    not batch-shard, clipped to the block-table width. The pad columns are null
    blocks past the ring modulus R, which the ring mask (s < min(p, R)) never
    selects.

    Example:
        >>> ring_table_width(2048, 32, 32, 2, 256)
        64
        >>> ring_table_width(128, 32, 1, 2, 256)
        16
    """
    n = ring_blocks(sliding_window, block_size)
    per = max(1, (2 * p_max) // block_size)
    n = -(-n // per) * per
    if num_decode_rows % lnc != 0:
        n = max(n, (2 * lnc * p_max) // block_size)
    return min(n, full_ctx_blocks)


def ring_decode_rows(
    block_rows: np.ndarray,
    num_blocks: np.ndarray,
    num_computed: np.ndarray,
    padded_num_reqs: int,
    width: int,
    sliding_window: int,
    block_size: int,
    pad_slot: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode kernel rows and KV position offsets of an SWA group with the ring on.

    Each row is the first ``width`` columns of the request's block table (the
    ring, then ``pad_slot`` past the allocated blocks), and its offset is
    ``max(0, p - R)``: the model's mask then ends at ``min(p, R)`` with window
    start 0, so prior slot ``s`` is valid iff ``s < min(p, R)``.

    Args:
        block_rows: ``[num_active, table_width]`` block ids of the active rows
            (scheduler order).
        num_blocks: ``[num_active]`` allocated block count of each row.
        num_computed: ``[num_active]`` tokens already in the KV cache (p).
        padded_num_reqs: Compiled row count.
        width: Table width from :func:`ring_table_width`.
        sliding_window: Window of the group.
        block_size: Tokens per block.
        pad_slot: Sentinel for an empty column or row.

    Returns:
        int32 ``[padded_num_reqs, width]`` rows and int32 ``[padded_num_reqs]`` offsets.

    Example:
        >>> rows, off = ring_decode_rows(np.arange(1, 41).reshape(1, 40), np.array([40]),
        ...                              np.array([5000]), 2, 32, 1024, 32)
        >>> rows[0, :3].tolist(), int(rows[1, 0]), off.tolist()
        ([1, 2, 3], -1, [3977, 0])
    """
    R = ring_modulus(sliding_window, block_size)
    out = np.full((padded_num_reqs, width), pad_slot, dtype=np.int32)
    offsets = np.zeros(padded_num_reqs, dtype=np.int32)
    n_act = block_rows.shape[0]
    cols = min(width, block_rows.shape[1])
    if n_act:
        valid = np.minimum(np.asarray(num_blocks, dtype=np.int64), cols)
        mask = np.arange(cols)[None, :] < valid[:, None]
        out[:n_act, :cols] = np.where(mask, block_rows[:, :cols], pad_slot)
        offsets[:n_act] = np.clip(np.asarray(num_computed, dtype=np.int64) - R, 0, None)
    return out, offsets


def ring_hold_blocks_for_tokens(
    num_tokens: int, sliding_window: int, block_size: int
) -> int:
    """Blocks the ring manager lets a request hold for ``num_tokens`` tokens.

    Example:
        >>> ring_hold_blocks_for_tokens(2050, 1024, 32)
        33
        >>> ring_hold_blocks_for_tokens(100, 1024, 32)
        4
    """
    return min(cdiv(num_tokens, block_size), hold_blocks(sliding_window, block_size))


def _init_ring_state(manager) -> None:
    """Set the ring state of an SWA manager: geometry check, hold count, admission cap.

    Shared by ``RingSlidingWindowManager.__init__`` and ``install_ring_managers``,
    which changes ``__class__`` and so skips ``__init__``.
    """
    check_ring_geometry(manager.sliding_window, manager.block_size)
    manager._ring_hold = hold_blocks(manager.sliding_window, manager.block_size)
    cap = manager.max_admission_blocks_per_request
    manager.max_admission_blocks_per_request = (
        manager._ring_hold if cap is None else min(cap, manager._ring_hold)
    )


def make_ring_manager_class(base_cls):
    """Return a SlidingWindowManager subclass that keeps a fixed ring per request.

    ``base_cls`` is vLLM's ``SlidingWindowManager``. The import stays in the
    caller so this module has no vLLM import.
    """

    class RingSlidingWindowManager(base_cls):
        """SWA manager for VLLM_NEURON_SWA_RING=1.

        Holds at most ``ring_blocks + 1`` blocks per request and never frees a
        block before the request ends. The model runner maps every position to
        a ring slot inside the first ``ring_blocks`` blocks.
        """

        def __init__(self, kv_cache_spec, **kwargs) -> None:
            super().__init__(kv_cache_spec, **kwargs)
            _init_ring_state(self)

        def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
            # The ring reuses the head blocks. Nothing is out of the window.
            return 0

        def remove_skipped_blocks(
            self, request_id, processed_computed_tokens, num_prompt_tokens=None
        ) -> None:
            return None

        def get_num_blocks_to_allocate(
            self,
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=False,
            **kwargs,
        ) -> int:
            num_tokens = min(num_tokens, self._ring_hold * self.block_size)
            return super().get_num_blocks_to_allocate(
                request_id,
                num_tokens,
                new_computed_blocks,
                total_computed_tokens,
                num_local_computed_tokens,
                min(num_tokens_main_model, num_tokens),
                apply_admission_cap=apply_admission_cap,
                **kwargs,
            )

        def allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model):
            num_tokens = min(num_tokens, self._ring_hold * self.block_size)
            return super().allocate_new_blocks(
                request_id, num_tokens, min(num_tokens_main_model, num_tokens)
            )

        def cache_blocks(
            self, request, num_tokens, retention_interval=None, **kwargs
        ) -> None:
            # Ring blocks are rewritten in place, so they are never a valid prefix hit.
            return None

    return RingSlidingWindowManager


def install_ring_managers(kv_cache_manager) -> int:
    """Swap every plain SlidingWindowManager of ``kv_cache_manager`` for the ring one.

    Call this right after the KV cache manager is built, before any request.

    Returns:
        Number of managers that were replaced.
    """
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

    ring_cls = make_ring_manager_class(SlidingWindowManager)
    n = 0
    for m in kv_cache_manager.coordinator.single_type_managers:
        if type(m) is SlidingWindowManager:
            assert not m.req_to_blocks, "install the SWA ring before the first request"
            m.__class__ = ring_cls
            _init_ring_state(m)
            n += 1
    return n
