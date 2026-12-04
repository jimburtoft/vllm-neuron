# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for the SWA block_table width invariant.

Regression coverage for the recompile-guard / SWA-OOB bug where
``execute_dummy_batch`` sized a SWA group's block_table at the un-clipped
window count (16) while warmup and runtime sized it at the full-context width
(8). The idle-DP dummy then dispatched to a different NEFF than the one
compiled at warmup:

    RuntimeError: Detected recompile ... block_table_tensor size mismatch
    at index 1. expected 8, actual 16

The fix folds the clip into ``_compute_swa_num_blocks`` itself (window count
clipped to ``ceil(max_model_len / (block_size * dcp))``), so warmup, runtime,
and the dummy path all derive the same width from one method. This test pins
that single source of truth.

The method also raises the count to a floor when the batch cannot batch-shard,
so an odd batch keeps the packed FP8 decode kernel. A batch-shardable bucket
keeps the window width. The invariant that still matters, and that
``test_width_never_exceeds_full_ctx_blocks`` asserts, is that the width never
exceeds the storage-backed full-context width.

It also covers the host-side SWA decode path that reads that width: the runner gathers the
window columns in numpy, remaps the null block to the DMA-skip sentinel in the same pass, and
reuses the last result when the inputs repeat. The earlier code gathered on the device, which
pulled the whole block table to the host and pushed the result back. The window frame must also
keep its last ``s_active`` slots free for the active tokens of a multi-token decode step.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_neuron.vllm.worker.neuron_model_runner import (
    _BLOCK_TABLE_STAGE_DEPTH,
    NULL_BLOCK_ID,
    PAD_SLOT_ID,
    NeuronModelRunner,
    _remap_null_block_to_sentinel,
    _SwaGroupState,
)


def _runner(max_model_len, dcp_size=1):
    """A NeuronModelRunner shell with just the fields _compute_swa_num_blocks
    touches — avoids standing up the full runner."""
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    runner = object.__new__(NeuronModelRunner)
    runner.max_model_len = max_model_len
    runner._dcp_size = dcp_size
    return runner


def _lnc():
    """The configured logical-NC degree, which scales the packed-FP8 floor."""
    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    return get_logical_nc_config()


def _pmax_window_blocks(sliding_window, block_size):
    """The pre-clip, P_MAX-aligned window count (what the method computes
    before clipping to full context)."""
    P_MAX = 128
    min_blocks = sliding_window // block_size + 1
    bpp = P_MAX // block_size
    return (min_blocks + bpp - 1) // bpp * bpp


class TestComputeSwaNumBlocks:
    def test_window_ge_max_model_len_clips_to_full_ctx(self):
        """THE REGRESSION: sw == max_model_len == 128, bs=16.

        The P_MAX-aligned window count is 16, but the whole sequence is only
        ceil(128/16)=8 blocks. The method must clip to 8 (storage-backed,
        identical across warmup / runtime / dummy) — not 16.
        """
        runner = _runner(max_model_len=128)
        assert _pmax_window_blocks(128, 16) == 16  # pre-clip
        assert runner._compute_swa_num_blocks(128, 16, 1) == 8  # post-clip

    def test_odd_batch_pads_to_packed_viable_floor(self):
        """An odd batch cannot batch-shard, so the width takes the floor."""
        floor = (2 * _lnc() * 128) // 16
        runner = _runner(max_model_len=2048)
        assert _pmax_window_blocks(128, 16) == 16
        assert runner._compute_swa_num_blocks(128, 16, 1) == max(16, floor)

    @pytest.mark.parametrize("bs", [2, 4, 8])
    def test_batch_shardable_keeps_window_width(self, bs):
        """A batch-shardable bucket keeps the packed kernel at the window
        width, so it must not take the floor."""
        runner = _runner(max_model_len=2048)
        assert bs % _lnc() == 0
        assert runner._compute_swa_num_blocks(128, 16, bs) == 16

    @pytest.mark.parametrize("bs", [1, 2, 4])
    def test_frame_is_a_multiple_of_pmax_times_lnc(self, bs):
        """A 512-token window at block_size 32 (Gemma4 E4B) needs 17 blocks.

        P_MAX alignment alone gives 20 blocks (640 tokens). The decode kernel
        shards that frame over the LNC cores for an odd batch, and it rejects
        the 320-token shard (NCC_INKI016). The frame must be a multiple of
        P_MAX * LNC tokens.
        """
        runner = _runner(max_model_len=8192)
        blocks = runner._compute_swa_num_blocks(512, 32, bs)
        assert (blocks * 32) % (128 * _lnc()) == 0
        assert blocks * 32 >= 512 + 32
        assert blocks == (24 if _lnc() == 2 else 20)

    @pytest.mark.parametrize(
        "window,bs,kernel_block_len", [(512, 1, 4), (512, 2, 4), (1024, 16, 8)]
    )
    def test_model_kernel_block_len_widens_the_frame(
        self, window, bs, kernel_block_len
    ):
        """A model hook aligns the frame to P_MAX * LNC * L tokens."""
        runner = _runner(max_model_len=16384)
        runner.model = type("M", (), {"swa_min_kernel_block_len": kernel_block_len})()
        align = 128 * _lnc() * kernel_block_len
        need = (window // 32 + 1) * 32
        assert runner._compute_swa_num_blocks(window, 32, bs) * 32 == (
            -(-need // align) * align
        )

    def test_large_window_clipped_by_full_ctx(self):
        """A window wider than max_model_len clips to full ctx."""
        runner = _runner(max_model_len=2048)
        # pre-clip window for sw=4096,bs=16 is 264; full ctx (2048/16) is 128.
        assert _pmax_window_blocks(4096, 16) == 264
        assert runner._compute_swa_num_blocks(4096, 16, 1) == 128

    @pytest.mark.parametrize("dcp_size", [1, 2, 4])
    def test_dcp_shrinks_full_ctx_blocks(self, dcp_size):
        """DCP divides the per-rank context, so full-ctx blocks shrink and the
        clip can bite sooner."""
        runner = _runner(max_model_len=128, dcp_size=dcp_size)
        dcp_block = 16 * dcp_size
        expected_full = (128 + dcp_block - 1) // dcp_block
        expected = min(_pmax_window_blocks(128, 16), expected_full)
        assert runner._compute_swa_num_blocks(128, 16, 1) == expected

    @pytest.mark.parametrize("bs", [1, 2, 4, 8])
    @pytest.mark.parametrize("dcp_size", [1, 2, 4])
    def test_width_never_exceeds_full_ctx_blocks(self, dcp_size, bs):
        """THE INVARIANT: never wider than the block_table actually is.

        This is what keeps warmup / runtime / dummy-batch shapes aligned. The
        original bug handed back the un-clipped window count (16) for a
        block_table that only held 8 blocks, so the dummy dispatched a shape the
        warmup NEFF was not compiled for and, once the recompile guard was
        silenced, the SWA kernel read out of bounds.

        The packed-FP8 floor may raise the width above what the window alone
        needs, which is harmless (the extra positions are masked). Exceeding the
        storage-backed width is not, so that is the bound asserted here.
        """
        for mml in (128, 256, 512, 2048, 8192):
            runner = _runner(max_model_len=mml, dcp_size=dcp_size)
            dcp_block = 16 * dcp_size
            full_ctx_blocks = (mml + dcp_block - 1) // dcp_block
            w = runner._compute_swa_num_blocks(128, 16, bs)
            assert w <= full_ctx_blocks
            assert w >= 1


def _rows(values: list[list[int]]) -> np.ndarray:
    return np.array(values, dtype=np.int32)


def _index(values: list[list[int]]) -> np.ndarray:
    return np.array(values, dtype=np.int64)


class TestGatherEquivalence:
    """The host gather must give the same values as a device gather and remap."""

    @pytest.mark.parametrize(
        ("table", "gather_index"),
        [
            ([[1, 2, 3, 4]], [[0, 1]]),
            ([[1, 2, 3, 4]], [[3, 2]]),
            ([[NULL_BLOCK_ID, 2, 3]], [[0, 2]]),
            ([[5, NULL_BLOCK_ID], [NULL_BLOCK_ID, 7]], [[1, 0], [0, 1]]),
            ([[9]], [[0]]),
        ],
        ids=["in-order", "reversed", "leading-null", "mixed-null", "single"],
    )
    def test_matches_a_gather_then_remap_reference(
        self, table: list[list[int]], gather_index: list[list[int]]
    ) -> None:
        """A gather then a remap equals a remap then a gather.

        The remap works element by element, so the two orders agree. That makes the reference
        an independent oracle rather than a restatement of the implementation.
        """
        rows, index = _rows(table), _index(gather_index)
        reference = _remap_null_block_to_sentinel(
            torch.from_numpy(np.take_along_axis(rows, index, axis=1).copy())
        )
        got = NeuronModelRunner._gather_swa_columns(_SwaGroupState(), rows, index)
        assert torch.equal(got, reference)

    def test_leaves_the_source_table_unchanged(self) -> None:
        """The gather must not write into the scheduler's own block table.

        A remap that wrote back into ``rows`` would destroy the raw table the caller compares
        against on the next step.
        """
        rows = _rows([[NULL_BLOCK_ID, 4, NULL_BLOCK_ID]])
        before = rows.copy()
        NeuronModelRunner._gather_swa_columns(_SwaGroupState(), rows, _index([[0, 2]]))
        np.testing.assert_array_equal(rows, before)

    def test_remaps_every_null_block(self) -> None:
        """A gathered null block must become the sentinel, so the DMA skips it."""
        rows = _rows([[NULL_BLOCK_ID, NULL_BLOCK_ID]])
        got = NeuronModelRunner._gather_swa_columns(
            _SwaGroupState(), rows, _index([[0, 1]])
        )
        assert got.tolist() == [[PAD_SLOT_ID, PAD_SLOT_ID]]


class TestGatherStagingRing:
    """The ring must not reuse a slot while an earlier device copy can read it."""

    def test_consecutive_gathers_use_distinct_slots(self) -> None:
        """Each gather writes to a different host array.

        The device copy can be asynchronous, so one reused array would let a later step
        overwrite what an earlier copy is still reading.
        """
        state = _SwaGroupState()
        rows, index = _rows([[1, 2]]), _index([[0, 1]])
        addresses = set()
        for value in range(_BLOCK_TABLE_STAGE_DEPTH):
            rows[0, 0] = value + 10
            got = NeuronModelRunner._gather_swa_columns(state, rows, index)
            addresses.add(got.data_ptr())
        assert len(addresses) == _BLOCK_TABLE_STAGE_DEPTH

    def test_the_slot_index_wraps_at_the_ring_depth(self) -> None:
        """The slot index returns to 0 after it reaches the depth of the ring."""
        state = _SwaGroupState()
        rows, index = _rows([[1, 2]]), _index([[0, 1]])
        for _ in range(_BLOCK_TABLE_STAGE_DEPTH):
            NeuronModelRunner._gather_swa_columns(state, rows, index)
        assert state.next_slot == 0

    def test_the_ring_depth_exceeds_the_engine_queue_depth(self) -> None:
        """The ring must stay deeper than the engine's in-flight window.

        That window is the async batch-queue depth, capped by NEURON_MAX_BATCH_QUEUE_DEPTH.
        Asserting against the constant rather than a literal means raising one without the
        other fails here.
        """
        from vllm_neuron.vllm.model_runner_v2_policy import (
            NEURON_MAX_BATCH_QUEUE_DEPTH,
        )

        assert _BLOCK_TABLE_STAGE_DEPTH > NEURON_MAX_BATCH_QUEUE_DEPTH

    def test_a_shape_change_rebuilds_the_ring(self) -> None:
        """A wider gather needs a new ring, or the copy raises or truncates."""
        state = _SwaGroupState()
        rows = _rows([[1, 2, 3, 4]])
        narrow = NeuronModelRunner._gather_swa_columns(state, rows, _index([[0, 1]]))
        assert narrow.shape == (1, 2)
        wide = NeuronModelRunner._gather_swa_columns(state, rows, _index([[0, 1, 2]]))
        assert wide.shape == (1, 3)
        assert wide.tolist() == [[1, 2, 3]]

    def test_a_dtype_change_rebuilds_the_ring(self) -> None:
        """A table of another dtype must not be cast into the existing ring."""
        state = _SwaGroupState()
        index = _index([[0, 1]])
        NeuronModelRunner._gather_swa_columns(state, _rows([[1, 2]]), index)
        got = NeuronModelRunner._gather_swa_columns(
            state, np.array([[3, 4]], dtype=np.int64), index
        )
        assert got.dtype == torch.int64
        # Values too: a ring that kept the old int32 buffer would hand back the old row.
        assert got.tolist() == [[3, 4]]


class TestSwaGroupState:
    """The per-group state must report a fit and a hit correctly."""

    def test_a_new_state_does_not_fit(self) -> None:
        assert not _SwaGroupState().fits((1, 2), np.dtype(np.int32))

    def test_a_reset_state_fits_its_own_shape_only(self) -> None:
        state = _SwaGroupState()
        state.reset((1, 2), np.dtype(np.int32))
        assert state.fits((1, 2), np.dtype(np.int32))
        assert not state.fits((1, 3), np.dtype(np.int32))
        assert not state.fits((1, 2), np.dtype(np.int64))

    def test_a_new_state_never_reports_a_hit(self) -> None:
        assert not _SwaGroupState().hits(_index([[0]]), _rows([[1]]))

    def test_a_reset_drops_the_last_result(self) -> None:
        """A shape change must not return the device tensors of the previous shape."""
        state = _SwaGroupState()
        state.gather_index = _index([[0, 1]])
        state.rows = _rows([[1, 2]])
        state.trimmed_table = torch.zeros(1, 2)
        state.position_offset = torch.zeros(1)
        state.reset((1, 3), np.dtype(np.int32))
        assert state.gather_index is None
        assert state.rows is None
        assert state.trimmed_table is None
        assert state.position_offset is None

    def test_a_hit_needs_equal_values_not_an_equal_object(self) -> None:
        """The cache must compare values, because the scheduler edits the table in place.

        Keeping a view of the host table would compare the new table against itself and report
        a hit on every step.
        """
        state = _SwaGroupState()
        rows, index = _rows([[1, 2]]), _index([[0, 1]])
        state.gather_index = index.copy()
        state.rows = rows.copy()
        state.trimmed_table = torch.zeros(1, 2)
        assert state.hits(index, rows)
        rows[0, 0] = 99
        assert not state.hits(index, rows)

    def test_a_hit_needs_a_result(self) -> None:
        """Saved inputs without a saved result must not report a hit."""
        state = _SwaGroupState()
        rows, index = _rows([[1, 2]]), _index([[0, 1]])
        state.gather_index = index.copy()
        state.rows = rows.copy()
        assert state.trimmed_table is None
        assert not state.hits(index, rows)


class TestSwaDecodeTensorCache:
    """The SWA result cache must store, hit, and miss on the real code path."""

    class _Runner:
        _compute_swa_decode_tensors = NeuronModelRunner._compute_swa_decode_tensors
        _gather_swa_columns = staticmethod(NeuronModelRunner._gather_swa_columns)
        _raw_block_table = staticmethod(NeuronModelRunner._raw_block_table)
        _cached_constant_tensor = NeuronModelRunner._cached_constant_tensor

        def __init__(
            self, num_computed: list[int], num_swa_blocks: int = 2, s_active: int = 1
        ) -> None:
            self.device = torch.device("cpu")
            self._swa_groups: dict = {}
            self._constant_tensors: dict = {}
            self.input_batch = SimpleNamespace(
                num_computed_tokens_cpu=np.array(num_computed, dtype=np.int32)
            )
            self._num_swa_blocks = num_swa_blocks
            self._s_active = s_active
            self.gathers = 0

        def _compute_swa_num_blocks(self, *args, **kwargs) -> int:
            # Accept any signature. The block-count sizing has its own test.
            return self._num_swa_blocks

        def _decode_token_threshold(self) -> int:
            return self._s_active

    @staticmethod
    def _blk_table(rows: np.ndarray) -> SimpleNamespace:
        buffer = SimpleNamespace(cpu=torch.from_numpy(rows), np=rows)
        return SimpleNamespace(block_table=buffer)

    def _call(self, runner, blk_table, padded_num_reqs=2):
        return runner._compute_swa_decode_tensors(
            blk_table,
            padded_num_reqs,
            sliding_window=128,
            block_size=64,
            kv_cache_group_id=0,
        )

    def test_the_second_call_returns_the_cached_tensors(self) -> None:
        """Equal inputs must return the identical objects, with no new gather.

        The earlier code gathered on the device, pulling the whole block table to the host and
        pushing the result back on every step.
        """
        runner = self._Runner([64, 64])
        rows = _rows([[1, 2, 3], [4, 5, 6]])
        first_table, first_offset = self._call(runner, self._blk_table(rows))
        second_table, second_offset = self._call(runner, self._blk_table(rows))
        assert first_table is second_table
        assert first_offset is second_offset

    def test_a_changed_block_table_misses(self) -> None:
        """A changed row must give a new result.

        The scheduler changes the host table in place, so the cache must compare values. It
        fails if the state keeps a view, because the kernel would read a stale table.
        """
        runner = self._Runner([64, 64])
        rows = _rows([[1, 2, 3], [4, 5, 6]])
        blk_table = self._blk_table(rows)
        first, _ = self._call(runner, blk_table)
        rows[0, 0] = 99
        second, _ = self._call(runner, blk_table)
        assert first is not second
        assert second.tolist() == [[99, 2], [4, 5]]

    def test_a_changed_context_length_misses(self) -> None:
        """A new context length moves the window, so the gather index changes.

        Keying on the block table alone leaves the window at an earlier step's position and
        the kernel reads the wrong blocks.
        """
        runner = self._Runner([64, 64])
        # A context of 192 tokens moves the window to block 2, so give 4 columns.
        rows = _rows([[1, 2, 3, 4], [5, 6, 7, 8]])
        first, first_offset = self._call(runner, self._blk_table(rows))
        runner.input_batch.num_computed_tokens_cpu = np.array(
            [192, 192], dtype=np.int32
        )
        second, second_offset = self._call(runner, self._blk_table(rows))
        assert first is not second
        assert not torch.equal(first_offset, second_offset)

    def test_the_cached_inputs_are_copies(self) -> None:
        """The state must hold copies of both inputs, not views.

        Aliasing the live host table compares it against itself, so every step reports a hit.
        """
        runner = self._Runner([64, 64])
        rows = _rows([[1, 2, 3], [4, 5, 6]])
        self._call(runner, self._blk_table(rows))
        state = runner._swa_groups[0]
        assert state.rows is not None
        assert not np.shares_memory(state.rows, rows)
        assert not np.shares_memory(state.gather_index, rows)

    def test_the_result_matches_an_independent_reference(self) -> None:
        """The trimmed table must equal a gather of the window columns, then a remap.

        This is the correctness oracle for the cached path.
        """
        runner = self._Runner([64, 64])
        rows = _rows([[1, NULL_BLOCK_ID, 3], [4, 5, NULL_BLOCK_ID]])
        trimmed, offset = self._call(runner, self._blk_table(rows))
        # ctx 64 // block 64 - 2 blocks + 1 = clamp(-1, min=0) = start block 0.
        expected = _remap_null_block_to_sentinel(torch.from_numpy(rows[:, 0:2].copy()))
        assert torch.equal(trimmed, expected)
        assert offset.tolist() == [0, 0]


class TestSwaDecodeFrameActiveTail:
    """The decode frame must keep its last ``s_active`` slots free of prior tokens.

    Decode attention writes the active K/V over those slots. GPT-OSS with Eagle3 (``s_active``
    4) or P-EAGLE (6) lost as many as 5 of its newest prior tokens on some steps.
    """

    WINDOW, BLOCK, FRAME_BLOCKS = 128, 16, 16  # The GPT-OSS geometry.

    def _frame(self, ctx, s_active, table_blocks=32):
        runner = TestSwaDecodeTensorCache._Runner(ctx, self.FRAME_BLOCKS, s_active)
        rows = np.arange(1, len(ctx) * table_blocks + 1, dtype=np.int32)
        blk_table = TestSwaDecodeTensorCache._blk_table(rows.reshape(len(ctx), -1))
        table, offset = runner._compute_swa_decode_tensors(
            blk_table, len(ctx), self.WINDOW, self.BLOCK, kv_cache_group_id=0
        )
        return table, offset.numpy()

    @pytest.mark.parametrize("s_active", [4, 6])
    def test_the_frame_holds_the_window_and_the_active_tail(self, s_active):
        ctx = np.arange(256, 256 + self.BLOCK)  # One context for each residue.
        _, offset = self._frame(ctx, s_active)
        assert (ctx - offset + s_active <= self.FRAME_BLOCKS * self.BLOCK).all()
        assert (offset <= ctx - self.WINDOW + 1).all()

    def test_one_token_decode_keeps_the_frame(self):
        ctx = np.arange(256, 256 + self.BLOCK)
        expected = (ctx // self.BLOCK - self.FRAME_BLOCKS + 1) * self.BLOCK
        assert (self._frame(ctx, 1)[1] == expected).all()

    def test_the_tail_can_go_past_the_block_table(self):
        # max_model_len 4096 gives 256 blocks. The frame of row 1 is blocks 241-256. The
        # batch has more rows than the table has blocks.
        ctx = np.full(257, 300)
        ctx[1] = 4094
        table, offset = self._frame(ctx, s_active=4, table_blocks=256)
        assert (offset == np.where(ctx == 4094, 241, 3) * self.BLOCK).all()
        assert table[1, -1] == PAD_SLOT_ID and (table[1, :-1] > 0).all()
