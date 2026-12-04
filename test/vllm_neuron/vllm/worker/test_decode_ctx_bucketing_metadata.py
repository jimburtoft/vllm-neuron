# SPDX-License-Identifier: Apache-2.0
"""Unit tests for decode context-length bucketing in NeuronModelRunner.

Covers `_build_warmup_attention_metadata` shape selection, the pure
runtime helper `_decode_ctx_blocks_from_max_decode_ctx_len`, and the
`_build_attention_metadata` runtime decode trim path. Runs in CPU mode.
"""

import numpy as np
import pytest
import torch
from unittest.mock import MagicMock
from types import SimpleNamespace


@pytest.fixture(autouse=True)
def _cpu_mode(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_CPU_MODE", "1")


def _make_minimal_runner(
    max_model_len: int = 16384,
    block_size: int = 32,
    decode_context_length_buckets: list[int] | None = None,
):
    """Build a NeuronModelRunner with only the fields exercised by these tests.

    The full constructor pulls in distributed groups, models, etc. We
    instead instantiate via __new__ and set the fields the methods read.
    """
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner
    from vllm_neuron.model.neuron_config import NeuronConfig

    runner = NeuronModelRunner.__new__(NeuronModelRunner)
    runner.max_model_len = max_model_len
    runner.device = torch.device("cpu")
    runner.neuron_config = NeuronConfig(
        decode_context_length_buckets=decode_context_length_buckets,
    )
    runner.drafter = None
    runner.is_dflash_spec = False
    # `_decode_ctx_blocks_from_max_decode_ctx_len` and `_build_warmup_attention_metadata`
    # divide the block-table seq dim by max(_dcp_size, 1). Tests don't
    # exercise DCP; pin to 1 so the math is naive block_size.
    runner._dcp_size = 1
    runner.cp_world_size = 1
    # vllm_config is read by other code paths (e.g. logging) but the bucket
    # selection itself no longer touches DP — the reduce now lives in
    # `_get_dp_padding`, which the runtime tests bypass entirely. Pin dp_size=1
    # to keep any incidental DP-active checks short-circuiting.
    runner.vllm_config = MagicMock()
    runner.vllm_config.parallel_config.data_parallel_size = 1
    # _build_warmup_attention_metadata reads kv_cache_config to enumerate
    # groups. Provide one full-attention group with a fake spec.
    fake_spec = MagicMock()
    fake_spec.block_size = block_size
    # Make isinstance(spec, SlidingWindowSpec) return False — i.e., default Mock
    # is fine, the import-side checks `isinstance(spec, SlidingWindowSpec)`.
    fake_group = MagicMock()
    fake_group.kv_cache_spec = fake_spec
    fake_group.layer_names = ["layer.0"]
    runner.kv_cache_config = MagicMock()
    runner.kv_cache_config.kv_cache_groups = [fake_group]
    runner.uses_mrope = False
    return runner


class TestBuildWarmupAttentionMetadataSeqBucket:
    """`_build_warmup_attention_metadata` should size block_table by ctx_bucket."""

    def test_seq_bucket_none_uses_max_model_len(self):
        runner = _make_minimal_runner(max_model_len=16384, block_size=32)
        meta = runner._build_warmup_attention_metadata(
            num_tokens=1, num_reqs=1, ctx_bucket=None
        )
        block_tensor = meta["layer.0"]["block_table_tensor"]
        # 16384 / 32 = 512
        assert block_tensor.shape == (1, 512)

    def test_seq_bucket_set_overrides_max_model_len(self):
        runner = _make_minimal_runner(
            max_model_len=16384,
            block_size=32,
            decode_context_length_buckets=[2048, 4096],
        )
        meta = runner._build_warmup_attention_metadata(
            num_tokens=1, num_reqs=1, ctx_bucket=2048
        )
        block_tensor = meta["layer.0"]["block_table_tensor"]
        # 2048 / 32 = 64
        assert block_tensor.shape == (1, 64)
        offset = meta["layer.0"]["swa_kv_pos_offset"]
        assert offset.shape == (1,)
        assert torch.all(offset == 0)

    def test_seq_bucket_equals_max_model_len_path(self):
        """ctx_bucket == max_model_len must produce the same shape as None."""
        runner = _make_minimal_runner(max_model_len=16384, block_size=32)
        m_none = runner._build_warmup_attention_metadata(
            num_tokens=1, num_reqs=1, ctx_bucket=None
        )
        m_max = runner._build_warmup_attention_metadata(
            num_tokens=1, num_reqs=1, ctx_bucket=16384
        )
        assert (
            m_none["layer.0"]["block_table_tensor"].shape
            == m_max["layer.0"]["block_table_tensor"].shape
        )


class TestDecodeCtxBucketFromMaxDecodeCtxLen:
    """`_decode_ctx_bucket_from_max_decode_ctx_len` picks the bucket *boundary*.

    Shared source of truth for the raw-ctx → boundary mapping used by both the
    runtime decode path (`_decode_ctx_blocks_from_max_decode_ctx_len`) and the
    idle-DP dummy path (`execute_dummy_batch`). Returns None when bucketing is
    unset so the caller falls back to max_model_len.
    """

    def test_no_buckets_returns_none(self):
        runner = _make_minimal_runner(max_model_len=16384, block_size=32)
        assert (
            runner._decode_ctx_bucket_from_max_decode_ctx_len(
                max_decode_ctx_len=100, max_num_draft_tokens=0
            )
            is None
        )

    def test_smallest_bucket_boundary(self):
        runner = _make_minimal_runner(
            max_model_len=16384,
            block_size=32,
            decode_context_length_buckets=[2048, 4096],
        )
        # max_decode_ctx_len=100 → needed=101 → smallest bucket boundary 2048
        assert (
            runner._decode_ctx_bucket_from_max_decode_ctx_len(
                max_decode_ctx_len=100, max_num_draft_tokens=0
            )
            == 2048
        )

    def test_boundary_switch_and_spec_headroom(self):
        runner = _make_minimal_runner(
            max_model_len=16384,
            block_size=32,
            decode_context_length_buckets=[2048, 4096],
        )
        # 2046 + 1 = 2047 -> 2048. Three draft tokens need 2046 + 6 = 2052 -> 4096.
        assert (
            runner._decode_ctx_bucket_from_max_decode_ctx_len(
                max_decode_ctx_len=2046, max_num_draft_tokens=0
            )
            == 2048
        )
        assert (
            runner._decode_ctx_bucket_from_max_decode_ctx_len(
                max_decode_ctx_len=2046, max_num_draft_tokens=3
            )
            == 4096
        )

    def test_eagle_recurrent_loop_headroom_crosses_bucket(self):
        runner = _make_minimal_runner(
            max_model_len=16384,
            block_size=32,
            decode_context_length_buckets=[8192, 10240],
        )
        # The target needs six positions. The Eagle draft loop needs four more.
        assert (
            runner._decode_ctx_bucket_from_max_decode_ctx_len(
                max_decode_ctx_len=10234, max_num_draft_tokens=5
            )
            == 16384
        )

    def test_dflash_query_block_adds_bonus_position_headroom(self):
        runner = _make_minimal_runner(
            max_model_len=16384,
            block_size=32,
            decode_context_length_buckets=[8192, 10240],
        )
        runner.is_dflash_spec = True
        # Eagle fits exactly: 10230 + 2*5 = 10240. DFlash follows the target
        # with a six-position query block and needs 10230 + 2*(5+1) = 10242.
        assert (
            runner._decode_ctx_bucket_from_max_decode_ctx_len(
                max_decode_ctx_len=10230, max_num_draft_tokens=5
            )
            == 16384
        )

    def test_dflash_partial_verify_keeps_draft_block_headroom(self):
        """K below block_size - 1: K + 1 target rows, then the full query block."""
        runner = _make_minimal_runner(
            max_model_len=16384,
            block_size=32,
            decode_context_length_buckets=[8192, 10240],
        )
        runner.is_dflash_spec = True
        runner.drafter = SimpleNamespace(block_size=16)
        # K = 7: 10216 + 8 + 16 = 10240 fits; one more position does not.
        assert (
            runner._decode_ctx_bucket_from_max_decode_ctx_len(
                max_decode_ctx_len=10216, max_num_draft_tokens=7
            )
            == 10240
        )
        assert (
            runner._decode_ctx_bucket_from_max_decode_ctx_len(
                max_decode_ctx_len=10217, max_num_draft_tokens=7
            )
            == 16384
        )
        # K = 15 = block_size - 1: the same headroom as before, 2 * (K + 1).
        assert (
            runner._decode_ctx_bucket_from_max_decode_ctx_len(
                max_decode_ctx_len=10208, max_num_draft_tokens=15
            )
            == 10240
        )
        assert (
            runner._decode_ctx_bucket_from_max_decode_ctx_len(
                max_decode_ctx_len=10209, max_num_draft_tokens=15
            )
            == 16384
        )

    def test_fallback_to_max_model_len_boundary(self):
        runner = _make_minimal_runner(
            max_model_len=16384,
            block_size=32,
            decode_context_length_buckets=[2048, 4096],
        )
        # needed exceeds all configured buckets → max_model_len fallback boundary
        assert (
            runner._decode_ctx_bucket_from_max_decode_ctx_len(
                max_decode_ctx_len=8000, max_num_draft_tokens=0
            )
            == 16384
        )


class TestDecodeCtxBlocksFromMaxDecodeCtxLen:
    """`_decode_ctx_blocks_from_max_decode_ctx_len` picks the right per-group block count.

    Caller is expected to supply the (DP-synced) max_decode_ctx_len — the helper itself
    is now pure: no input_batch read, no all-reduce. The DP coordination
    happens upstream in `_get_dp_padding`.
    """

    def test_no_buckets_returns_full(self):
        runner = _make_minimal_runner(max_model_len=16384, block_size=32)
        result = runner._decode_ctx_blocks_from_max_decode_ctx_len(
            max_decode_ctx_len=0, block_size=32, max_num_draft_tokens=0
        )
        # 16384 / 32 = 512
        assert result == 512

    def test_smallest_bucket_fits(self):
        runner = _make_minimal_runner(
            max_model_len=16384,
            block_size=32,
            decode_context_length_buckets=[2048, 4096],
        )
        # max_decode_ctx_len=100 → needed_seq=101 → smallest bucket 2048 → 64 blocks
        result = runner._decode_ctx_blocks_from_max_decode_ctx_len(
            max_decode_ctx_len=100, block_size=32, max_num_draft_tokens=0
        )
        assert result == 64

    def test_bucket_switch_at_boundary(self):
        runner = _make_minimal_runner(
            max_model_len=16384,
            block_size=32,
            decode_context_length_buckets=[2048, 4096],
        )
        # max_decode_ctx_len=2048 → needed_seq=2049 → next bucket 4096 → 128 blocks
        result = runner._decode_ctx_blocks_from_max_decode_ctx_len(
            max_decode_ctx_len=2048, block_size=32, max_num_draft_tokens=0
        )
        assert result == 4096 // 32

    def test_fallback_to_max_model_len(self):
        runner = _make_minimal_runner(
            max_model_len=16384,
            block_size=32,
            decode_context_length_buckets=[2048, 4096],
        )
        # max_decode_ctx_len=4096 → needed=4097 → no bucket fits → fallback=16384 → 512 blocks
        result = runner._decode_ctx_blocks_from_max_decode_ctx_len(
            max_decode_ctx_len=4096, block_size=32, max_num_draft_tokens=0
        )
        assert result == 512

    def test_spec_decode_increases_needed_seq(self):
        runner = _make_minimal_runner(
            max_model_len=16384,
            block_size=32,
            decode_context_length_buckets=[2048, 4096],
        )
        # No speculation needs 2047 positions and 64 blocks.
        # Three draft tokens need 2052 positions and 128 blocks.
        result_no_spec = runner._decode_ctx_blocks_from_max_decode_ctx_len(
            max_decode_ctx_len=2046, block_size=32, max_num_draft_tokens=0
        )
        result_spec = runner._decode_ctx_blocks_from_max_decode_ctx_len(
            max_decode_ctx_len=2046, block_size=32, max_num_draft_tokens=3
        )
        assert result_no_spec == 64
        assert result_spec == 128

    def test_idle_rank_max_decode_ctx_len_zero(self):
        """Idle DP rank passes max_decode_ctx_len=0 (post-MAX-reduce of [0, ..., busy]
        becomes the busy rank's value, but pre-reduce it's 0). Check the
        local helper picks the smallest bucket for max_decode_ctx_len=0, since the DP
        reduce (when active) handles promotion to the busy rank's choice."""
        runner = _make_minimal_runner(
            max_model_len=16384,
            block_size=32,
            decode_context_length_buckets=[2048, 4096],
        )
        # needed_seq=1 → smallest bucket 2048 → 64 blocks
        result = runner._decode_ctx_blocks_from_max_decode_ctx_len(
            max_decode_ctx_len=0, block_size=32, max_num_draft_tokens=0
        )
        assert result == 64

    # No SWA test for `_decode_ctx_blocks_from_max_decode_ctx_len`: the SWA path bypasses
    # this helper entirely. `_build_attention_metadata` routes SWA groups
    # to `_compute_swa_decode_tensors` first; the helper is only invoked
    # for non-SWA groups when decode_context_length_buckets is set. SWA × bucket
    # composition is covered indirectly by the runtime tests in
    # `TestBuildAttentionMetadataDecodeTrim`.


class TestBuildAttentionMetadataDecodeTrim:
    """Runtime decode trim path in `_build_attention_metadata`."""

    def _make_runner_with_input_batch(
        self,
        max_model_len: int,
        block_size: int,
        decode_context_length_buckets: list[int] | None,
        ctx_per_req: list[int],
        padded_num_reqs: int,
    ):
        runner = _make_minimal_runner(
            max_model_len=max_model_len,
            block_size=block_size,
            decode_context_length_buckets=decode_context_length_buckets,
        )

        # Build a fake input_batch with a block_table that returns the full
        # tensor at max_model_len shape; runtime will slice to bucket_blocks.
        full_blocks = (max_model_len + block_size - 1) // block_size
        full_block_table = torch.arange(
            padded_num_reqs * full_blocks, dtype=torch.int32
        ).reshape(padded_num_reqs, full_blocks)

        slot_mapping_gpu = torch.zeros(padded_num_reqs, dtype=torch.int64)

        block_table_obj = MagicMock()
        block_table_obj.get_device_tensor = MagicMock(return_value=full_block_table)
        block_table_obj.get_cpu_tensor = MagicMock(return_value=full_block_table)
        block_table_obj.slot_mapping = MagicMock()
        block_table_obj.slot_mapping.gpu = slot_mapping_gpu

        input_batch = MagicMock()
        input_batch.block_table = [block_table_obj]
        # Pad ctx_per_req with zeros for unused rows
        ctx_padded = list(ctx_per_req) + [0] * (padded_num_reqs - len(ctx_per_req))
        input_batch.num_computed_tokens_cpu = np.array(ctx_padded, dtype=np.int32)
        runner.input_batch = input_batch
        runner._is_synthetic_model = False
        return runner

    def test_no_buckets_no_swa_returns_full_shape(self):
        """Default behavior: block_table_tensor is full max_model_len shape."""
        runner = self._make_runner_with_input_batch(
            max_model_len=16384,
            block_size=32,
            decode_context_length_buckets=None,
            ctx_per_req=[100, 100],
            padded_num_reqs=2,
        )
        meta = runner._build_attention_metadata(
            padded_num_reqs=2,
            total_num_scheduled_tokens=2,
            max_query_len=1,
            max_num_draft_tokens=0,
            max_decode_ctx_len=max([100, 100]),
        )
        block_tensor = meta["layer.0"]["block_table_tensor"]
        assert block_tensor.shape == (2, 512)  # 16384/32

    def test_buckets_set_decode_step_trims_to_bucket(self):
        runner = self._make_runner_with_input_batch(
            max_model_len=16384,
            block_size=32,
            decode_context_length_buckets=[2048, 4096],
            ctx_per_req=[100, 100],
            padded_num_reqs=2,
        )
        meta = runner._build_attention_metadata(
            padded_num_reqs=2,
            total_num_scheduled_tokens=2,
            max_query_len=1,
            max_num_draft_tokens=0,
            max_decode_ctx_len=max([100, 100]),
        )
        # needed=101 → smallest bucket 2048 → 64 blocks
        assert meta["layer.0"]["block_table_tensor"].shape == (2, 64)

    def test_buckets_set_prefill_step_no_trim(self):
        """Prefill (max_query_len > decode_token_threshold) keeps full shape."""
        runner = self._make_runner_with_input_batch(
            max_model_len=16384,
            block_size=32,
            decode_context_length_buckets=[2048, 4096],
            ctx_per_req=[100],
            padded_num_reqs=1,
        )
        meta = runner._build_attention_metadata(
            padded_num_reqs=1,
            total_num_scheduled_tokens=512,
            max_query_len=512,
            max_num_draft_tokens=0,
            max_decode_ctx_len=100,
        )
        assert meta["layer.0"]["block_table_tensor"].shape == (1, 512)

    def test_buckets_set_fallback_when_max_decode_ctx_len_exceeds_bucket(self):
        runner = self._make_runner_with_input_batch(
            max_model_len=16384,
            block_size=32,
            decode_context_length_buckets=[2048, 4096],
            ctx_per_req=[8000, 100],
            padded_num_reqs=2,
        )
        meta = runner._build_attention_metadata(
            padded_num_reqs=2,
            total_num_scheduled_tokens=2,
            max_query_len=1,
            max_num_draft_tokens=0,
            max_decode_ctx_len=max([8000, 100]),
        )
        # max_decode_ctx_len=8000 → needed=8001 → no bucket fits → fallback=16384 → 512 blocks
        assert meta["layer.0"]["block_table_tensor"].shape == (2, 512)

    def test_swa_kv_pos_offset_zero_for_non_swa_trim(self):
        """Head-trim emits zeros offset, matching the existing 'no-trim' branch."""
        runner = self._make_runner_with_input_batch(
            max_model_len=16384,
            block_size=32,
            decode_context_length_buckets=[2048],
            ctx_per_req=[100, 100],
            padded_num_reqs=2,
        )
        meta = runner._build_attention_metadata(
            padded_num_reqs=2,
            total_num_scheduled_tokens=2,
            max_query_len=1,
            max_num_draft_tokens=0,
            max_decode_ctx_len=max([100, 100]),
        )
        # Non-SWA + bucket trim path emits a zeros tensor for swa_kv_pos_offset
        # so the FX graph stays consistent with warmup (avoids torch._dynamo
        # recompilation).
        offset = meta["layer.0"]["swa_kv_pos_offset"]
        assert torch.all(offset == 0)
        assert offset.shape == (2,)


class TestWarmupRuntimeBlockTableAgreement:
    """Warmup and runtime must produce the same block_table width.

    A mismatch causes torch.compile recompile errors at runtime:
        RuntimeError: Detected recompile ... block_table_tensor size mismatch

    The block table allocation uses the REAL upstream MultiGroupBlockTable
    so that changes to its sizing logic will cause this test to fail if
    warmup doesn't keep up.
    """

    @staticmethod
    def _make_real_block_table(max_model_len, block_size, dcp_size, num_tokens):
        """Instantiate a real MultiGroupBlockTable with mocked DCP size.

        Returns the BlockTable object whose .get_device_tensor() width
        is the true production allocation.
        """
        from unittest.mock import patch

        with (
            # vLLM 0.27 removed block_table.get_total_cp_world_size; the
            # BlockTable now reads dcp/pcp world sizes from the groups below.
            patch("vllm.v1.worker.block_table.get_dcp_group") as mock_dcp,
            patch("vllm.v1.worker.block_table.get_pcp_group") as mock_pcp,
        ):
            mock_dcp.return_value.world_size = dcp_size
            mock_dcp.return_value.rank_in_group = 0
            mock_pcp.return_value.world_size = 1
            mock_pcp.return_value.rank_in_group = 0
            from vllm.v1.worker.block_table import MultiGroupBlockTable

            # vLLM 0.27 replaced max_model_len with per-group max_num_blocks;
            # upstream derives it via AttentionSpec.max_num_blocks_per_req =
            # cdiv(max_len, block_size * decode_context_parallel_size), i.e.
            # the DCP division moved out of BlockTable into this derivation.
            mbt = MultiGroupBlockTable(
                max_num_reqs=1,
                max_num_batched_tokens=num_tokens,
                pin_memory=False,
                device=torch.device("cpu"),
                block_sizes=[block_size],
                max_num_blocks=[-(-max_model_len // (block_size * dcp_size))],
            )
        return mbt.block_tables[0]

    def _make_runner_with_input_batch(
        self,
        max_model_len: int,
        block_size: int,
        dcp_size: int,
        decode_context_length_buckets: list[int],
        padded_num_reqs: int,
        num_tokens: int,
        ctx_per_req: list[int],
    ):
        runner = _make_minimal_runner(
            max_model_len=max_model_len,
            block_size=block_size,
            decode_context_length_buckets=decode_context_length_buckets,
        )
        runner._dcp_size = dcp_size
        runner.cp_world_size = dcp_size
        runner._cp_rank = 0

        # Use the REAL upstream block table allocation
        real_block_table = self._make_real_block_table(
            max_model_len, block_size, dcp_size, num_tokens
        )

        input_batch = MagicMock()
        input_batch.block_table = [real_block_table]
        ctx_padded = list(ctx_per_req) + [0] * (padded_num_reqs - len(ctx_per_req))
        input_batch.num_computed_tokens_cpu = np.array(ctx_padded, dtype=np.int32)
        runner.input_batch = input_batch
        runner._is_synthetic_model = False
        return runner

    @pytest.mark.parametrize("max_model_len", [128, 256, 512, 2048, 16384])
    @pytest.mark.parametrize(
        "block_size,dcp_size,ctx_bucket",
        [
            # alignment=8, trim fires when ctx_bucket produces unaligned blocks
            (16, 1, 48),
            (16, 2, 80),
            # alignment=8, no trim (already aligned)
            (16, 1, 128),
            # alignment=4, no trim
            (32, 1, 2048),
        ],
    )
    def test_decode_warmup_matches_runtime(
        self, block_size, dcp_size, ctx_bucket, max_model_len
    ):
        """Warmup block_table width == runtime block_table width for decode."""
        if ctx_bucket > max_model_len:
            pytest.skip("ctx_bucket exceeds max_model_len")

        runner = self._make_runner_with_input_batch(
            max_model_len=max_model_len,
            block_size=block_size,
            dcp_size=dcp_size,
            decode_context_length_buckets=[ctx_bucket, max_model_len],
            padded_num_reqs=1,
            num_tokens=1,
            ctx_per_req=[ctx_bucket - 1],
        )

        # Warmup: decode path (num_tokens == num_reqs)
        warmup_meta = runner._build_warmup_attention_metadata(
            num_tokens=1, num_reqs=1, ctx_bucket=ctx_bucket
        )
        warmup_width = warmup_meta["layer.0"]["block_table_tensor"].shape[1]

        # Runtime: decode path (max_query_len=1)
        runtime_meta = runner._build_attention_metadata(
            padded_num_reqs=1,
            total_num_scheduled_tokens=1,
            max_query_len=1,
            max_num_draft_tokens=0,
            max_decode_ctx_len=ctx_bucket - 1,
        )
        runtime_width = runtime_meta["layer.0"]["block_table_tensor"].shape[1]

        assert warmup_width == runtime_width, (
            f"max_model_len={max_model_len} block_size={block_size} "
            f"dcp={dcp_size} ctx_bucket={ctx_bucket}: "
            f"warmup={warmup_width} != runtime={runtime_width}"
        )

    @pytest.mark.parametrize("max_model_len", [128, 256, 512, 2048, 16384])
    @pytest.mark.parametrize(
        "block_size,dcp_size",
        [
            (16, 1),
            (16, 2),
        ],
    )
    def test_prefill_warmup_matches_runtime(self, block_size, dcp_size, max_model_len):
        """Prefill warmup width == runtime width (no trim on either side).

        Production prefill warmup uses ctx_bucket=None (sized at
        max_model_len), matching the InputBatch allocation width.
        """
        num_tokens = min(128, max_model_len)
        runner = self._make_runner_with_input_batch(
            max_model_len=max_model_len,
            block_size=block_size,
            dcp_size=dcp_size,
            decode_context_length_buckets=[48, max_model_len],
            padded_num_reqs=1,
            num_tokens=num_tokens,
            ctx_per_req=[0],
        )

        # Warmup: prefill path (num_tokens > num_reqs, ctx_bucket=None)
        warmup_meta = runner._build_warmup_attention_metadata(
            num_tokens=num_tokens,
            num_reqs=1,
        )
        warmup_width = warmup_meta["layer.0"]["block_table_tensor"].shape[1]

        # Runtime: prefill path (max_query_len > decode_token_threshold)
        runtime_meta = runner._build_attention_metadata(
            padded_num_reqs=1,
            total_num_scheduled_tokens=num_tokens,
            max_query_len=num_tokens,
            max_num_draft_tokens=0,
            max_decode_ctx_len=0,
        )
        runtime_width = runtime_meta["layer.0"]["block_table_tensor"].shape[1]

        assert warmup_width == runtime_width, (
            f"max_model_len={max_model_len} block_size={block_size} "
            f"dcp={dcp_size}: warmup={warmup_width} != runtime={runtime_width}"
        )


class TestWarmupDecodePlumbing:
    """Verify ctx_bucket plumbs through to warmup attention metadata."""

    def test_build_decode_synthetic_inputs_passes_seq_bucket(self):
        runner = _make_minimal_runner(max_model_len=16384, block_size=32)
        # _build_decode_synthetic_inputs needs vocab_size, rank_tensor, etc.
        runner.vocab_size = 32000
        runner.rank_tensor = torch.tensor(0)
        runner.enable_prompt_embeds = False
        runner.speculative_config = None
        runner._tensor_replacer = None
        runner._is_synthetic_model = False

        kwargs = runner._build_decode_synthetic_inputs(
            batch_size=2,
            ctx_bucket=2048,
            spec_decode_enabled=False,
        )
        attn_meta = kwargs["attn_metadata"]
        block_tensor = attn_meta["layer.0"]["block_table_tensor"]
        # ctx_bucket=2048, block_size=32 → 64 blocks per req
        assert block_tensor.shape == (2, 64)

    @pytest.mark.parametrize("null_kv", [False, True])
    def test_build_decode_synthetic_inputs_null_kv_keeps_writes_in_the_null_block(
        self, null_kv
    ):
        runner = _make_minimal_runner(max_model_len=16384, block_size=32)
        runner.vocab_size = 32000
        runner.rank_tensor = torch.tensor(0)
        runner.enable_prompt_embeds = False
        runner.speculative_config = None
        runner._tensor_replacer = None
        runner._is_synthetic_model = False

        kwargs = runner._build_decode_synthetic_inputs(
            batch_size=64, ctx_bucket=2048, null_kv=null_kv
        )
        meta = kwargs["attn_metadata"]["layer.0"]
        # 64 decode tokens reach block 1 unless they all write the null block 0.
        assert bool(torch.all(meta["slot_mapping"] < 32)) is null_kv
        assert bool(torch.all(meta["block_table_tensor"] == 0)) is null_kv
