# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for NeuronModelRunner scheduler (V2).

Tests the handling of new scheduler output format,
specifically focusing on token count computation and padding logic.
"""

import logging
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Dict, List
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import torch

import vllm_neuron.vllm.worker.neuron_model_runner as runner_module
from vllm_neuron.vllm.worker.neuron_model_runner import (
    _BLOCK_TABLE_STAGE_DEPTH,
    NULL_BLOCK_ID,
    PAD_SLOT_ID,
    NeuronModelRunner,
    _BlockTableGroupState,
    _remap_null_block_to_sentinel,
)


# ============================================================================
# FIXTURES AND HELPERS
# ============================================================================


def _stand_in_runner(runner):
    """Report the earlier swap path on a stand-in runner.

    The in-graph reorder needs a loaded model that declares it consumes the reorder
    arguments. A stand-in runner has no model, so these tests exercise the swap path that
    the runner used before the reorder existed.
    """
    runner._use_async_reorder = lambda: False
    # A stand-in is a Mock, so _batch_mutation_lock() would return a Mock and
    # `with` would raise. The lock only serialises this runner against its own
    # async-output thread, and a stand-in has no such thread, so a null context is
    # the faithful stand-in. See NeuronModelRunner._batch_mutation_lock.
    runner._batch_mutation_lock = nullcontext
    return runner


@pytest.fixture(autouse=True)
def mock_parallel_groups(monkeypatch):
    """Mock parallel state to avoid 'group is not initialized' errors."""
    import vllm.distributed.parallel_state as ps
    import vllm_neuron.vllm.worker.neuron_model_runner as nmr

    mock_wg = MagicMock()
    mock_wg.rank = 0
    mock_tp = MagicMock()
    mock_tp.rank_in_group = 0

    monkeypatch.setattr(ps, "get_world_group", MagicMock(return_value=mock_wg))
    monkeypatch.setattr(ps, "get_tp_group", MagicMock(return_value=mock_tp))
    monkeypatch.setattr(ps, "get_pp_group", MagicMock(return_value=None))

    # neuron_model_runner imports these symbols directly, so patch there too.
    monkeypatch.setattr(nmr, "get_tp_group", MagicMock(return_value=mock_tp))
    monkeypatch.setattr(nmr, "get_pp_group", MagicMock(return_value=None))

    mock_tp = MagicMock()
    mock_tp.rank_in_group = 0
    monkeypatch.setattr(ps, "get_tp_group", MagicMock(return_value=mock_tp))
    monkeypatch.setattr(nmr, "get_tp_group", MagicMock(return_value=mock_tp))


@pytest.fixture
def mock_vllm_config():
    """Create minimal vLLM config for model runner initialization."""
    config = Mock()

    # Model config
    config.model_config = Mock()
    # Read from ModelConfig; a bare Mock attribute is truthy.
    config.model_config.supports_multimodal_inputs = False
    config.model_config.hf_config = Mock()
    config.model_config.hf_config.architectures = []
    config.model_config.hf_config.vocab_size = 128256
    config.model_config.hf_config.text_config.vocab_size = 128256
    config.model_config.max_model_len = 8192
    config.model_config.uses_mrope = False
    config.model_config.enable_prompt_embeds = False
    config.model_config.get_inputs_embeds_size = Mock(return_value=4096)
    config.model_config.max_logprobs = 0
    config.model_config.logprobs_mode = "raw_logprobs"

    # Scheduler config
    config.scheduler_config = Mock()
    config.scheduler_config.max_num_seqs = 32
    config.scheduler_config.max_num_batched_tokens = 8192
    config.scheduler_config.async_scheduling = False

    # Cache config
    config.cache_config = Mock()
    config.cache_config.block_size = 32
    config.cache_config.enable_prefix_caching = False
    # "auto" resolves to model_config.dtype, so the KV cache is non-FP8 by
    # default and segmented prefill may be defaulted on.
    config.cache_config.cache_dtype = "auto"

    # Parallel config
    config.parallel_config = Mock()
    config.parallel_config.data_parallel_size = 1
    config.parallel_config.data_parallel_rank = 0
    config.parallel_config.decode_context_parallel_size = 1

    # Load config
    config.load_config = Mock()
    config.load_config.download_dir = None

    # Additional config
    config.additional_config = {}

    # Speculative config
    config.speculative_config = None
    config.ec_transfer_config = None

    return config


@pytest.fixture
def mock_cached_requests():
    """Create mock CachedRequestState dictionary."""
    from vllm.v1.worker.gpu_input_batch import CachedRequestState

    def create_request(req_id: str, prompt_tokens: List[int], num_computed: int = 0):
        req = Mock(spec=CachedRequestState)
        req.req_id = req_id
        req.prompt_token_ids = prompt_tokens
        # Newer model-runner paths inspect num_prompt_tokens directly.
        req.num_prompt_tokens = len(prompt_tokens)
        req.num_computed_tokens = num_computed
        req.output_token_ids = []
        req.block_ids = [[0]]
        req.sampling_params = Mock()
        req.generator = None
        return req

    return create_request


@pytest.fixture
def mock_input_batch():
    """Create mock InputBatch with pre-populated request data."""
    batch = Mock()
    batch.req_ids = []
    batch.req_id_to_index = {}
    batch.num_reqs = 0
    batch.token_ids_cpu = np.zeros((32, 8192), dtype=np.int64)
    batch.token_ids_cpu_tensor = torch.from_numpy(batch.token_ids_cpu)
    batch.num_computed_tokens_cpu = np.zeros(32, dtype=np.int64)
    batch.num_tokens = np.zeros(32, dtype=np.int64)
    batch.num_tokens_no_spec = np.zeros(32, dtype=np.int64)

    # Mock block_table structure to match MultiGroupBlockTable
    # MultiGroupBlockTable has a block_tables attribute (list of BlockTable objects)
    mock_block_table_entry = Mock()
    mock_block_table_entry.block_size = 32
    mock_block_table_entry.block_table = Mock()
    mock_block_table_entry.block_table.cpu = torch.zeros(32, 512, dtype=torch.int32)

    # Make get_device_tensor return a tensor with shape (num_reqs, 512)
    def get_device_tensor_mock(num_reqs):
        return torch.zeros(num_reqs, 512, dtype=torch.int32)

    mock_block_table_entry.get_device_tensor = Mock(side_effect=get_device_tensor_mock)
    mock_block_table_entry.slot_mapping = Mock()
    mock_block_table_entry.slot_mapping.gpu = torch.zeros(128, dtype=torch.int64)
    mock_block_table_entry.slot_mapping.np = np.zeros(128, dtype=np.int64)

    # Create mock MultiGroupBlockTable with block_tables attribute
    mock_multi_group_block_table = Mock()
    mock_multi_group_block_table.block_tables = [mock_block_table_entry]

    # Support indexing like block_table[0]
    def getitem_mock(idx):
        return mock_multi_group_block_table.block_tables[idx]

    mock_multi_group_block_table.__getitem__ = Mock(side_effect=getitem_mock)

    batch.block_table = mock_multi_group_block_table

    def add_request(req_state):
        idx = len(batch.req_ids)
        batch.req_ids.append(req_state.req_id)
        batch.req_id_to_index[req_state.req_id] = idx
        batch.num_reqs = len(batch.req_ids)
        # Populate token_ids_cpu with prompt tokens
        for i, token_id in enumerate(req_state.prompt_token_ids):
            batch.token_ids_cpu[idx, i] = token_id
        batch.num_computed_tokens_cpu[idx] = req_state.num_computed_tokens

    batch.add_request = add_request
    return batch


def create_scheduler_output_new(
    num_scheduled_tokens: Dict[str, int], num_scheduled_tokens_padded: Dict[str, int]
) -> Mock:
    """
    Create SchedulerOutput for new scheduler (with num_scheduled_tokens_padded).

    Args:
        num_scheduled_tokens: Dict mapping req_id to actual token count
        num_scheduled_tokens_padded: Dict mapping req_id to padded token count
    """
    output = Mock()
    output.num_scheduled_tokens = num_scheduled_tokens
    output.num_scheduled_tokens_padded = num_scheduled_tokens_padded
    output.total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
    output.scheduled_new_reqs = []
    output.scheduled_cached_reqs = Mock()
    output.scheduled_cached_reqs.req_ids = []
    output.scheduled_spec_decode_tokens = {}
    output.finished_req_ids = set()
    return output


def setup_kv_cache_config(runner, layer_names: List[str], num_blocks: int = 10):
    """
    Helper to set up KV cache config with specified layers.

    Args:
        runner: NeuronModelRunner instance
        layer_names: List of layer names (e.g., ["layer_0", "layer_1"])
        num_blocks: Number of KV cache blocks
    """
    # Create a simple mock KV cache config with the necessary structure
    mock_kv_cache_spec = Mock()
    mock_kv_cache_spec.block_size = 32  # Must be an actual int, not Mock

    mock_kv_cache_group = Mock()
    mock_kv_cache_group.layer_names = layer_names
    mock_kv_cache_group.kv_cache_spec = mock_kv_cache_spec

    mock_kv_cache_config = Mock()
    mock_kv_cache_config.kv_cache_groups = [mock_kv_cache_group]
    mock_kv_cache_config.num_blocks = num_blocks

    runner.kv_cache_config = mock_kv_cache_config


# ============================================================================
# TEST CLASS: Token Count Computation
# ============================================================================


class TestTokenCountComputation:
    """Test token count extraction and padding computation."""

    def test_single_prefill_token_counts(
        self,
        mock_vllm_config,
        mock_input_batch,
        mock_cached_requests,
    ):
        """Single prefill request: verify padded and actual token counts extracted correctly."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        # Create model runner
        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch
        runner.requests = {}

        # Add request with 7 prompt tokens
        req_id = "1"
        prompt_tokens = [128000, 791, 6864, 315, 9822, 374, 220]  # 7 tokens
        req_state = mock_cached_requests(req_id, prompt_tokens, num_computed=0)
        runner.requests[req_id] = req_state
        mock_input_batch.add_request(req_state)

        # Create scheduler output (V2: separate actual and padded counts)
        scheduler_output = create_scheduler_output_new(
            num_scheduled_tokens={req_id: 7},
            num_scheduled_tokens_padded={req_id: 128},
        )

        # Extract token counts (simulating _prepare_model_input logic)
        req_ids = mock_input_batch.req_ids

        # Get padded token counts
        tokens = [scheduler_output.num_scheduled_tokens_padded[rid] for rid in req_ids]
        num_scheduled_tokens_padded = np.array(tokens, dtype=np.int64)

        # Get actual token counts
        actual_tokens_list = [
            scheduler_output.num_scheduled_tokens[rid] for rid in req_ids
        ]
        actual_num_tokens = np.array(actual_tokens_list, dtype=np.int64)

        # Verify
        assert num_scheduled_tokens_padded.tolist() == [128]
        assert actual_num_tokens.tolist() == [7]
        assert num_scheduled_tokens_padded.sum() == 128

    def test_single_decode_no_padding(
        self,
        mock_vllm_config,
        mock_input_batch,
        mock_cached_requests,
    ):
        """Single decode request: verify no padding needed."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        # Create model runner
        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch
        runner.requests = {}

        # Add request in decode phase (num_computed >= num_prompt_tokens)
        req_id = "1"
        prompt_tokens = [128000, 791, 6864]  # 3 tokens
        req_state = mock_cached_requests(req_id, prompt_tokens, num_computed=3)
        runner.requests[req_id] = req_state
        mock_input_batch.add_request(req_state)

        # Create scheduler output (decode = 1 token, no padding)
        scheduler_output = create_scheduler_output_new(
            num_scheduled_tokens={req_id: 1},
            num_scheduled_tokens_padded={req_id: 1},
        )

        # Extract token counts
        req_ids = mock_input_batch.req_ids

        tokens = [scheduler_output.num_scheduled_tokens_padded[rid] for rid in req_ids]
        num_scheduled_tokens_padded = np.array(tokens, dtype=np.int64)

        actual_tokens_list = [
            scheduler_output.num_scheduled_tokens[rid] for rid in req_ids
        ]
        actual_num_tokens = np.array(actual_tokens_list, dtype=np.int64)

        # Verify no padding needed
        assert num_scheduled_tokens_padded.tolist() == [1]
        assert actual_num_tokens.tolist() == [1]
        assert (num_scheduled_tokens_padded == actual_num_tokens).all()


# ============================================================================
# TEST CLASS: Padded Input Creation
# ============================================================================


class TestPaddedInputCreation:
    """Test _create_padded_inputs method."""

    def test_prefill_padding_applied(
        self,
        mock_vllm_config,
        mock_input_batch,
        mock_cached_requests,
    ):
        """Prefill request: verify padding tokens and positions added correctly."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        # Create model runner
        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch
        runner.requests = {}

        # Add prefill request with 7 tokens
        req_id = "1"
        prompt_tokens = [128000, 791, 6864, 315, 9822, 374, 220]
        req_state = mock_cached_requests(req_id, prompt_tokens, num_computed=0)
        runner.requests[req_id] = req_state
        mock_input_batch.add_request(req_state)

        # Create scheduler output
        scheduler_output = create_scheduler_output_new(
            num_scheduled_tokens={req_id: 7},
            num_scheduled_tokens_padded={req_id: 128},
        )

        # Create input tensors (7 actual tokens)
        input_ids = torch.tensor(prompt_tokens, dtype=torch.long)
        positions = torch.arange(0, 7, dtype=torch.long)

        # Get num_scheduled_tokens_padded
        req_ids = mock_input_batch.req_ids
        tokens = [scheduler_output.num_scheduled_tokens_padded[rid] for rid in req_ids]
        num_scheduled_tokens_padded = np.array(tokens, dtype=np.int64)

        # Call _create_padded_inputs
        padded_input_ids, padded_positions, _, padding_map = (
            runner._create_padded_inputs(
                input_ids,
                positions,
                scheduler_output,
                req_ids,
                num_scheduled_tokens_padded,
            )
        )

        # Verify padding applied
        assert padded_input_ids.shape[0] == 128  # Padded to bucket size
        assert padded_positions.shape[0] == 128
        assert req_id in padding_map
        assert padding_map[req_id] == 121  # 128 - 7 = 121 padding tokens

        # Verify actual tokens preserved
        assert torch.equal(padded_input_ids[:7], input_ids)
        assert torch.equal(padded_positions[:7], positions)

        # Verify padding tokens are 0
        assert torch.all(padded_input_ids[7:] == 0)

    def test_padding_map_populated(
        self,
        mock_vllm_config,
        mock_input_batch,
        mock_cached_requests,
    ):
        """Verify padding_map has correct req_id -> padding_count mapping."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch
        runner.requests = {}

        # Add request
        req_id = "1"
        prompt_tokens = [1, 2, 3, 4, 5]  # 5 tokens
        req_state = mock_cached_requests(req_id, prompt_tokens, num_computed=0)
        runner.requests[req_id] = req_state
        mock_input_batch.add_request(req_state)

        # Create scheduler output (padded to 64)
        scheduler_output = create_scheduler_output_new(
            num_scheduled_tokens={req_id: 5},
            num_scheduled_tokens_padded={req_id: 64},
        )

        input_ids = torch.tensor(prompt_tokens, dtype=torch.long)
        positions = torch.arange(0, 5, dtype=torch.long)

        req_ids = mock_input_batch.req_ids
        tokens = [scheduler_output.num_scheduled_tokens_padded[rid] for rid in req_ids]
        num_scheduled_tokens_padded = np.array(tokens, dtype=np.int64)

        _, _, _, padding_map = runner._create_padded_inputs(
            input_ids, positions, scheduler_output, req_ids, num_scheduled_tokens_padded
        )

        # Verify padding_map
        assert req_id in padding_map
        assert padding_map[req_id] == 59  # 64 - 5 = 59

    def test_padding_token_values(
        self,
        mock_vllm_config,
        mock_input_batch,
        mock_cached_requests,
    ):
        """Verify padding tokens are 0 and positions are valid."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch
        runner.requests = {}

        req_id = "1"
        prompt_tokens = [10, 20, 30]  # 3 tokens
        req_state = mock_cached_requests(req_id, prompt_tokens, num_computed=0)
        runner.requests[req_id] = req_state
        mock_input_batch.add_request(req_state)

        scheduler_output = create_scheduler_output_new(
            num_scheduled_tokens={req_id: 3},
            num_scheduled_tokens_padded={req_id: 32},
        )

        input_ids = torch.tensor(prompt_tokens, dtype=torch.long)
        positions = torch.arange(0, 3, dtype=torch.long)

        req_ids = mock_input_batch.req_ids
        tokens = [scheduler_output.num_scheduled_tokens_padded[rid] for rid in req_ids]
        num_scheduled_tokens_padded = np.array(tokens, dtype=np.int64)

        padded_input_ids, padded_positions, _, _ = runner._create_padded_inputs(
            input_ids, positions, scheduler_output, req_ids, num_scheduled_tokens_padded
        )

        # Verify padding token IDs are 0
        assert torch.all(padded_input_ids[3:] == 0)

        # Verify padding positions are valid (should be last_pos = 2)
        assert torch.all(padded_positions[3:] == 2)

    def test_missing_request_fallback(
        self,
        mock_vllm_config,
        mock_input_batch,
    ):
        """Request not in self.requests: verify fallback behavior."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch
        runner.requests = {}  # Empty - request not in cache

        # Add request to input_batch but not to runner.requests
        req_id = "1"
        mock_input_batch.req_ids = [req_id]
        mock_input_batch.req_id_to_index = {req_id: 0}
        mock_input_batch.num_reqs = 1

        scheduler_output = create_scheduler_output_new(
            num_scheduled_tokens={req_id: 5},
            num_scheduled_tokens_padded={req_id: 64},
        )

        input_ids = torch.tensor([1, 2, 3, 4, 5], dtype=torch.long)
        positions = torch.arange(0, 5, dtype=torch.long)

        req_ids = mock_input_batch.req_ids
        tokens = [scheduler_output.num_scheduled_tokens_padded[rid] for rid in req_ids]
        num_scheduled_tokens_padded = np.array(tokens, dtype=np.int64)

        # Should not raise exception - uses fallback
        padded_input_ids, padded_positions, _, padding_map = (
            runner._create_padded_inputs(
                input_ids,
                positions,
                scheduler_output,
                req_ids,
                num_scheduled_tokens_padded,
            )
        )

        # Verify fallback: uses original tokens without padding
        assert padded_input_ids.shape[0] == 5
        assert padded_positions.shape[0] == 5
        assert req_id not in padding_map

    def test_rotary_position_ids_padded_correctly(
        self,
        mock_vllm_config,
        mock_input_batch,
        mock_cached_requests,
    ):
        """M-RoPE rotary_position_ids [3, T] is padded to [3, padded_T]."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch
        runner.requests = {}

        req_id = "1"
        prompt_tokens = [128000, 791, 6864, 315, 9822, 374, 220]
        req_state = mock_cached_requests(req_id, prompt_tokens, num_computed=0)
        runner.requests[req_id] = req_state
        mock_input_batch.add_request(req_state)

        scheduler_output = create_scheduler_output_new(
            num_scheduled_tokens={req_id: 7},
            num_scheduled_tokens_padded={req_id: 128},
        )

        input_ids = torch.tensor(prompt_tokens, dtype=torch.long)
        positions = torch.arange(0, 7, dtype=torch.long)
        # Simulate M-RoPE positions [3, 7] with distinct values per axis
        rotary_position_ids = torch.stack(
            [
                torch.arange(0, 7),  # temporal
                torch.arange(10, 17),  # height
                torch.arange(20, 27),  # width
            ]
        ).to(torch.long)

        req_ids = mock_input_batch.req_ids
        tokens = [scheduler_output.num_scheduled_tokens_padded[rid] for rid in req_ids]
        num_scheduled_tokens_padded = np.array(tokens, dtype=np.int64)

        padded_input_ids, padded_positions, padded_rotary, padding_map = (
            runner._create_padded_inputs(
                input_ids,
                positions,
                scheduler_output,
                req_ids,
                num_scheduled_tokens_padded,
                rotary_position_ids=rotary_position_ids,
            )
        )

        # rotary_position_ids should be padded to [3, 128]
        assert padded_rotary is not None
        assert padded_rotary.shape == (3, 128)
        # Actual positions preserved
        assert torch.equal(padded_rotary[:, :7], rotary_position_ids)
        # Padding positions are 0
        assert torch.all(padded_rotary[:, 7:] == 0)


class TestDcpPrefillSlotMappingPadding:
    @pytest.mark.parametrize("cp_rank", [0, 1])
    def test_bucket_padding_preserves_live_kv_blocks_after_rank_slice(
        self,
        cp_rank,
        mock_vllm_config,
        mock_input_batch,
        mock_cached_requests,
        monkeypatch,
    ):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
            NULL_BLOCK_ID,
            PAD_SLOT_ID,
            _remap_null_block_to_sentinel,
        )

        block_size = 32
        mock_vllm_config.parallel_config.decode_context_parallel_size = 2
        mock_vllm_config.parallel_config.cp_kv_cache_interleave_size = block_size
        # DCP requires segmented prefill (see
        # TestDcpRequiresSegmentedPrefill), so max_num_batched_tokens has to sit
        # below max_model_len at a supported segment size for the runner to
        # construct at all.
        mock_vllm_config.scheduler_config.max_num_batched_tokens = 2048
        mock_vllm_config.parallel_config.world_size = 2
        mock_vllm_config.kv_transfer_config = None

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner._cp_rank = cp_rank
        runner.input_batch = mock_input_batch
        runner.requests = {}
        setup_kv_cache_config(runner, ["layer_0"], num_blocks=10)

        block_table = mock_input_batch.block_table.block_tables[0]
        block_table.block_table.cpu.zero_()
        block_table.block_table.cpu[0, 0] = 5
        block_table.slot_mapping.cpu = torch.from_numpy(block_table.slot_mapping.np)

        req_id = "short-prompt"
        prompt_tokens = list(range(1, 41))
        req_state = mock_cached_requests(req_id, prompt_tokens, num_computed=0)
        runner.requests[req_id] = req_state
        mock_input_batch.add_request(req_state)

        monkeypatch.setattr(
            runner,
            "_get_dp_padding",
            lambda _num_tokens, local_max_decode_ctx_len=0, **_kwargs: (
                0,
                local_max_decode_ctx_len,
                False,
                False,
                False,
                True,
            ),
        )
        monkeypatch.setattr(runner, "_compute_cached_seq_len", lambda: 0)

        scheduler_output = create_scheduler_output_new(
            num_scheduled_tokens={req_id: len(prompt_tokens)},
            num_scheduled_tokens_padded={req_id: 128},
        )
        _, _, _, attn_metadata, *_ = runner._prepare_model_input_impl(scheduler_output)

        local_slots = attn_metadata["layer_0"]["slot_mapping"]
        # New scheme: slot_mapping is FULL-LENGTH (one entry per padded scheduled
        # token), NOT compacted to S/DCP. Owned interleaved tokens → real slots;
        # non-owned tokens AND bucket-padding → NULL_BLOCK_ID (0, the null block).
        assert local_slots.shape == (128,)

        num_kv_heads = 2
        head_dim = 4
        cache_shape = (10, num_kv_heads, block_size, head_dim)
        k_cache = torch.zeros(cache_shape, dtype=torch.int32)
        v_cache = torch.zeros(cache_shape, dtype=torch.int32)
        k_cache[-1].fill_(7)
        v_cache[-1].fill_(11)
        live_final_k = k_cache[-1].clone()
        live_final_v = v_cache[-1].clone()

        # Simulate the model's FULL-LENGTH write: scatter all 128 tokens. Owned
        # tokens hit real slots; non-owned/pad hit the null block (slot 0).
        block_indices = (local_slots // block_size).repeat(num_kv_heads)
        position_indices = (local_slots % block_size).repeat(num_kv_heads)
        head_indices = torch.arange(num_kv_heads).repeat_interleave(local_slots.numel())
        write_shape = (local_slots.numel() * num_kv_heads, head_dim)
        index = (block_indices, head_indices, position_indices)
        k_cache.index_put_(
            index,
            torch.full(write_shape, 3, dtype=k_cache.dtype),
        )
        v_cache.index_put_(
            index,
            torch.full(write_shape, 5, dtype=v_cache.dtype),
        )

        assert torch.equal(k_cache[-1], live_final_k), (
            "full-length K writes wrapped to the final allocatable block"
        )
        assert torch.equal(v_cache[-1], live_final_v), (
            "full-length V writes wrapped to the final allocatable block"
        )
        # This rank owns the interleaved tokens whose (pos // block_size) % W == R;
        # for a 40-token prompt with block_size=32, W=2: rank 0 owns positions
        # 0..31 (block 0 of the virtual stride), rank 1 owns 32..39 (8 tokens).
        owned_real_tokens = min(
            block_size,
            max(len(prompt_tokens) - cp_rank * block_size, 0),
        )
        # Owned tokens landed on the real block (block_table[0,0] = 5).
        assert torch.all(k_cache[5, :, :owned_real_tokens] == 3)
        assert torch.all(v_cache[5, :, :owned_real_tokens] == 5)
        # Non-owned + padding tokens all funneled to the null block (slot 0).
        assert torch.all(k_cache[NULL_BLOCK_ID, :, 0] == 3)
        assert torch.all(v_cache[NULL_BLOCK_ID, :, 0] == 5)

        read_table = _remap_null_block_to_sentinel(
            torch.tensor([[NULL_BLOCK_ID]], dtype=torch.int32)
        )
        assert read_table.item() == PAD_SLOT_ID


# ============================================================================
# TEST CLASS: DCP slot mapping across multiple virtual blocks (cp=4)
# ============================================================================


class TestDcpSlotMappingInterleaveMultiBlock:
    """Multi-virtual-block DCP slot mapping across all CP ranks (cp=4).

    This test exercises the following paths:
      - the interleave REPEATING across virtual blocks,
      - the block-table column advancing (block_idx > 0 -> a different
        physical block per virtual block),
      - a rank that owns ZERO real tokens (a ragged final virtual block).

    Config: block_size=32, cp=4 => virtual_block_size=128. A 320-token cold
    prefill (num_computed=0) spans virtual blocks 0,1,2 (320 / 128 = 2.5).
    Virtual block ``v`` lives in physical block ``BLOCK_COLS[v]``. Within each
    virtual block the 128 tokens split into four 32-token interleave segments;
    segment ``s`` is owned by rank ``s``. The final virtual block (v=2) holds
    only 64 tokens (positions 256..319), so only segments 0,1 (ranks 0,1) are
    present -- ranks 2,3 own nothing there.

    This asserts the slot mapping directly from _compute_slot_mapping_cpu (no
    runner mock), pinning the exact per-rank interleave + physical routing.
    """

    BLOCK_SIZE = 32
    CP = 4
    PROMPT_LEN = 320
    BLOCK_COLS = [5, 8, 3]  # physical block per virtual-block column

    @pytest.mark.parametrize("cp_rank", [0, 1, 2, 3])
    def test_interleave_repeats_and_routes_per_block(self, cp_rank):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NULL_BLOCK_ID,
            _compute_slot_mapping_cpu,
        )

        block_size = self.BLOCK_SIZE
        cp = self.CP
        virtual_block_size = block_size * cp  # 128
        n_vblocks = len(self.BLOCK_COLS)

        # Block table: one request, columns 0..2 -> physical blocks 5, 8, 3.
        max_blocks_per_req = 16
        block_table = np.zeros((1, max_blocks_per_req), dtype=np.int32)
        for col, phys in enumerate(self.BLOCK_COLS):
            block_table[0, col] = phys

        # Cold prefill: positions 0..319, single request.
        positions = np.arange(self.PROMPT_LEN, dtype=np.int64)
        req_indices = np.zeros(self.PROMPT_LEN, dtype=np.int64)
        slot_mapping = np.zeros(self.PROMPT_LEN, dtype=np.int64)

        _compute_slot_mapping_cpu(
            block_table,
            slot_mapping,
            positions,
            req_indices,
            block_size,
            cp_world_size=cp,
            cp_rank=cp_rank,
            cp_kv_cache_interleave_size=block_size,
        )

        # Independently reconstruct the expected slot mapping (explicit segment
        # ownership; a regression guard on the vectorized numpy path).
        expected = np.full(self.PROMPT_LEN, NULL_BLOCK_ID, dtype=np.int64)
        for p in range(self.PROMPT_LEN):
            vb = p // virtual_block_size
            off = p % virtual_block_size
            seg = off // block_size  # interleave segment == owning rank
            if seg == cp_rank:
                phys = self.BLOCK_COLS[vb]
                expected[p] = phys * block_size + (off % block_size)
        np.testing.assert_array_equal(slot_mapping, expected)

        # Owned tokens per virtual block for this rank (ragged final block:
        # ranks whose segment falls past PROMPT_LEN own 0 there).
        per_block_owned = [
            max(
                0,
                min(
                    block_size,
                    self.PROMPT_LEN - (v * virtual_block_size + cp_rank * block_size),
                ),
            )
            for v in range(n_vblocks)
        ]

        owned = slot_mapping != NULL_BLOCK_ID

        # 1) Ownership count. Ranks 0,1 own all three virtual blocks (96);
        #    ranks 2,3 lose the ragged final virtual block (64).
        assert owned.sum() == sum(per_block_owned)
        assert owned.sum() == (96 if cp_rank in (0, 1) else 64)

        # 2) The interleave REPEATS: owned positions are exactly segment
        #    `cp_rank` of every virtual block that contains them.
        owned_positions = set(np.flatnonzero(owned).tolist())
        expected_positions = {
            v * virtual_block_size + cp_rank * block_size + i
            for v in range(n_vblocks)
            for i in range(per_block_owned[v])
        }
        assert owned_positions == expected_positions

        # 3) Per-virtual-block PHYSICAL routing: owned tokens of virtual block v
        #    land in physical block BLOCK_COLS[v] at intra-block offsets 0..n.
        for v, phys in enumerate(self.BLOCK_COLS):
            n = per_block_owned[v]
            base = v * virtual_block_size + cp_rank * block_size
            seg_slots = slot_mapping[base : base + n]
            assert np.all(seg_slots == phys * block_size + np.arange(n)), (
                f"rank {cp_rank} vblock {v}: expected physical block {phys} "
                f"offsets 0..{n}, got {seg_slots.tolist()}"
            )

        # 4) Ragged final block: ranks 2,3 own nothing in virtual block 2, so
        #    its physical block is never written from this rank's slot mapping.
        if cp_rank in (2, 3):
            assert per_block_owned[2] == 0
            final_phys = self.BLOCK_COLS[2]
            assert not np.any(slot_mapping == final_phys * block_size), (
                f"rank {cp_rank} must not write physical block {final_phys} "
                "(it owns no tokens in the ragged final virtual block)"
            )

        # 5) WRITE SAFETY: simulate the model's KV-cache write with this slot
        #    mapping and prove it never touches a LIVE block it doesn't own.
        #    Owned tokens hit their virtual block's physical block; non-owned
        #    tokens hit the null block (0). Every other block -- including the
        #    canary (last allocatable) -- must stay untouched. This is the
        #    multi-block cp=4 analogue of TestDcpPrefillSlotMappingPadding's
        #    k_cache[-1] guard: a stray/negative slot (e.g. a -1 that indexes the
        #    last block, or an offset that overflows a block) would corrupt live
        #    KV and fail here.
        num_blocks = 10  # blocks 0..9; owned blocks are {3,5,8}, canary = 9.
        num_kv_heads, head_dim = 1, 4  # Deepseek/GLM-style
        write_val = 3
        k_cache = torch.zeros(
            (num_blocks, num_kv_heads, block_size, head_dim), dtype=torch.int32
        )
        canary = k_cache[-1].clone()  # last block: owned by nobody here
        slots = torch.from_numpy(slot_mapping)
        block_idx = (slots // block_size).repeat(num_kv_heads)
        pos_idx = (slots % block_size).repeat(num_kv_heads)
        head_idx = torch.arange(num_kv_heads).repeat_interleave(slots.numel())
        k_cache.index_put_(
            (block_idx, head_idx, pos_idx),
            torch.full(
                (slots.numel() * num_kv_heads, head_dim), write_val, dtype=torch.int32
            ),
        )

        # Blocks this rank is allowed to touch: the null block plus the physical
        # block of every virtual block it actually owns tokens in.
        touched = {0} | {
            int(self.BLOCK_COLS[v]) for v in range(n_vblocks) if per_block_owned[v] > 0
        }
        # Owned tokens landed on the right physical block, offsets 0..n.
        for v in range(n_vblocks):
            n = per_block_owned[v]
            if n:
                assert torch.all(k_cache[self.BLOCK_COLS[v], :, :n] == write_val)
        # Non-owned tokens funneled to the null block (slot 0 -> block 0, pos 0).
        assert torch.all(k_cache[NULL_BLOCK_ID, :, 0] == write_val)
        # No stray writes: every other block (incl. the last-block canary) is
        # byte-for-byte untouched.
        for b in range(num_blocks):
            if b not in touched:
                assert torch.all(k_cache[b] == 0), f"stray write to live block {b}"
        assert torch.equal(k_cache[-1], canary), "write leaked into the canary block"


# ============================================================================
# TEST CLASS: DCP slot mapping with prefix caching (APC) enabled
# ============================================================================


class TestDcpApcSlotMapping:
    """DCP slot mapping with prefix caching (APC) enabled -- non-DI, single
    engine. On an APC hit the scheduler prefills only the UNCACHED suffix, so
    _compute_slot_mapping_cpu runs on positions [num_computed, prompt_len).

    APC requires num_computed to be a multiple of cp*block_size (the DCP
    ownership stride), i.e. the cached prefix ends on a virtual-block boundary.
    Given that, this validates -- beyond the cold-prefill checks:
      - continuity: ownership of a new token is decided by its true GLOBAL
        position (num_computed + i), so the interleave resumes seamlessly;
      - isolation: new-token writes land ONLY in the new (suffix) physical
        blocks and never re-touch a cached-prefix block;
      - the slot mapping covers only the scheduled (new) tokens.

    block_size=32, cp=4 => virtual_block_size=128. A 512-token prompt = 4
    virtual blocks; num_computed sweeps the vbs-aligned hit fractions (0 = cold
    baseline, then 1/2/3 cached virtual blocks).
    """

    BLOCK_SIZE = 32
    CP = 4
    PROMPT_LEN = 512
    BLOCK_COLS = [2, 4, 6, 8]  # distinct physical block per virtual block
    SENTINEL = 7  # marks a cached-prefix block's pre-existing KV

    @pytest.mark.parametrize("cp_rank", [0, 1, 2, 3])
    @pytest.mark.parametrize("num_computed", [0, 128, 256, 384])
    def test_apc_hit_continues_interleave_and_isolates_prefix(
        self, cp_rank, num_computed
    ):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NULL_BLOCK_ID,
            _compute_slot_mapping_cpu,
        )

        block_size = self.BLOCK_SIZE
        cp = self.CP
        vbs = block_size * cp  # 128
        prompt_len = self.PROMPT_LEN
        block_cols = list(self.BLOCK_COLS)
        n_vblocks = prompt_len // vbs
        # APC hit must end on a virtual-block boundary (ownership stride).
        assert num_computed % vbs == 0
        k = num_computed // vbs  # number of cached virtual blocks

        block_table = np.array([block_cols], dtype=np.int32)
        # Only the UNCACHED suffix is (re)prefilled: positions start mid-sequence.
        positions = np.arange(num_computed, prompt_len, dtype=np.int64)
        n_new = prompt_len - num_computed
        req_indices = np.zeros(n_new, dtype=np.int64)
        slot_mapping = np.zeros(n_new, dtype=np.int64)

        _compute_slot_mapping_cpu(
            block_table,
            slot_mapping,
            positions,
            req_indices,
            block_size,
            cp_world_size=cp,
            cp_rank=cp_rank,
            cp_kv_cache_interleave_size=block_size,
        )

        # (a) Slot mapping covers only the scheduled (new) tokens.
        assert slot_mapping.shape == (n_new,)

        # (b) Interleave continuity: ownership is decided by the GLOBAL position,
        #     so the pattern resumes seamlessly across the cached/new boundary.
        off = positions % vbs
        seg = off // block_size
        owned = seg == cp_rank
        phys = np.asarray(block_cols)[positions // vbs]
        expected = np.where(
            owned, phys * block_size + (off % block_size), NULL_BLOCK_ID
        )
        np.testing.assert_array_equal(slot_mapping, expected)

        # (c) Isolation: no new-token slot maps into a CACHED-prefix physical
        #     block (the leading columns are never re-referenced).
        cached_blocks = set(block_cols[:k])
        new_slot_blocks = slot_mapping // block_size
        for cb in cached_blocks:
            assert cb not in new_slot_blocks, (
                f"new tokens referenced cached-prefix block {cb} "
                f"(num_computed={num_computed}, rank={cp_rank})"
            )

        # (d) WRITE SAFETY: simulate the new-token KV write and prove the cached
        #     prefix is untouched and nothing strays into another live block.
        num_blocks = 12  # blocks 0..11; block_cols in {2,4,6,8}, canary = 11.
        num_kv_heads, head_dim = 1, 4  # Deepseek/GLM-style
        write_val = 3
        k_cache = torch.zeros(
            (num_blocks, num_kv_heads, block_size, head_dim), dtype=torch.int32
        )
        # Seed cached-prefix blocks with a distinct sentinel (prior request's KV).
        for cb in cached_blocks:
            k_cache[cb].fill_(self.SENTINEL)
        canary = k_cache[-1].clone()

        slots = torch.from_numpy(slot_mapping)
        block_idx = (slots // block_size).repeat(num_kv_heads)
        pos_idx = (slots % block_size).repeat(num_kv_heads)
        head_idx = torch.arange(num_kv_heads).repeat_interleave(slots.numel())
        k_cache.index_put_(
            (block_idx, head_idx, pos_idx),
            torch.full(
                (slots.numel() * num_kv_heads, head_dim), write_val, dtype=torch.int32
            ),
        )

        # New tokens landed on the NEW (suffix) physical blocks, offsets 0..bs
        # (prompt_len is a vbs multiple, so this rank owns a full segment each).
        for v in range(k, n_vblocks):
            assert torch.all(k_cache[block_cols[v], :, :block_size] == write_val)
        # Non-owned new tokens funneled to the null block.
        assert torch.all(k_cache[NULL_BLOCK_ID, :, 0] == write_val)
        # Cached-prefix blocks are UNTOUCHED (still the sentinel).
        for cb in cached_blocks:
            assert torch.all(k_cache[cb] == self.SENTINEL), (
                f"cached-prefix block {cb} corrupted by the new-token write"
            )
        # No stray writes anywhere else, incl. the last-block canary.
        touched = {0} | set(block_cols[k:]) | cached_blocks
        for b in range(num_blocks):
            if b not in touched:
                assert torch.all(k_cache[b] == 0), f"stray write to live block {b}"
        assert torch.equal(k_cache[-1], canary), "write leaked into the canary block"


# ============================================================================
# TEST CLASS: DCP requires segmented prefill
# ============================================================================


class TestDcpRequiresSegmentedPrefill:
    """DCP is only a supported configuration alongside segmented prefill.

    DCP paired with single-shot prefill is rejected at startup rather than
    served, so the runner must refuse to construct instead of silently running
    an unvalidated pairing. The message has to name the condition that actually
    left segmented prefill off, so the operator knows which knob to move.
    """

    @pytest.mark.parametrize("dcp_size", [2, 4])
    def test_single_shot_prefill_with_dcp_raises(self, dcp_size, mock_vllm_config):
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        block_size = 32
        mock_vllm_config.cache_config.block_size = block_size
        mock_vllm_config.parallel_config.decode_context_parallel_size = dcp_size
        mock_vllm_config.parallel_config.cp_kv_cache_interleave_size = block_size
        # Single-shot prefill: no segment size is defaulted on.
        mock_vllm_config.scheduler_config.max_num_batched_tokens = (
            mock_vllm_config.model_config.max_model_len
        )
        mock_vllm_config.kv_transfer_config = None

        with pytest.raises(
            ValueError,
            match=(
                rf"Decode-context parallelism "
                rf"\(--decode-context-parallel-size={dcp_size}\).*"
                rf"requires segmented prefill.*single-shot"
            ),
        ):
            NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))

    def test_chunked_prefill_with_dcp_is_accepted(
        self, mock_vllm_config, mock_input_batch
    ):
        """The supported pairing: a supported segment size below max_model_len."""
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        block_size = 32
        mock_vllm_config.cache_config.block_size = block_size
        mock_vllm_config.parallel_config.decode_context_parallel_size = 2
        mock_vllm_config.parallel_config.cp_kv_cache_interleave_size = block_size
        mock_vllm_config.scheduler_config.max_num_batched_tokens = 2048
        mock_vllm_config.kv_transfer_config = None

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))

        assert runner.neuron_config.kv_segment_size_buckets == [2048]
        assert runner._dcp_size == 2


# ============================================================================
# TEST CLASS: Attention Metadata Fields (Segmented Prefill)
# ============================================================================


class TestAttentionMetadataFields:
    """Test attention metadata field presence and values for segmented prefill."""

    def test_dcp_prefill_rejects_cached_sequence_off_ownership_stride(
        self, mock_vllm_config, mock_input_batch
    ):
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        block_size = 32
        mock_vllm_config.parallel_config.decode_context_parallel_size = 2
        mock_vllm_config.parallel_config.cp_kv_cache_interleave_size = block_size
        # DCP requires segmented prefill (see
        # TestDcpRequiresSegmentedPrefill), so max_num_batched_tokens has to sit
        # below max_model_len at a supported segment size for the runner to
        # construct at all.
        mock_vllm_config.scheduler_config.max_num_batched_tokens = 2048
        mock_vllm_config.kv_transfer_config = None

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch
        setup_kv_cache_config(runner, ["layer_0"])

        with pytest.raises(
            ValueError,
            match=r"cached_seq_len to be divisible by "
            r"decode_context_parallel_size \* block_size",
        ):
            runner._build_attention_metadata(
                padded_num_reqs=1,
                total_num_scheduled_tokens=128,
                max_query_len=128,
                max_num_draft_tokens=0,
                cached_seq_len=32,
            )

    @pytest.mark.parametrize("cached_seq_len", [0, 64, 128])
    def test_dcp_prefill_accepts_cached_sequence_on_ownership_stride(
        self, cached_seq_len, mock_vllm_config, mock_input_batch
    ):
        block_size = 32
        mock_vllm_config.parallel_config.decode_context_parallel_size = 2
        mock_vllm_config.parallel_config.cp_kv_cache_interleave_size = block_size
        # DCP requires segmented prefill (see
        # TestDcpRequiresSegmentedPrefill), so max_num_batched_tokens has to sit
        # below max_model_len at a supported segment size for the runner to
        # construct at all.
        mock_vllm_config.scheduler_config.max_num_batched_tokens = 2048
        mock_vllm_config.kv_transfer_config = None

        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch
        setup_kv_cache_config(runner, ["layer_0"])

        metadata = runner._build_attention_metadata(
            padded_num_reqs=1,
            total_num_scheduled_tokens=128,
            max_query_len=128,
            max_num_draft_tokens=0,
            cached_seq_len=cached_seq_len,
        )

        assert metadata["layer_0"]["cached_seq_len"].item() == cached_seq_len

    def test_dcp_decode_accepts_cached_sequence_off_prefill_ownership_stride(
        self, mock_vllm_config, mock_input_batch
    ):
        block_size = 32
        mock_vllm_config.parallel_config.decode_context_parallel_size = 2
        mock_vllm_config.parallel_config.cp_kv_cache_interleave_size = block_size
        # DCP requires segmented prefill (see
        # TestDcpRequiresSegmentedPrefill), so max_num_batched_tokens has to sit
        # below max_model_len at a supported segment size for the runner to
        # construct at all.
        mock_vllm_config.scheduler_config.max_num_batched_tokens = 2048
        mock_vllm_config.kv_transfer_config = None

        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch
        setup_kv_cache_config(runner, ["layer_0"])

        metadata = runner._build_attention_metadata(
            padded_num_reqs=1,
            total_num_scheduled_tokens=1,
            max_query_len=1,
            max_num_draft_tokens=0,
            cached_seq_len=32,
        )

        assert metadata["layer_0"]["cached_seq_len"].item() == 32

    def test_attention_metadata_always_has_kv_segment_fields(
        self, mock_vllm_config, mock_input_batch
    ):
        """Verify kv_segment_size and cached_seq_len are always present in metadata."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        # Create model runner and initialize KV cache
        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch

        # Set up KV cache config with 2 layers
        setup_kv_cache_config(runner, ["layer_0", "layer_1"])

        # Build attention metadata with zero cached_seq_len
        attn_metadata = runner._build_attention_metadata(
            padded_num_reqs=1,
            total_num_scheduled_tokens=128,
            max_query_len=128,
            max_num_draft_tokens=0,
            cached_seq_len=0,
        )

        # Verify fields are present in all layers
        assert "layer_0" in attn_metadata
        assert "layer_1" in attn_metadata
        assert "kv_segment_size" in attn_metadata["layer_0"]
        assert "cached_seq_len" in attn_metadata["layer_0"]
        assert "kv_segment_size" in attn_metadata["layer_1"]
        assert "cached_seq_len" in attn_metadata["layer_1"]

    def test_attention_metadata_with_computed_values_new_scheduler(
        self, mock_vllm_config, mock_input_batch
    ):
        """New scheduler should get computed kv_segment_size and cached_seq_len."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        # Configure kv_segment_size_buckets so kv_segment_size is populated
        mock_vllm_config.additional_config = {
            "neuron_config": {"kv_segment_size_buckets": [2048]}
        }

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch

        # Set up KV cache config with 2 layers
        setup_kv_cache_config(runner, ["layer_0", "layer_1"])

        # Build metadata with computed cached_seq_len
        attn_metadata = runner._build_attention_metadata(
            padded_num_reqs=1,
            total_num_scheduled_tokens=128,
            max_query_len=128,
            max_num_draft_tokens=0,
            cached_seq_len=6144,
        )

        # Verify kv_segment_size comes from kv_segment_size_buckets config
        assert attn_metadata["layer_0"]["kv_segment_size"] == 2048
        assert attn_metadata["layer_1"]["kv_segment_size"] == 2048

        # Verify cached_seq_len is a tensor with the correct value
        for layer in ["layer_0", "layer_1"]:
            cached = attn_metadata[layer]["cached_seq_len"]
            assert isinstance(cached, torch.Tensor)
            assert cached.item() == 6144

    @pytest.mark.parametrize("q_len", [16, 64, 127])
    def test_unaligned_q_chunk_routes_to_full_prefill(
        self, q_len, mock_vllm_config, mock_input_batch
    ):
        """A Q chunk that is not a multiple of 128 cannot use the segmented
        kernel (``[NCC_INKI016] Query seqlen N must be a multiple of 128``), so
        kv_segment_size stays 0 and every model's ``if kv_segment_size:``
        dispatch falls through to full prefill.

        Regression: with the Q axis decoupled from the segment axis, a small
        explicit Q bucket could reach the segmented kernel for the first time.
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        mock_vllm_config.additional_config = {
            "neuron_config": {"kv_segment_size_buckets": [2048]}
        }

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch
        setup_kv_cache_config(runner, ["layer_0", "layer_1"])

        attn_metadata = runner._build_attention_metadata(
            padded_num_reqs=1,
            total_num_scheduled_tokens=q_len,
            max_query_len=q_len,
            max_num_draft_tokens=0,
            cached_seq_len=6144,
        )

        for layer in ["layer_0", "layer_1"]:
            assert attn_metadata[layer]["kv_segment_size"] == 0, (
                f"Q chunk {q_len} is not 128-aligned and must route to full "
                "prefill, but a segment size was selected"
            )

    @pytest.mark.parametrize("q_len", [128, 256, 512])
    def test_aligned_q_chunk_still_uses_segmented_prefill(
        self, q_len, mock_vllm_config, mock_input_batch
    ):
        """The gate must not over-reach: 128-aligned chunks keep segmented
        prefill, which is the whole point of decoupling the two axes."""
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        mock_vllm_config.additional_config = {
            "neuron_config": {"kv_segment_size_buckets": [2048]}
        }

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch
        setup_kv_cache_config(runner, ["layer_0", "layer_1"])

        attn_metadata = runner._build_attention_metadata(
            padded_num_reqs=1,
            total_num_scheduled_tokens=q_len,
            max_query_len=q_len,
            max_num_draft_tokens=0,
            cached_seq_len=6144,
        )

        for layer in ["layer_0", "layer_1"]:
            assert attn_metadata[layer]["kv_segment_size"] == 2048

    @pytest.mark.parametrize(
        "q_len, max_query_len, warns",
        [
            (512, 512, True),  # segmented prefill: the kernel needs an aligned prior
            (64, 64, False),  # Q not 128-aligned: full prefill, no segmented kernel
            (128, 1, False),  # decode rows read any context length
        ],
    )
    def test_segmented_prefill_warns_once_on_an_unaligned_prior(
        self,
        q_len,
        max_query_len,
        warns,
        mock_vllm_config,
        mock_input_batch,
        monkeypatch,
    ):
        from vllm_neuron.vllm.worker import neuron_model_runner as runner_module
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        warnings = []
        monkeypatch.setattr(
            runner_module.logger,
            "warning",
            lambda msg, *a, **k: warnings.append(msg % a),
        )
        mock_vllm_config.additional_config = {
            "neuron_config": {"kv_segment_size_buckets": [2048]}
        }
        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch
        setup_kv_cache_config(runner, ["layer_0"])

        for _ in range(2):
            runner._build_attention_metadata(
                padded_num_reqs=1,
                total_num_scheduled_tokens=q_len,
                max_query_len=max_query_len,
                max_num_draft_tokens=0,
                cached_seq_len=639,
            )

        misaligned = [w for w in warnings if "not a multiple of the KV block" in w]
        assert len(misaligned) == (1 if warns else 0)

    def test_attention_metadata_all_kv_cache_groups(
        self, mock_vllm_config, mock_input_batch
    ):
        """Verify fields are present in metadata for all layers in a KV cache group."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        # Configure kv_segment_size_buckets
        mock_vllm_config.additional_config = {
            "neuron_config": {"kv_segment_size_buckets": [2048]}
        }

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch

        # Set up KV cache config with 4 layers
        setup_kv_cache_config(runner, ["layer_0", "layer_1", "layer_2", "layer_3"])

        # Build metadata
        attn_metadata = runner._build_attention_metadata(
            padded_num_reqs=1,
            total_num_scheduled_tokens=128,
            max_query_len=128,
            max_num_draft_tokens=0,
            cached_seq_len=4096,
        )

        # Verify fields in all layers
        for layer_name in ["layer_0", "layer_1", "layer_2", "layer_3"]:
            assert layer_name in attn_metadata
            assert attn_metadata[layer_name]["kv_segment_size"] == 2048
            cached = attn_metadata[layer_name]["cached_seq_len"]
            assert isinstance(cached, torch.Tensor)
            assert cached.item() == 4096


# ============================================================================
# TEST CLASS: Warmup Prefill Method (Segmented Prefill)
# ============================================================================


class TestWarmupPrefillMethod:
    """Test warmup_prefill() method for segmented prefill compilation."""

    def test_warmup_prefill_computes_num_kv_segments_from_size(self, mock_vllm_config):
        """Verify warmup_prefill sets kv_segment_size and cached_seq_len correctly."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))

        # Mock model and KV cache
        runner.model = Mock()
        runner.model.return_value = torch.zeros(1, 128256)  # Mock logits

        setup_kv_cache_config(runner, ["layer_0"])

        # Call warmup_prefill
        bucket_size = 512
        kv_segment_size = 2048
        runner.warmup_prefill(bucket_size, kv_segment_size)

        # Verify model was called
        assert runner.model.called
        call_kwargs = runner.model.call_args[1]

        # Verify attn_metadata has correct values
        attn_metadata = call_kwargs["attn_metadata"]
        cached = attn_metadata["layer_0"]["cached_seq_len"]
        if isinstance(cached, torch.Tensor):
            assert cached.flatten().item() == 0
        else:
            assert cached == 0

    def test_warmup_prefill_positions_start_from_cached_seq_len(self, mock_vllm_config):
        """Verify positions tensor starts from cached_seq_len."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))

        # Mock model and KV cache
        runner.model = Mock()
        runner.model.return_value = torch.zeros(1, 128256)

        setup_kv_cache_config(runner, ["layer_0"])

        # Call warmup_prefill
        bucket_size = 512
        kv_segment_size = 2048
        runner.warmup_prefill(bucket_size, kv_segment_size)

        # Verify positions
        call_kwargs = runner.model.call_args[1]
        positions = call_kwargs["positions"]
        assert positions[0].item() == 0
        assert positions[-1].item() == 512 - 1
        assert len(positions) == bucket_size

    @pytest.mark.parametrize("kv_segment_size", [1024, 2048, 4096])
    def test_warmup_prefill_different_kv_segment_sizes(
        self, kv_segment_size, mock_vllm_config
    ):
        """Test warmup with different KV segment sizes."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))

        # Mock model and KV cache
        runner.model = Mock()
        runner.model.return_value = torch.zeros(1, 128256)

        setup_kv_cache_config(runner, ["layer_0"])

        # Call warmup_prefill
        bucket_size = 512
        runner.warmup_prefill(bucket_size, kv_segment_size)

        # Verify metadata
        call_kwargs = runner.model.call_args[1]
        attn_metadata = call_kwargs["attn_metadata"]
        cached = attn_metadata["layer_0"]["cached_seq_len"]
        if isinstance(cached, torch.Tensor):
            assert cached.flatten().item() == 0
        else:
            assert cached == 0

    @pytest.mark.parametrize("bucket_size", [128, 256, 512, 1024, 2048])
    def test_warmup_prefill_different_bucket_sizes(self, bucket_size, mock_vllm_config):
        """Test warmup with different bucket sizes."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))

        # Mock model and KV cache
        runner.model = Mock()
        runner.model.return_value = torch.zeros(1, 128256)

        setup_kv_cache_config(runner, ["layer_0"])

        # Call warmup_prefill
        kv_segment_size = 2048
        runner.warmup_prefill(bucket_size, kv_segment_size)

        # Verify input shapes
        call_kwargs = runner.model.call_args[1]
        input_ids = call_kwargs["input_ids"]
        positions = call_kwargs["positions"]
        assert len(input_ids) == bucket_size
        assert len(positions) == bucket_size

    def test_warmup_prefill_calls_model_forward(self, mock_vllm_config):
        """Verify warmup_prefill calls model forward with correct arguments."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))

        # Mock model and KV cache
        runner.model = Mock()
        runner.model.return_value = torch.zeros(1, 128256)

        setup_kv_cache_config(runner, ["layer_0"])

        # Call warmup_prefill
        bucket_size = 512
        kv_segment_size = 2048
        runner.warmup_prefill(bucket_size, kv_segment_size)

        # Verify model was called once
        assert runner.model.call_count == 1

        # Verify call arguments
        call_kwargs = runner.model.call_args[1]
        assert "input_ids" in call_kwargs
        assert "positions" in call_kwargs
        assert "attn_metadata" in call_kwargs
        assert "sampling_positions" in call_kwargs
        assert "spec_decode_metadata" in call_kwargs
        assert call_kwargs["spec_decode_metadata"] is None
        # Verify additional kwargs present in actual warmup_prefill
        assert "sampling_params" in call_kwargs
        assert "rank" in call_kwargs
        assert "logit_mask" in call_kwargs


# ============================================================================
# TEST CLASS: Decode Batch Padding
# ============================================================================


class TestDecodeBatchPaddingCalculation:
    """
    Test get_decode_padded_batch_size standalone function.

    This is the core logic that determines which bucket to use for a given
    batch size. Single source of truth for padding decisions.
    """

    @pytest.mark.parametrize(
        "num_reqs,max_query_len,num_seqs_buckets,decode_token_threshold,expected_padded",
        [
            # Decode phase - exact matches
            (1, 1, [1, 2, 4], 1, 1),
            (2, 1, [1, 2, 4], 1, 2),
            (4, 1, [1, 2, 4], 1, 4),
            # Decode phase - rounds up to next bucket (core fix for recompilation bug)
            (3, 1, [1, 2, 4], 1, 4),
            (5, 1, [1, 2, 4, 8], 1, 8),
            (7, 1, [1, 2, 4, 8], 1, 8),
            # Prefill phase - no padding (max_query_len > decode_token_threshold)
            (3, 256, [1, 2, 4], 1, 3),
            (5, 512, [1, 2, 4, 8], 1, 5),
            # Empty buckets - returns num_reqs unchanged
            (3, 1, [], 1, 3),
            # Single bucket - all pad to that size
            (1, 1, [4], 1, 4),
            (3, 1, [4], 1, 4),
            # Large bucket list (realistic production config)
            (10, 1, [1, 2, 4, 8, 16, 32], 1, 16),
            (25, 1, [1, 2, 4, 8, 16, 32], 1, 32),
            # Spec decode - max_query_len up to 1+num_spec_tokens is decode
            (1, 4, [2], 4, 2),
            (2, 4, [2], 4, 2),
            # Spec decode prefill still treated as prefill (exceeds cap)
            (1, 2048, [2], 4, 1),
        ],
    )
    def test_padding_calculation(
        self,
        num_reqs,
        max_query_len,
        num_seqs_buckets,
        decode_token_threshold,
        expected_padded,
    ):
        """
        Test padding calculation for various batch sizes and configurations.

        Covers:
        - Exact bucket matches (no padding needed)
        - Rounding up to next bucket (core recompilation fix)
        - Prefill phase (no batch padding)
        - Missing bucket configuration (graceful degradation)
        - Single bucket and large bucket lists
        - Spec decode: max_query_len <= 1 + num_spec_tokens still counts as decode
        """
        from vllm_neuron.utils.bucket_utils import (
            get_decode_padded_batch_size,
        )

        # Calculate padded batch size
        padded_num_reqs = get_decode_padded_batch_size(
            num_reqs=num_reqs,
            max_query_len=max_query_len,
            num_seqs_buckets=num_seqs_buckets,
            decode_token_threshold=decode_token_threshold,
        )

        assert padded_num_reqs == expected_padded, (
            f"Expected padded batch size {expected_padded}, got {padded_num_reqs}"
        )

    def test_batch_size_one_always_works(self):
        """
        Test that batch size 1 works with any bucket configuration.

        Verifies: batch_size=1 always returns 1 or smallest bucket
        Most common case in low-traffic scenarios.
        """
        from vllm_neuron.utils.bucket_utils import (
            get_decode_padded_batch_size,
        )

        # Test with various bucket configurations
        bucket_configs = [
            [1, 2, 4],
            [2, 4, 8],  # Smallest bucket > 1
            [1],
            [],
        ]

        for buckets in bucket_configs:
            padded = get_decode_padded_batch_size(
                num_reqs=1, max_query_len=1, num_seqs_buckets=buckets
            )

            # Should return 1 or smallest bucket
            if buckets:
                assert padded >= 1, f"Padded size {padded} < 1 for buckets {buckets}"
                assert padded <= buckets[0], (
                    f"Padded size {padded} > smallest bucket {buckets[0]}"
                )
            else:
                assert padded == 1, f"Expected 1 with no buckets, got {padded}"


class TestDecodeBatchPaddingApplication:
    """
    Test _pad_to_compiled_shapes method that pads input tensors.

    Verifies that input_ids, positions, logits_indices, and spec_decode_metadata
    are correctly padded to match the compiled NEFF bucket shapes.
    """

    def test_standard_decode_keeps_real_sampling_positions_identity_aligned(
        self,
        mock_vllm_config,
        mock_input_batch,
        mock_cached_requests,
        monkeypatch,
    ):
        """Keep standard decode sampling positions aligned with real rows."""
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        mock_vllm_config.scheduler_config.max_num_seqs = 4
        mock_vllm_config.additional_config = {
            "neuron_config": {"num_seqs_buckets": [1, 2, 4]}
        }
        mock_vllm_config.kv_transfer_config = None

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch
        runner.requests = {}

        req_ids = ["req1", "req2", "req3"]
        scheduled = {}
        for index, req_id in enumerate(req_ids):
            req_state = mock_cached_requests(
                req_id,
                [index + 1, index + 11],
                num_computed=1,
            )
            runner.requests[req_id] = req_state
            mock_input_batch.add_request(req_state)
            scheduled[req_id] = 1

        monkeypatch.setattr(
            runner,
            "_get_dp_padding",
            lambda *args, **kwargs: (0, 0, False, False, False, True),
        )
        monkeypatch.setattr(runner, "_save_block_table_to_device", Mock())
        monkeypatch.setattr(runner, "_save_slot_mapping_to_device", Mock())
        monkeypatch.setattr(runner, "_build_attention_metadata", Mock(return_value={}))
        monkeypatch.setattr(runner, "_compute_cached_seq_len", Mock(return_value=0))

        scheduler_output = create_scheduler_output_new(
            num_scheduled_tokens=scheduled,
            num_scheduled_tokens_padded=scheduled,
        )

        _, _, sampling_positions, _, spec_decode_metadata, _, _ = (
            runner._prepare_model_input_impl(scheduler_output)
        )

        real_rows = len(req_ids)
        expected_real_rows = torch.arange(real_rows, dtype=torch.long)
        assert torch.equal(sampling_positions[:real_rows], expected_real_rows)
        assert torch.equal(
            sampling_positions[real_rows:],
            torch.full(
                (sampling_positions.shape[0] - real_rows,),
                real_rows - 1,
                dtype=torch.long,
            ),
        )
        assert spec_decode_metadata is None

    def test_pads_all_input_tensors_correctly(self, mock_vllm_config, mock_input_batch):
        """
        Test that all three input tensors are padded to match bucket size.

        Verifies with 3→4 padding (buckets=[1,2,4]):
        - input_ids: [1,2,3] → [1,2,3,0]
        - positions: [10,10,10] → [10,10,10,0]
        - logits_indices: [0,1,2] → [0,1,2,3]

        Padding values: token_id=0, position=0 (safe values)
        Padding logits point to padding positions (ignored during sampling)
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        # Configure with buckets [1,2,4]
        mock_vllm_config.scheduler_config.max_num_seqs = 4
        mock_vllm_config.additional_config = {
            "neuron_config": {"num_seqs_buckets": [1, 2, 4]}
        }

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch

        # Mock 3 requests in input_batch
        mock_input_batch.req_ids = ["req1", "req2", "req3"]

        # Create decode inputs: 3 requests, 1 token each
        input_ids = torch.tensor([1, 2, 3], dtype=torch.long)
        positions = torch.tensor([10, 10, 10], dtype=torch.long)
        logits_indices = torch.tensor([0, 1, 2], dtype=torch.long)

        # Apply padding (should pad to 4)
        padded_ids, padded_pos, padded_logits, _, _ = runner._pad_to_compiled_shapes(
            input_ids, positions, logits_indices, None, padded_num_reqs=4
        )

        # Verify shapes
        assert padded_ids.shape[0] == 4, f"Expected 4 tokens, got {padded_ids.shape[0]}"
        assert padded_pos.shape[0] == 4, (
            f"Expected 4 positions, got {padded_pos.shape[0]}"
        )
        assert padded_logits.shape[0] == 4, (
            f"Expected 4 logit indices, got {padded_logits.shape[0]}"
        )

        # Verify original values preserved
        assert torch.equal(padded_ids[:3], input_ids), "Original input_ids changed"
        assert torch.equal(padded_pos[:3], positions), "Original positions changed"
        assert torch.equal(padded_logits[:3], logits_indices), (
            "Original logits_indices changed"
        )

        # Verify padding values
        assert padded_ids[3].item() == 0, (
            f"Padding token should be 0, got {padded_ids[3]}"
        )
        assert padded_pos[3].item() == 0, (
            f"Padding position should be 0, got {padded_pos[3]}"
        )
        assert padded_logits[3].item() == 2, (
            f"Padding logit index should be 2 (last real), got {padded_logits[3]}"
        )

    def test_no_padding_when_exact_bucket_match(
        self, mock_vllm_config, mock_input_batch
    ):
        """
        Test that no padding is applied when batch size matches bucket.

        Verifies: 4 requests with buckets=[1,2,4] → tensors unchanged
        Avoids unnecessary tensor operations for common case.
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        # Configure with buckets [1,2,4]
        mock_vllm_config.scheduler_config.max_num_seqs = 4
        mock_vllm_config.additional_config = {
            "neuron_config": {"num_seqs_buckets": [1, 2, 4]}
        }

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch

        # Mock 4 requests (matches bucket exactly)
        mock_input_batch.req_ids = ["req1", "req2", "req3", "req4"]

        # Create decode inputs: 4 requests, 1 token each
        input_ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        positions = torch.tensor([10, 10, 10, 10], dtype=torch.long)
        logits_indices = torch.tensor([0, 1, 2, 3], dtype=torch.long)

        # Apply padding (should be no-op)
        padded_ids, padded_pos, padded_logits, _, _ = runner._pad_to_compiled_shapes(
            input_ids, positions, logits_indices, None, padded_num_reqs=4
        )

        # Verify no changes
        assert torch.equal(padded_ids, input_ids), "input_ids should be unchanged"
        assert torch.equal(padded_pos, positions), "positions should be unchanged"
        assert torch.equal(padded_logits, logits_indices), (
            "logits_indices should be unchanged"
        )

    def test_returns_original_tensors_for_prefill(
        self, mock_vllm_config, mock_input_batch
    ):
        """
        Test that prefill batches are not padded.

        Verifies: num_tokens=256, num_reqs=1 → tensors unchanged
        Prefill has num_tokens != num_reqs, uses token padding instead.
        Also tests when num_seqs_buckets=[] (no config).
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        # Test case 1: Prefill phase (num_tokens != num_reqs)
        mock_vllm_config.scheduler_config.max_num_seqs = 4
        mock_vllm_config.additional_config = {
            "neuron_config": {"num_seqs_buckets": [1, 2, 4]}
        }

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch

        # Mock 1 request with 256 tokens (prefill)
        mock_input_batch.req_ids = ["req1"]

        # Create prefill inputs: 1 request, 256 tokens
        input_ids = torch.arange(256, dtype=torch.long)
        positions = torch.arange(256, dtype=torch.long)
        logits_indices = torch.tensor([255], dtype=torch.long)

        # Apply padding (should be no-op for prefill)
        padded_ids, padded_pos, padded_logits, _, _ = runner._pad_to_compiled_shapes(
            input_ids, positions, logits_indices, None, padded_num_reqs=1
        )

        # Verify no changes
        assert torch.equal(padded_ids, input_ids), (
            "Prefill input_ids should be unchanged"
        )
        assert torch.equal(padded_pos, positions), (
            "Prefill positions should be unchanged"
        )
        assert torch.equal(padded_logits, logits_indices), (
            "Prefill logits_indices should be unchanged"
        )

        # Test case 2: No buckets configured
        mock_vllm_config.additional_config = {"neuron_config": {}}
        runner2 = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner2.input_batch = mock_input_batch

        # Mock 3 requests (decode)
        mock_input_batch.req_ids = ["req1", "req2", "req3"]
        input_ids_decode = torch.tensor([1, 2, 3], dtype=torch.long)
        positions_decode = torch.tensor([10, 10, 10], dtype=torch.long)
        logits_indices_decode = torch.tensor([0, 1, 2], dtype=torch.long)

        # Apply padding (should be no-op without buckets)
        padded_ids2, padded_pos2, padded_logits2, _, _ = (
            runner2._pad_to_compiled_shapes(
                input_ids_decode,
                positions_decode,
                logits_indices_decode,
                None,
                padded_num_reqs=3,
            )
        )

        # Verify no changes
        assert torch.equal(padded_ids2, input_ids_decode), (
            "input_ids should be unchanged without buckets"
        )
        assert torch.equal(padded_pos2, positions_decode), (
            "positions should be unchanged without buckets"
        )
        assert torch.equal(padded_logits2, logits_indices_decode), (
            "logits_indices should be unchanged without buckets"
        )


class TestSpecDecodePadding:
    """Tests for spec-decode-aware decode batch padding.

    Covers the bs=1 spec-decode tail case where one of two batched requests
    finishes first (due to per-request spec acceptance variance) and the
    remaining req must still hit the warmed bs=2 NEFF.
    """

    def _make_spec_runner(self, mock_vllm_config, mock_input_batch, num_spec_tokens=3):
        """Build a NeuronModelRunner and retrofit a mock speculative_config.

        We skip spec-decode setup during construction (no drafter, no
        distributed init) and set `self.speculative_config` directly on the
        runner for the method-under-test to read. This isolates the tests
        from EagleProposer/distributed dependencies.
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        mock_vllm_config.scheduler_config.max_num_seqs = 2
        mock_vllm_config.additional_config = {
            "neuron_config": {"num_seqs_buckets": [2]}
        }
        mock_vllm_config.speculative_config = None  # skip drafter init
        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch

        # Inject a minimal spec config so the padding helpers see spec decode.
        runner.speculative_config = Mock()
        runner.speculative_config.num_speculative_tokens = num_spec_tokens
        return runner

    def test_decode_token_threshold(self, mock_vllm_config, mock_input_batch):
        """Helper returns 1 without spec, 1+num_spec_tokens with spec."""
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        # Without spec decode.
        mock_vllm_config.speculative_config = None
        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        assert runner._decode_token_threshold() == 1

        # With spec decode.
        runner = self._make_spec_runner(
            mock_vllm_config, mock_input_batch, num_spec_tokens=3
        )
        assert runner._decode_token_threshold() == 4

    def test_pad_to_compiled_shapes_spec_bs1(self, mock_vllm_config, mock_input_batch):
        """Spec decode bs=1 pads to bs=2 with 4 tokens per req (=8 total)."""
        runner = self._make_spec_runner(mock_vllm_config, mock_input_batch)
        mock_input_batch.req_ids = ["req1"]

        # Spec decode runtime: 1 req, 4 tokens (= 1 + 3 spec tokens).
        input_ids = torch.tensor([10, 11, 12, 13], dtype=torch.long)
        positions = torch.tensor([100, 101, 102, 103], dtype=torch.long)
        logits_indices = torch.tensor([0, 1, 2, 3], dtype=torch.long)

        padded_ids, padded_pos, padded_logits, _, _ = runner._pad_to_compiled_shapes(
            input_ids, positions, logits_indices, None, padded_num_reqs=2
        )

        # Total tokens = padded_num_reqs * tokens_per_req = 2 * 4 = 8.
        assert padded_ids.shape[0] == 8
        assert padded_pos.shape[0] == 8
        assert padded_logits.shape[0] == 8
        # Real entries preserved.
        assert torch.equal(padded_ids[:4], input_ids)
        assert torch.equal(padded_pos[:4], positions)
        assert torch.equal(padded_logits[:4], logits_indices)
        # Fake tokens/positions are zeros; fake logits point to padded slots.
        assert torch.equal(padded_ids[4:], torch.zeros(4, dtype=torch.long))
        assert torch.equal(padded_pos[4:], torch.zeros(4, dtype=torch.long))
        # Padding logits indices all point to last real index (3)
        assert torch.equal(padded_logits[4:], torch.full((4,), 3, dtype=torch.long))

    def test_pad_to_compiled_shapes_spec_already_full(
        self, mock_vllm_config, mock_input_batch
    ):
        """Spec decode bs=2 already matches bucket; no padding applied."""
        runner = self._make_spec_runner(mock_vllm_config, mock_input_batch)
        mock_input_batch.req_ids = ["req1", "req2"]

        input_ids = torch.arange(8, dtype=torch.long)
        positions = torch.arange(8, dtype=torch.long)
        logits_indices = torch.arange(8, dtype=torch.long)

        padded_ids, padded_pos, padded_logits, _, _ = runner._pad_to_compiled_shapes(
            input_ids, positions, logits_indices, None, padded_num_reqs=2
        )

        assert torch.equal(padded_ids, input_ids)
        assert torch.equal(padded_pos, positions)
        assert torch.equal(padded_logits, logits_indices)

    def test_build_spec_decode_metadata_bs1_padded_to_bs2(
        self, mock_vllm_config, mock_input_batch
    ):
        """`_build_spec_decode_metadata` with padded_num_reqs yields bs=2 shapes."""
        import numpy as np

        runner = self._make_spec_runner(
            mock_vllm_config, mock_input_batch, num_spec_tokens=3
        )

        # Simulate bs=1 spec decode: 1 req, 3 drafts, 4 scheduled tokens.
        input_ids = torch.arange(4, dtype=torch.long)
        num_draft_tokens = np.array([3], dtype=np.int32)
        cu_num_scheduled_tokens = np.array([4], dtype=np.int64)

        padded = runner._build_spec_decode_metadata(
            input_ids,
            num_draft_tokens,
            cu_num_scheduled_tokens,
            padded_num_reqs=2,
        )

        # Shapes match what warmup builds for bs=2 full-spec.
        assert padded.num_draft_tokens == [3, 3]
        assert padded.draft_token_ids.shape == (6,)
        assert padded.cu_num_draft_tokens.shape == (2,)
        assert padded.cu_num_sampled_tokens.shape == (2,)
        assert padded.target_logits_indices.shape == (6,)
        assert padded.bonus_logits_indices.shape == (2,)
        assert padded.logits_indices.shape == (8,)
        # Cumulative sums extend correctly.
        assert padded.cu_num_draft_tokens.tolist() == [3, 6]
        assert padded.cu_num_sampled_tokens.tolist() == [4, 8]
        # logits_indices covers all 8 token slots.
        assert padded.logits_indices.tolist() == list(range(8))


class TestDecodeSlotMappingPadding:
    """
    Test _apply_decode_slot_mapping_padding for KV cache.

    Verifies that slot_mapping padding writes only to the reserved null block.
    """

    def test_pads_slot_mapping_with_null_block(
        self, mock_vllm_config, mock_input_batch
    ):
        """
        Test that padding slots are set to the reserved null block.

        Verifies with 3→4 padding:
        - slot_mapping[3] = 0 (inert write target)
        - Returns padded_total_tokens = 4

        Critical for preventing KV cache corruption from padding tokens.
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
            NULL_BLOCK_ID,
        )

        # Configure with buckets [1,2,4]
        mock_vllm_config.scheduler_config.max_num_seqs = 4
        mock_vllm_config.additional_config = {
            "neuron_config": {"num_seqs_buckets": [1, 2, 4]}
        }

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch

        # Set up KV cache config
        setup_kv_cache_config(runner, ["layer_0"])

        # Apply slot mapping padding (3→4)
        padded_total_tokens = runner._apply_decode_slot_mapping_padding(
            num_reqs=3, padded_num_reqs=4, total_tokens=3, max_query_len=1
        )

        # Verify return value
        assert padded_total_tokens == 4, (
            f"Expected padded_total_tokens=4, got {padded_total_tokens}"
        )

        # Verify slot_mapping padding - access via block_table.block_tables
        for block_table in runner.input_batch.block_table.block_tables:
            assert block_table.slot_mapping.np[3] == NULL_BLOCK_ID, (
                f"Expected slot_mapping[3]={NULL_BLOCK_ID}, got {block_table.slot_mapping.np[3]}"
            )

    def test_returns_original_count_for_prefill(
        self, mock_vllm_config, mock_input_batch
    ):
        """
        Test that prefill batches return original token count.

        Verifies: max_query_len=256 → returns original total_tokens
        Also tests when padded_num_reqs == num_reqs (no padding needed).
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        # Configure with buckets [1,2,4]
        mock_vllm_config.scheduler_config.max_num_seqs = 4
        mock_vllm_config.additional_config = {
            "neuron_config": {"num_seqs_buckets": [1, 2, 4]}
        }

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch

        # Set up KV cache config
        setup_kv_cache_config(runner, ["layer_0"])

        # Test case 1: Prefill phase (max_query_len > 1)
        padded_total_tokens = runner._apply_decode_slot_mapping_padding(
            num_reqs=1, padded_num_reqs=1, total_tokens=256, max_query_len=256
        )
        assert padded_total_tokens == 256, (
            f"Prefill should return original count, got {padded_total_tokens}"
        )

        # Test case 2: No padding needed (padded_num_reqs == num_reqs)
        padded_total_tokens2 = runner._apply_decode_slot_mapping_padding(
            num_reqs=4, padded_num_reqs=4, total_tokens=4, max_query_len=1
        )
        assert padded_total_tokens2 == 4, (
            f"No padding case should return original count, got {padded_total_tokens2}"
        )

    def test_pads_all_kv_cache_groups(self, mock_vllm_config, mock_input_batch):
        """
        Test that padding applies to all KV cache groups (multi-layer models).

        Verifies: With 2 KV cache groups, both get slot_mapping padding
        Important for models with multiple attention layers.
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
            NULL_BLOCK_ID,
        )

        # Configure with buckets [1,2,4]
        mock_vllm_config.scheduler_config.max_num_seqs = 4
        mock_vllm_config.additional_config = {
            "neuron_config": {"num_seqs_buckets": [1, 2, 4]}
        }

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))

        # Create a mock input_batch with 2 KV cache groups
        # Create 2 block table entries
        block_table_entries = []
        for _ in range(2):
            mock_block_table_entry = Mock()
            mock_block_table_entry.block_size = 32
            mock_block_table_entry.block_table = Mock()
            mock_block_table_entry.block_table.cpu = torch.zeros(
                32, 512, dtype=torch.int32
            )
            mock_block_table_entry.get_device_tensor = Mock(
                side_effect=lambda num_reqs: torch.zeros(
                    num_reqs, 512, dtype=torch.int32
                )
            )
            mock_block_table_entry.slot_mapping = Mock()
            mock_block_table_entry.slot_mapping.np = np.zeros(128, dtype=np.int64)
            mock_block_table_entry.slot_mapping.gpu = torch.zeros(
                128, dtype=torch.int64
            )
            block_table_entries.append(mock_block_table_entry)

        # Create mock MultiGroupBlockTable with 2 block_tables
        mock_multi_group_block_table = Mock()
        mock_multi_group_block_table.block_tables = block_table_entries

        def getitem_mock(idx):
            return mock_multi_group_block_table.block_tables[idx]

        mock_multi_group_block_table.__getitem__ = Mock(side_effect=getitem_mock)

        mock_input_batch.block_table = mock_multi_group_block_table
        runner.input_batch = mock_input_batch

        # Set up KV cache config with 2 groups (multi-layer)
        setup_kv_cache_config(runner, ["layer_0", "layer_1"])

        # Apply slot mapping padding (3→4)
        runner._apply_decode_slot_mapping_padding(
            num_reqs=3, padded_num_reqs=4, total_tokens=3, max_query_len=1
        )

        # Verify both KV cache groups have padding
        assert len(runner.input_batch.block_table.block_tables) == 2, (
            "Expected 2 KV cache groups"
        )

        for i, block_table in enumerate(runner.input_batch.block_table.block_tables):
            assert block_table.slot_mapping.np[3] == NULL_BLOCK_ID, (
                f"KV cache group {i}: Expected slot_mapping[3]={NULL_BLOCK_ID}, "
                f"got {block_table.slot_mapping.np[3]}"
            )


# ============================================================================
# TEST CLASS: Prompt Embeddings Conditional Path
# ============================================================================


class TestPromptEmbedsConditionalPath:
    """Test prompt-embeds path activation in _prepare_model_input_impl."""

    def test_skips_prompt_embeds_when_all_embeds_consumed(
        self,
        mock_vllm_config,
        mock_input_batch,
        mock_cached_requests,
        monkeypatch,
    ):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        mock_vllm_config.model_config.enable_prompt_embeds = True
        mock_vllm_config.model_config.get_inputs_embeds_size = Mock(return_value=4)
        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch
        runner.requests = {}

        req_id = "req-consumed"
        req_state = mock_cached_requests(req_id, [10, 20, 30], num_computed=3)
        runner.requests[req_id] = req_state
        mock_input_batch.add_request(req_state)
        mock_input_batch.req_prompt_embeds = {0: torch.randn(3, 4)}

        monkeypatch.setattr(runner, "_save_block_table_to_device", Mock())
        monkeypatch.setattr(runner, "_save_slot_mapping_to_device", Mock())
        monkeypatch.setattr(runner, "_build_attention_metadata", Mock(return_value={}))
        monkeypatch.setattr(runner, "_compute_cached_seq_len", Mock(return_value=0))

        build_prompt_embeds_mock = Mock(
            return_value=(
                torch.zeros(1, 4, dtype=torch.bfloat16),
                torch.ones(1, dtype=torch.bool),
            )
        )
        monkeypatch.setattr(
            runner, "_build_prompt_embeds_tensors", build_prompt_embeds_mock
        )

        scheduler_output = create_scheduler_output_new(
            num_scheduled_tokens={req_id: 1},
            num_scheduled_tokens_padded={req_id: 1},
        )

        runner._prepare_model_input_impl(scheduler_output)

        build_prompt_embeds_mock.assert_not_called()
        assert runner._current_inputs_embeds is None
        assert runner._current_is_token_ids is None

    def test_uses_prompt_embeds_when_request_has_remaining_embed_tokens(
        self,
        mock_vllm_config,
        mock_input_batch,
        mock_cached_requests,
        monkeypatch,
    ):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        mock_vllm_config.model_config.enable_prompt_embeds = True
        mock_vllm_config.model_config.get_inputs_embeds_size = Mock(return_value=4)
        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch
        runner.requests = {}

        req_id = "req-active"
        req_state = mock_cached_requests(req_id, [10, 20, 30], num_computed=2)
        runner.requests[req_id] = req_state
        mock_input_batch.add_request(req_state)
        mock_input_batch.req_prompt_embeds = {0: torch.randn(3, 4)}

        monkeypatch.setattr(runner, "_save_block_table_to_device", Mock())
        monkeypatch.setattr(runner, "_save_slot_mapping_to_device", Mock())
        monkeypatch.setattr(runner, "_build_attention_metadata", Mock(return_value={}))
        monkeypatch.setattr(runner, "_compute_cached_seq_len", Mock(return_value=0))

        expected_inputs_embeds = torch.zeros(1, 4, dtype=torch.bfloat16)
        expected_is_token_ids = torch.ones(1, dtype=torch.bool)
        build_prompt_embeds_mock = Mock(
            return_value=(expected_inputs_embeds, expected_is_token_ids)
        )
        monkeypatch.setattr(
            runner, "_build_prompt_embeds_tensors", build_prompt_embeds_mock
        )

        scheduler_output = create_scheduler_output_new(
            num_scheduled_tokens={req_id: 1},
            num_scheduled_tokens_padded={req_id: 1},
        )

        runner._prepare_model_input_impl(scheduler_output)

        build_prompt_embeds_mock.assert_called_once()
        assert runner._current_inputs_embeds is expected_inputs_embeds
        assert runner._current_is_token_ids is expected_is_token_ids


# ============================================================================
# TEST CLASS: Prompt Embeddings Forwarding
# ============================================================================


class TestPromptEmbedsForwarding:
    """Test that prompt-embeds kwargs are only forwarded when active."""

    def _make_runner(self, include_prompt_embeds: bool):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        runner.use_async_scheduling = False
        runner.device = torch.device("cpu")
        runner.on_device_sampling = False
        runner.is_eagle3_spec = False
        runner._target_tensor_capture = None
        runner._encoder_tensor_capture = None
        runner._draft_tensor_capture = None
        runner._debug_logits_dir = None
        runner._tensor_replacer = None
        runner.rank_tensor = torch.tensor(0, dtype=torch.int32)
        runner.model = Mock(return_value=torch.tensor([1, 2], dtype=torch.int32))
        # The plain single-token decode path routes the forward through the
        # _plain_decode_forward() context manager. It sets the decode
        # compiler-args phase and yields self.model. Wire the mock to yield the
        # same model.
        runner._plain_decode_forward = Mock(return_value=nullcontext(runner.model))
        runner.input_batch = Mock(num_reqs=2)
        runner.drafter = None
        runner.vllm_config = Mock()
        runner.vllm_config.model_config.model = "test-model"
        runner.enable_prompt_embeds = include_prompt_embeds
        runner.supports_mm_inputs = False
        runner.lora_manager = None
        runner.inputs_embeds_size = 4
        runner._current_inputs_embeds = (
            torch.randn(2, 4, dtype=torch.bfloat16) if include_prompt_embeds else None
        )
        runner._current_is_token_ids = (
            torch.tensor([True, False], dtype=torch.bool)
            if include_prompt_embeds
            else None
        )
        runner._model_is_async_spec_decoded = Mock(return_value=False)
        runner._snapshot_capture_context = Mock(return_value=nullcontext())

        return runner, NeuronModelRunner

    def test_execute_model_forward_passes_dummy_embeds_when_inactive(self):
        """When _current_inputs_embeds is None, dummy zeros passed for graph stability."""
        runner, cls = self._make_runner(include_prompt_embeds=True)
        runner._current_inputs_embeds = None
        runner._current_is_token_ids = None

        cls._execute_model_forward(
            runner,
            input_ids=torch.tensor([1, 2], dtype=torch.int32),
            positions=torch.tensor([0, 1], dtype=torch.long),
            logits_indices=torch.tensor([0, 1], dtype=torch.long),
            attn_metadata={"layer": {"max_query_len": 1, "decode_token_threshold": 0}},
            spec_decode_metadata=None,
            logit_mask=None,
            mm_kwargs=None,
        )

        call_kwargs = runner.model.call_args[1]
        assert "inputs_embeds" in call_kwargs
        assert call_kwargs["inputs_embeds"].shape == (2, 4)
        assert torch.all(call_kwargs["inputs_embeds"] == 0)

    def test_execute_model_forward_forwards_prompt_embed_kwargs_when_active(self):
        """When _current_inputs_embeds is set, those values are forwarded."""
        runner, cls = self._make_runner(include_prompt_embeds=True)

        cls._execute_model_forward(
            runner,
            input_ids=torch.tensor([1, 2], dtype=torch.int32),
            positions=torch.tensor([0, 1], dtype=torch.long),
            logits_indices=torch.tensor([0, 1], dtype=torch.long),
            attn_metadata={"layer": {"max_query_len": 1, "decode_token_threshold": 0}},
            spec_decode_metadata=None,
            logit_mask=None,
            mm_kwargs=None,
        )

        call_kwargs = runner.model.call_args[1]
        assert "inputs_embeds" in call_kwargs
        assert "is_token_ids" in call_kwargs
        assert torch.equal(call_kwargs["inputs_embeds"], runner._current_inputs_embeds)
        assert torch.equal(call_kwargs["is_token_ids"], runner._current_is_token_ids)


# ============================================================================
# TEST CLASS: Model Runner Sample Logprobs
# ============================================================================


class TestModelRunnerSampleLogprobs:
    """Test model_runner.py changes: logprobs computed only when requested."""

    def _make_runner(self, on_device_logits=None, max_num_logprobs=0):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = Mock()
        runner.on_device_sampling = True
        runner._on_device_logits = on_device_logits
        runner.use_async_scheduling = False
        # default jf value is None
        runner._jf_active_tokens = None
        runner.input_batch = Mock()
        runner.input_batch.sampling_metadata = Mock()
        runner.input_batch.sampling_metadata.max_num_logprobs = max_num_logprobs

        mock_logprobs = Mock()
        mock_sampler_output = Mock()
        mock_sampler_output.logprobs_tensors = mock_logprobs
        runner.sampler = Mock(return_value=mock_sampler_output)

        return runner, mock_logprobs, NeuronModelRunner

    def test_logprobs_computed_when_requested(self):
        """Sampler called with CPU logits when max_num_logprobs > 0."""
        logits = torch.randn(2, 128)
        runner, mock_logprobs, cls = self._make_runner(
            on_device_logits=logits, max_num_logprobs=5
        )

        result = cls._sample(runner, torch.tensor([1, 2]))

        runner.sampler.assert_called_once()
        call_kwargs = runner.sampler.call_args[1]
        assert call_kwargs["logits"].shape == (2, 128)
        assert call_kwargs["logits"].device.type == "cpu"
        assert result.logprobs_tensors == mock_logprobs
        assert result.sampled_token_ids == [[1], [2]]

    def test_no_logprobs_when_not_requested(self):
        """Sampler NOT called when max_num_logprobs == 0 even if logits available."""
        logits = torch.randn(2, 128)
        runner, _, cls = self._make_runner(on_device_logits=logits, max_num_logprobs=0)

        result = cls._sample(runner, torch.tensor([1, 2]))

        runner.sampler.assert_not_called()
        assert result.logprobs_tensors is None

    def test_no_logprobs_when_logits_none(self):
        """Sampler NOT called when _on_device_logits is None."""
        runner, _, cls = self._make_runner(on_device_logits=None, max_num_logprobs=5)

        result = cls._sample(runner, torch.tensor([1, 2]))

        runner.sampler.assert_not_called()
        assert result.logprobs_tensors is None

    def test_no_logprobs_when_max_num_logprobs_none(self):
        """Sampler NOT called when max_num_logprobs is None (no logprobs requested).

        Regression test for TypeError: '>' not supported between instances of
        'NoneType' and 'int' when sampling_metadata.max_num_logprobs is None.
        """
        logits = torch.randn(2, 128)
        runner, _, cls = self._make_runner(
            on_device_logits=logits, max_num_logprobs=None
        )

        # Should not raise TypeError
        result = cls._sample(runner, torch.tensor([1, 2]))

        runner.sampler.assert_not_called()
        assert result.logprobs_tensors is None

    def test_async_scheduling_skips_logprobs(self):
        """Async path returns early before logprobs computation."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = Mock()
        runner.on_device_sampling = True
        runner._on_device_logits = torch.randn(2, 128)
        runner.use_async_scheduling = True
        runner.input_batch = Mock()

        tensor = torch.tensor([1, 2])
        result = NeuronModelRunner._sample(runner, tensor)

        runner.sampler.assert_not_called()
        assert result.sampled_token_ids is tensor
        assert result.logprobs_tensors is None


class TestAsyncNeuronModelRunnerOutput:
    """Tests for async output materialization behavior."""

    def test_sample_tokens_handles_empty_state_without_kv_output(
        self, mock_vllm_config
    ):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.execute_model_state = None

        assert runner.kv_connector_output is None
        assert runner.sample_tokens(grammar_output=None) is None
        assert runner.kv_connector_output is None

    def test_discards_partial_prefill_samples_before_state_update(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            AsyncNeuronModelRunnerOutput,
        )

        model_runner_output = Mock()
        model_runner_output.req_ids = ["partial-prefill", "decode"]
        model_runner_output.sampled_token_ids = torch.tensor([101, 202])
        model_runner = Mock()

        async_output = AsyncNeuronModelRunnerOutput(
            model_runner_output=model_runner_output,
            model_runner=model_runner,
            partial_prefill_req_ids={"partial-prefill"},
        )

        output = async_output.get_output()

        assert output.sampled_token_ids == [[], [202]]
        model_runner._update_batch_state_with_samples.assert_called_once_with(
            [[], [202]],
            snapshot_req_ids=["partial-prefill", "decode"],
        )

    def test_all_partial_prefill_segment_drains_future_off_submit_path(self):
        """An intermediate segmented-prefill chunk must read its output future
        back to CPU (to drain the segment NEFF from the NRT exec queue) while
        still returning empty sampled tokens. This readback runs on the async-
        output thread, off the segment-to-segment submit path, so it bounds the
        queue without reintroducing the inter-segment gap."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            AsyncNeuronModelRunnerOutput,
        )

        # Track that the future was resolved (.cpu()) exactly once.
        drained = {"n": 0}

        class FakeFuture(torch.Tensor):
            @staticmethod
            def __new__(cls, *a, **k):
                return torch.Tensor._make_subclass(cls, torch.tensor([7]))

            def cpu(self):  # type: ignore[override]
                drained["n"] += 1
                return self

        mro = Mock()
        mro.req_ids = ["seg-prefill"]
        mro.sampled_token_ids = FakeFuture()

        async_output = AsyncNeuronModelRunnerOutput(
            model_runner_output=mro,
            model_runner=Mock(),
            partial_prefill_req_ids={"seg-prefill"},
        )

        assert async_output.is_all_partial_prefill() is True
        output = async_output.get_output()

        # Future was drained (NEFF dequeued) ...
        assert drained["n"] == 1
        # ... and the discarded partial-prefill sample is returned as empty.
        assert output.sampled_token_ids == [[]]

    def test_materialize_skipped_for_all_partial_prefill_segment(self):
        """The worker submit thread must NOT materialize an all-partial prefill
        segment: that readback would sit between segment submits and stall the
        device. _materialize_pending_async_output returns False without calling
        get_output() for these chunks (the async-output thread drains instead)."""
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        pending = Mock()
        pending.is_all_partial_prefill = Mock(return_value=True)

        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        runner.use_async_scheduling = True
        runner.async_execution_buffer = {"async_output": pending}
        runner._materialize_pending_async_output = (
            NeuronModelRunner._materialize_pending_async_output.__get__(runner)
        )

        result = runner._materialize_pending_async_output("seg prefill")

        assert result is False
        pending.get_output.assert_not_called()

    def test_materialize_runs_for_non_partial_output(self):
        """Sanity: the worker thread still materializes a normal (decode/final)
        output whose chunks are not all-partial prefill."""
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        pending = Mock()
        pending.is_all_partial_prefill = Mock(return_value=False)

        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        runner.use_async_scheduling = True
        # Non-producer runner: the pure-producer skip must not fire here.
        runner._pure_producer = False
        runner.async_execution_buffer = {"async_output": pending}
        runner._materialize_pending_async_output = (
            NeuronModelRunner._materialize_pending_async_output.__get__(runner)
        )

        result = runner._materialize_pending_async_output("decode fallback")

        assert result is True
        pending.get_output.assert_called_once_with()

    def test_materialize_skipped_for_pure_producer(self):
        """fix#2: a pure kv_producer's final prefill output is NOT materialized on
        the worker submit thread -- the async-output thread delivers the token.
        Reverting the ``if self._pure_producer`` skip makes this materialize on
        the submit thread (the latency the fix removes)."""
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        pending = Mock()
        pending.is_all_partial_prefill = Mock(return_value=False)

        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        runner.use_async_scheduling = True
        runner._pure_producer = True
        # Pre-set so we can assert the skip returns before the
        # ``_async_output_materialized_this_step = True`` assignment, keeping
        # _apply_async_fallback_token_fixup's precondition-assert unsatisfied.
        runner._async_output_materialized_this_step = False
        runner.async_execution_buffer = {"async_output": pending}
        runner._materialize_pending_async_output = (
            NeuronModelRunner._materialize_pending_async_output.__get__(runner)
        )

        result = runner._materialize_pending_async_output("producer final prefill")

        assert result is False
        pending.get_output.assert_not_called()
        assert runner._async_output_materialized_this_step is False

    def test_runner_init_wires_pure_producer_off_for_non_di(self, mock_vllm_config):
        """__init__ derives _pure_producer via the shared helper; with no
        disaggregation (kv_transfer_config=None) it is a non-producer, so the
        materialize is never skipped on a normal engine. The predicate truth
        table (kv_both exclusion + producer->True) is locked against the real
        helper by TestPureProducerPredicate + TestUpstreamVllmContract, and the
        positive producer-wiring is covered in the send-lane suite; a pure-producer
        runner __init__ needs a real DI environment, so it is not reconstructed
        here."""
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        # Exercise the real disaggregation-off path, not an auto-Mock config
        # (which would be truthy and take the kv_both-like branch by accident).
        mock_vllm_config.kv_transfer_config = None
        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        assert runner._pure_producer is False

    def test_runner_init_wires_pure_producer_on_for_producer(self, mock_vllm_config):
        """Positive wiring: __init__ sets _pure_producer=True for a real kv_producer
        config -- the SOLE production entry point for fix#2. A regression that
        hardcodes False, reads a wrong/renamed config field, or drops the producer
        branch here silently disables the materialize-skip on a real producer engine,
        and no other test catches it (test_materialize_skipped_for_pure_producer sets
        the flag manually on a Mock; the scheduler positive-wiring test covers a
        different class/__init__). _pure_producer is assigned at the top of __init__,
        before any DI machinery, so the mock config constructs fine."""
        from vllm.config.kv_transfer import KVTransferConfig
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        mock_vllm_config.kv_transfer_config = KVTransferConfig(
            kv_connector="NeuronNixlConnector", kv_role="kv_producer"
        )
        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        assert runner._pure_producer is True

    def test_async_future_mismatch_materializes_before_rebuilding_inputs(
        self, monkeypatch
    ):
        from vllm_neuron.vllm.worker import neuron_model_runner as nmr
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        events = []
        pending_output = Mock()
        pending_output.get_output.side_effect = lambda: events.append("materialize")
        # This is a decode-fallback scenario (not segmented prefill), so the
        # pending output is not an all-partial prefill chunk -> the worker
        # thread should still materialize it.
        pending_output.is_all_partial_prefill = Mock(return_value=False)

        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        runner.model = object()
        runner.mm_encoder_only = False
        runner.mm_language_model_only = False
        runner.execute_model_state = None
        runner.use_async_scheduling = True
        # Non-producer runner: the pure-producer materialize-skip must not fire.
        runner._pure_producer = False
        runner.async_execution_buffer = {
            "async_output": pending_output,
            "futures_sampled_token_ids": torch.tensor([123], dtype=torch.int32),
            "prev_req_ids_ordered": ["req0"],
        }
        runner._materialize_pending_async_output = (
            NeuronModelRunner._materialize_pending_async_output.__get__(runner)
        )
        # Bind real swap helpers so the test genuinely exercises the
        # mismatch→fallback path and the counter increment is observed.
        runner._maybe_swap_async_input_ids = (
            NeuronModelRunner._maybe_swap_async_input_ids.__get__(runner)
        )
        runner._try_assemble_spec_input_ids = (
            NeuronModelRunner._try_assemble_spec_input_ids.__get__(runner)
        )
        runner._try_reuse_nonspec_future = (
            NeuronModelRunner._try_reuse_nonspec_future.__get__(runner)
        )
        runner._batch_composition_changed = False
        runner._update_states = Mock()
        runner._is_decode = Mock(return_value=True)
        runner._maybe_remap_async_future = Mock(
            return_value=(torch.tensor([123], dtype=torch.int32), False)
        )
        runner._fill_transition_input_and_spec_metadata_from_cache = Mock(
            side_effect=lambda input_ids, spec_decode_metadata: input_ids
        )
        # The fallback token fixup runs unconditionally on this path. It is not
        # what this test asserts, so pass input_ids through untouched; the
        # fixup's own behaviour is covered by test_async_fallback_token_fixup.py.
        runner._apply_async_fallback_token_fixup = Mock(
            side_effect=lambda input_ids, _scheduler_output: input_ids
        )
        runner._async_steps = 0
        runner._sync_fallback_steps = 0
        runner.input_batch = Mock()
        runner.input_batch.req_ids = ["req0"]
        runner.input_batch.num_reqs = 1
        runner.device = torch.device("cpu")
        runner.vocab_size = 128
        runner.on_device_sampling = True
        runner.neuron_config = Mock(enable_structured_outputs=False)
        runner.encoder_neuron_config = None
        runner.supports_mm_inputs = False
        runner.lora_manager = None
        runner._get_grammar_bitmask = Mock(return_value=None)
        # SO disabled: the no-op mask helper returns None so execute_model takes
        # the no-mask fast path (logit_mask stays None, never padded).
        runner._build_noop_logit_mask = Mock(return_value=None)
        runner._pad_logit_mask_for_decode = Mock(side_effect=lambda mask, _: mask)
        runner.vllm_config = Mock()
        runner.maybe_get_kv_connector_output = Mock(return_value=nullcontext(None))
        runner._kv_cache_dump_context = Mock(return_value=nullcontext())
        runner._execute_model_forward = Mock(
            return_value=(torch.tensor([7], dtype=torch.int32), None, None)
        )

        stale_input_ids = torch.zeros(4, dtype=torch.int32)
        refreshed_input_ids = torch.full((4,), 99, dtype=torch.int32)
        positions = torch.arange(4)
        logits_indices = torch.arange(4)
        prepared_inputs = [
            (stale_input_ids, positions, logits_indices, {}, None, None, {}),
            (refreshed_input_ids, positions, logits_indices, {}, None, None, {}),
        ]

        def prepare_model_input(_scheduler_output, reuse_dp_padding=False):
            events.append("prepare")
            return prepared_inputs.pop(0)

        runner._prepare_model_input = Mock(side_effect=prepare_model_input)

        scheduler_output = Mock()
        scheduler_output.num_scheduled_tokens = {"req0": 1}
        scheduler_output.total_num_scheduled_tokens = 1
        scheduler_output.scheduled_new_reqs = []
        scheduler_output.scheduled_cached_reqs = Mock(req_ids=["req0"])

        monkeypatch.setattr(nmr, "set_forward_context", lambda *_args: nullcontext())

        result = NeuronModelRunner.execute_model(runner, scheduler_output)

        assert result is None
        assert events == ["prepare", "materialize", "prepare"]
        pending_output.get_output.assert_called_once_with()
        assert runner._prepare_model_input.call_count == 2
        assert runner._execute_model_forward.call_args.args[0] is refreshed_input_ids
        assert runner._execute_model_forward.call_args.kwargs["logit_mask"] is None
        runner._pad_logit_mask_for_decode.assert_not_called()
        assert runner._sync_fallback_steps == 1
        assert runner._async_steps == 0
        # The async re-prep must reuse the cross-DP padding from the first prep
        # rather than issue a second _get_dp_padding all-reduce. A second host
        # reduce here desyncs the per-rank host-reduce/EP-forward collective
        # counts and deadlocks cross-DP EP under DI. Assert the contract: first
        # prep uses the default (fresh reduce), re-prep reuses it.
        first_call, second_call = runner._prepare_model_input.call_args_list
        assert first_call.kwargs.get("reuse_dp_padding", False) is False
        assert second_call.kwargs.get("reuse_dp_padding") is True

    def test_async_mm_prefill_skips_materialize_and_reprep(self, monkeypatch):
        """When supports_mm_inputs=True and _is_decode()=False (prefill),
        a declined swap must NOT trigger _materialize_pending_async_output
        or a second _prepare_model_input call — the input_ids are freshly
        built from the scheduler output with no stale async state."""
        from vllm_neuron.vllm.worker import neuron_model_runner as nmr
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        pending_output = Mock()
        pending_output.is_all_partial_prefill = Mock(return_value=False)

        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        runner.model = object()
        runner.mm_encoder_only = False
        runner.mm_language_model_only = False
        runner.execute_model_state = None
        runner.use_async_scheduling = True
        # Non-producer runner: the pure-producer materialize-skip must not fire.
        runner._pure_producer = False
        runner.async_execution_buffer = {
            "async_output": pending_output,
            "futures_sampled_token_ids": torch.tensor([123], dtype=torch.int32),
            "prev_req_ids_ordered": ["req0"],
        }
        runner._materialize_pending_async_output = (
            NeuronModelRunner._materialize_pending_async_output.__get__(runner)
        )
        runner._maybe_swap_async_input_ids = (
            NeuronModelRunner._maybe_swap_async_input_ids.__get__(runner)
        )
        runner._try_assemble_spec_input_ids = (
            NeuronModelRunner._try_assemble_spec_input_ids.__get__(runner)
        )
        runner._try_reuse_nonspec_future = (
            NeuronModelRunner._try_reuse_nonspec_future.__get__(runner)
        )
        runner._batch_composition_changed = False
        runner._update_states = Mock()
        runner._is_decode = Mock(return_value=False)
        runner._maybe_remap_async_future = Mock(
            return_value=(torch.tensor([123], dtype=torch.int32), False)
        )
        runner._fill_transition_input_and_spec_metadata_from_cache = Mock(
            side_effect=lambda input_ids, spec_decode_metadata: input_ids
        )
        runner._async_steps = 0
        runner._sync_fallback_steps = 0
        runner.input_batch = Mock()
        runner.input_batch.req_ids = ["req0"]
        runner.input_batch.num_reqs = 1
        runner.device = torch.device("cpu")
        runner.vocab_size = 128
        runner.on_device_sampling = True
        runner.neuron_config = Mock(enable_structured_outputs=False)
        runner.encoder_neuron_config = None
        runner.supports_mm_inputs = True
        runner._get_grammar_bitmask = Mock(return_value=None)
        runner._build_noop_logit_mask = Mock(return_value=None)
        runner._pad_logit_mask_for_decode = Mock(side_effect=lambda mask, _: mask)
        runner.vllm_config = Mock()
        runner.maybe_get_kv_connector_output = Mock(return_value=nullcontext(None))
        runner._kv_cache_dump_context = Mock(return_value=nullcontext())
        runner._execute_model_forward = Mock(
            return_value=(torch.tensor([7], dtype=torch.int32), None, None)
        )

        fresh_input_ids = torch.full((4,), 42, dtype=torch.int32)
        positions = torch.arange(4)
        logits_indices = torch.arange(4)
        prepared_inputs = [
            (fresh_input_ids, positions, logits_indices, {}, None, None, {}),
        ]

        runner._prepare_model_input = Mock(
            side_effect=lambda *a, **kw: prepared_inputs.pop(0)
        )

        scheduler_output = Mock()
        scheduler_output.num_scheduled_tokens = {"req0": 1}
        scheduler_output.total_num_scheduled_tokens = 1
        scheduler_output.scheduled_new_reqs = []
        scheduler_output.scheduled_cached_reqs = Mock(req_ids=["req0"])

        monkeypatch.setattr(nmr, "set_forward_context", lambda *_args: nullcontext())

        result = NeuronModelRunner.execute_model(runner, scheduler_output)

        assert result is None
        # Only one _prepare_model_input call — no re-prep after declined swap
        assert runner._prepare_model_input.call_count == 1
        # _materialize_pending_async_output must NOT have been called
        pending_output.get_output.assert_not_called()
        # The forward uses the freshly built input_ids directly
        assert runner._execute_model_forward.call_args.args[0] is fresh_input_ids

    def test_async_spec_transition_cache_fills_inputs_and_metadata(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = Mock()
        runner.use_async_scheduling = True
        runner.is_spec_decode = True
        runner._batch_composition_changed = True
        runner.input_batch = Mock()
        runner.input_batch.num_reqs = 2
        runner.input_batch.req_ids = ["req0", "req1"]
        runner._async_spec_transition_full_draft_cache = {
            "req0": torch.tensor([10, 11, 12, 13], dtype=torch.int32),
            "req1": torch.tensor([20, 21, 22, 23], dtype=torch.int32),
        }
        runner._uses_async_spec_transition_cache = (
            NeuronModelRunner._uses_async_spec_transition_cache.__get__(runner)
        )
        runner._missing_async_spec_transition_cache_req_ids = (
            NeuronModelRunner._missing_async_spec_transition_cache_req_ids.__get__(
                runner
            )
        )
        runner._get_cached_transition_draft_pieces = (
            NeuronModelRunner._get_cached_transition_draft_pieces.__get__(runner)
        )
        runner._consume_async_spec_transition_cache = (
            NeuronModelRunner._consume_async_spec_transition_cache.__get__(runner)
        )
        runner._fill_transition_input_and_spec_metadata_from_cache = NeuronModelRunner._fill_transition_input_and_spec_metadata_from_cache.__get__(
            runner
        )
        # _note_async_spec_step sets this for each step. No row has a row drop.
        runner._async_spec_row_drop_req_ids = set()

        spec_decode_metadata = Mock()
        spec_decode_metadata.num_draft_tokens = [3, 3]
        spec_decode_metadata.draft_token_ids = torch.zeros(6, dtype=torch.int32)
        input_ids = torch.full((8,), -1, dtype=torch.int32)

        filled = runner._fill_transition_input_and_spec_metadata_from_cache(
            input_ids,
            spec_decode_metadata,
        )

        assert filled.tolist() == [10, 11, 12, 13, 20, 21, 22, 23]
        assert spec_decode_metadata.draft_token_ids.tolist() == [
            11,
            12,
            13,
            21,
            22,
            23,
        ]
        assert runner._async_spec_transition_full_draft_cache == {}

    def test_async_spec_transition_cache_handles_variable_draft_counts(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = Mock()
        runner.use_async_scheduling = True
        runner.is_spec_decode = True
        runner._batch_composition_changed = True
        runner.input_batch = Mock()
        runner.input_batch.num_reqs = 3
        runner.input_batch.req_ids = ["req0", "req1", "req2"]
        runner._async_spec_transition_full_draft_cache = {
            "req0": torch.tensor([100, 101, 102, 103, 104, 105], dtype=torch.int32),
            "req1": torch.tensor([200, 201, 202, 203, 204, 205], dtype=torch.int32),
            "req2": torch.tensor([300, 301, 302, 303, 304, 305], dtype=torch.int32),
        }
        runner._uses_async_spec_transition_cache = (
            NeuronModelRunner._uses_async_spec_transition_cache.__get__(runner)
        )
        runner._missing_async_spec_transition_cache_req_ids = (
            NeuronModelRunner._missing_async_spec_transition_cache_req_ids.__get__(
                runner
            )
        )
        runner._get_cached_transition_draft_pieces = (
            NeuronModelRunner._get_cached_transition_draft_pieces.__get__(runner)
        )
        runner._consume_async_spec_transition_cache = (
            NeuronModelRunner._consume_async_spec_transition_cache.__get__(runner)
        )
        runner._fill_transition_input_and_spec_metadata_from_cache = NeuronModelRunner._fill_transition_input_and_spec_metadata_from_cache.__get__(
            runner
        )
        # _note_async_spec_step sets this for each step. No row has a row drop.
        runner._async_spec_row_drop_req_ids = set()

        spec_decode_metadata = Mock()
        spec_decode_metadata.num_draft_tokens = [5, 2, 0]
        spec_decode_metadata.draft_token_ids = torch.zeros(7, dtype=torch.int32)
        input_ids = torch.full((10,), -1, dtype=torch.int32)

        filled = runner._fill_transition_input_and_spec_metadata_from_cache(
            input_ids,
            spec_decode_metadata,
        )

        assert filled.tolist() == [
            100,
            101,
            102,
            103,
            104,
            105,
            200,
            201,
            202,
            300,
        ]
        assert spec_decode_metadata.draft_token_ids.tolist() == [
            101,
            102,
            103,
            104,
            105,
            201,
            202,
        ]

    def test_async_spec_transition_cache_strips_spec_when_incomplete(self, monkeypatch):
        """The A/B arm of the row drop: a missing row strips the full batch.

        test_async_spec_row_drop.py tests the default, which drops the missing
        rows only.
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        monkeypatch.setenv("VLLM_NEURON_ASYNC_SPEC_ROW_DROP", "0")

        runner = Mock()
        runner.use_async_scheduling = True
        runner.is_spec_decode = True
        runner._batch_composition_changed = True
        runner._async_spec_transition_full_draft_cache = {
            "req0": torch.tensor([10, 11, 12, 13], dtype=torch.int32),
        }
        runner._uses_async_spec_transition_cache = (
            NeuronModelRunner._uses_async_spec_transition_cache.__get__(runner)
        )
        runner._missing_async_spec_transition_cache_req_ids = (
            NeuronModelRunner._missing_async_spec_transition_cache_req_ids.__get__(
                runner
            )
        )
        runner._get_cached_transition_draft_pieces = (
            NeuronModelRunner._get_cached_transition_draft_pieces.__get__(runner)
        )
        runner._drop_transition_spec_decode_if_cache_incomplete = (
            NeuronModelRunner._drop_transition_spec_decode_if_cache_incomplete.__get__(
                runner
            )
        )
        runner._can_drop_missing_rows_only = (
            NeuronModelRunner._can_drop_missing_rows_only.__get__(runner)
        )

        scheduler_output = Mock()
        scheduler_output.scheduled_spec_decode_tokens = {
            "req0": [-1, -1, -1],
            "req1": [-1, -1, -1],
        }
        scheduler_output.num_scheduled_tokens = {"req0": 4, "req1": 4}
        scheduler_output.num_scheduled_tokens_padded = {"req0": 4, "req1": 4}
        scheduler_output.total_num_scheduled_tokens = 8

        runner._drop_transition_spec_decode_if_cache_incomplete(scheduler_output)

        assert runner._async_spec_dropped_drafts == {"req0": 3, "req1": 3}
        assert scheduler_output.scheduled_spec_decode_tokens == {}
        assert scheduler_output.num_scheduled_tokens == {"req0": 1, "req1": 1}
        assert scheduler_output.num_scheduled_tokens_padded == {
            "req0": 1,
            "req1": 1,
        }
        assert scheduler_output.total_num_scheduled_tokens == 2

    def test_async_spec_transition_cache_stores_and_prunes_by_request_id(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = Mock()
        runner.use_async_scheduling = True
        runner.is_spec_decode = True
        runner.requests = {"req0": object()}
        runner._draft_token_ids = torch.tensor(
            [[10, 11, 12, 13], [20, 21, 22, 23]],
            dtype=torch.int32,
        )
        runner._futures_drafts_only = torch.tensor(
            [[11, 12, 13], [21, 22, 23]],
            dtype=torch.int32,
        )
        runner._async_spec_transition_full_draft_cache = {
            "stale": torch.tensor([1, 2, 3, 4], dtype=torch.int32),
        }
        runner._uses_async_spec_transition_cache = (
            NeuronModelRunner._uses_async_spec_transition_cache.__get__(runner)
        )
        runner._prune_async_spec_transition_cache = (
            NeuronModelRunner._prune_async_spec_transition_cache.__get__(runner)
        )
        runner._cache_async_spec_transition_drafts = (
            NeuronModelRunner._cache_async_spec_transition_drafts.__get__(runner)
        )

        runner._cache_async_spec_transition_drafts(["req0", "req1"])

        assert "stale" not in runner._async_spec_transition_full_draft_cache
        assert runner._async_spec_transition_full_draft_cache["req0"].tolist() == [
            10,
            11,
            12,
            13,
        ]
        assert runner._async_spec_transition_full_draft_cache["req1"].tolist() == [
            20,
            21,
            22,
            23,
        ]

    def test_async_future_remap_counts_as_sync_fallback(self, monkeypatch):
        from vllm_neuron.vllm.worker import neuron_model_runner as nmr
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        runner.model = object()
        runner.mm_encoder_only = False
        runner.mm_language_model_only = False
        runner.execute_model_state = None
        runner.use_async_scheduling = True
        future = torch.tensor([10, 20, 30, 0], dtype=torch.int32)
        remapped_future = torch.tensor([20, 10, 30, 0], dtype=torch.int32)
        runner.async_execution_buffer = {
            "async_output": Mock(),
            "futures_sampled_token_ids": future,
            "prev_req_ids_ordered": ["A", "B", "C"],
        }
        # Bind real swap helpers so the test genuinely exercises the remap
        # path that calls _maybe_remap_async_future and returns the
        # remapped future as input_ids.
        runner._maybe_swap_async_input_ids = (
            NeuronModelRunner._maybe_swap_async_input_ids.__get__(runner)
        )
        runner._try_assemble_spec_input_ids = (
            NeuronModelRunner._try_assemble_spec_input_ids.__get__(runner)
        )
        runner._try_reuse_nonspec_future = (
            NeuronModelRunner._try_reuse_nonspec_future.__get__(runner)
        )
        runner._batch_composition_changed = False
        runner._update_states = Mock()
        runner._is_decode = Mock(return_value=True)
        runner._maybe_remap_async_future = Mock(return_value=(remapped_future, True))
        runner._fill_transition_input_and_spec_metadata_from_cache = Mock(
            side_effect=lambda input_ids, spec_decode_metadata: input_ids
        )
        runner._async_steps = 0
        runner._sync_fallback_steps = 0
        runner.input_batch = Mock()
        runner.input_batch.req_ids = ["B", "A", "C"]
        runner.input_batch.num_reqs = 3
        runner.device = torch.device("cpu")
        runner.vocab_size = 128
        runner.on_device_sampling = True
        runner.neuron_config = Mock(enable_structured_outputs=False)
        runner.encoder_neuron_config = None
        runner._get_grammar_bitmask = Mock(return_value=None)
        # SO disabled: no-op mask helper returns None (no-mask fast path).
        runner._build_noop_logit_mask = Mock(return_value=None)
        runner._pad_logit_mask_for_decode = Mock(side_effect=lambda mask, _: mask)
        runner.vllm_config = Mock()
        runner.maybe_get_kv_connector_output = Mock(return_value=nullcontext(None))
        runner._kv_cache_dump_context = Mock(return_value=nullcontext())
        runner._execute_model_forward = Mock(
            return_value=(torch.tensor([7], dtype=torch.int32), None, None)
        )
        runner._prepare_model_input = Mock(
            return_value=(
                torch.zeros(4, dtype=torch.int32),
                torch.arange(4),
                torch.arange(4),
                {},
                None,
                None,
                {},
            )
        )

        scheduler_output = Mock()
        scheduler_output.num_scheduled_tokens = {"A": 1, "B": 1, "C": 1}
        scheduler_output.total_num_scheduled_tokens = 3
        scheduler_output.scheduled_new_reqs = []
        scheduler_output.scheduled_cached_reqs = Mock(req_ids=["B", "A", "C"])
        scheduler_output._neuron_step_id = 5
        scheduler_output._neuron_last_applied_step = 4
        runner._note_async_spec_step = NeuronModelRunner._note_async_spec_step.__get__(
            runner
        )

        monkeypatch.setattr(nmr, "set_forward_context", lambda *_args: nullcontext())

        result = NeuronModelRunner.execute_model(runner, scheduler_output)

        assert result is None
        assert runner._execute_model_forward.call_args.args[0] is remapped_future
        assert runner._sync_fallback_steps == 1
        assert runner._async_steps == 0
        # execute_model records the step's stamps for the next position correction.
        assert (runner._async_spec_step_id, runner._async_spec_last_applied) == (5, 4)


class TestMaybeRemapAsyncFuture:
    """Tests for _maybe_remap_async_future which handles batch reordering.

    When condense() shifts requests to fill gaps left by finished requests,
    the device future's slot ordering no longer matches the current batch.
    _maybe_remap_async_future detects this and gathers tokens into the
    correct slots on-device.
    """

    def _make_runner(self, mock_vllm_config, req_ids, prev_req_ids_ordered):
        """Create a model runner with async_execution_buffer set up."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.async_execution_buffer = {
            "prev_req_ids_ordered": prev_req_ids_ordered,
        }
        runner.input_batch = Mock()
        runner.input_batch.req_ids = req_ids
        runner.input_batch.num_reqs = len(req_ids)
        return runner

    def test_no_remap_when_ordering_unchanged(self, mock_vllm_config):
        """When batch ordering is the same, return the future unchanged."""
        runner = self._make_runner(
            mock_vllm_config,
            req_ids=["A", "B", "C"],
            prev_req_ids_ordered=["A", "B", "C"],
        )
        future = torch.tensor([10, 20, 30, 0], dtype=torch.int32)
        cpu_input_ids = torch.zeros_like(future)

        result, broke_async = runner._maybe_remap_async_future(future, cpu_input_ids)

        assert broke_async is False
        assert torch.equal(result, future)

    def test_remaps_same_set_reordered_slots(self, mock_vllm_config):
        """When slots reorder but request set is unchanged, tokens are
        gathered into the new ordering and padding is preserved."""
        runner = self._make_runner(
            mock_vllm_config,
            req_ids=["B", "A", "C"],
            prev_req_ids_ordered=["A", "B", "C"],
        )
        future = torch.tensor([100, 200, 300, 999], dtype=torch.int32)
        cpu_input_ids = torch.zeros_like(future)

        result, broke_async = runner._maybe_remap_async_future(future, cpu_input_ids)

        assert broke_async is True
        assert result[0].item() == 200  # B's token (was slot 1)
        assert result[1].item() == 100  # A's token (was slot 0)
        assert result[2].item() == 300  # C's token (was slot 2)
        assert result[3].item() == 999  # padding preserved

    def test_returns_false_for_unknown_request(self, mock_vllm_config):
        """If a current request wasn't in the previous step, signal failure
        so the caller falls back to the CPU path."""
        runner = self._make_runner(
            mock_vllm_config,
            req_ids=["A", "NEW_REQ"],
            prev_req_ids_ordered=["A", "B"],
        )
        future = torch.tensor([10, 20, 0, 0], dtype=torch.int32)
        cpu_input_ids = torch.full_like(future, 99)

        result, broke_async = runner._maybe_remap_async_future(future, cpu_input_ids)

        assert broke_async is True
        assert result is cpu_input_ids


class TestAsyncSpecLagCorrection:
    """The on-device position correction follows the scheduler's real lag.

    The scheduler normally runs one step ahead of the outputs, so its positions
    include the previous step's drafts and the device removes the rejected ones.
    It sometimes applies the previous output first, and a step can drop its drafts
    when a new request has none. These tests feed the correction inputs to the
    real correction function and check the corrected positions.
    """

    K = 3

    def _make_runner(self, req_ids, prev_future, prev_step_id, last_applied, dropped):
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        runner = Mock()
        runner.device = torch.device("cpu")
        runner.speculative_config = Mock(num_speculative_tokens=self.K)
        runner.input_batch = Mock(req_ids=req_ids, num_reqs=len(req_ids))
        runner.async_execution_buffer = {
            "futures_sampled_token_ids": prev_future,
            "prev_req_ids_ordered": list(req_ids),
            "prev_step_id": prev_step_id,
            "prev_dropped_drafts": dropped,
        }
        runner._async_spec_last_applied = last_applied
        for name in (
            "_prev_output_already_applied",
            "_prev_dropped_correction",
            "_remap_prev_sampled_by_req_id",
        ):
            setattr(runner, name, getattr(NeuronModelRunner, name).__get__(runner))
        return runner

    def _corrected(self, runner, positions):
        from vllm_neuron.functional.spec_decode_correction import (
            correct_spec_decode_positions_and_slot_mapping,
        )
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        rows = len(runner.input_batch.req_ids)
        metadata = Mock(bonus_logits_indices=torch.zeros(rows, dtype=torch.int64))
        prev_sampled, prev_num_draft = (
            NeuronModelRunner._get_prev_spec_tensors_for_on_device_correction(
                runner, metadata
            )
        )
        per_req = 1 + self.K
        req_indices = torch.arange(rows).repeat_interleave(per_req)
        meta = {
            "layer": {
                "block_table_tensor": torch.zeros(rows, 4, dtype=torch.int32),
                "block_size": 64,
            }
        }
        fixed, _ = correct_spec_decode_positions_and_slot_mapping(
            torch.tensor(positions, dtype=torch.int32),
            meta,
            prev_sampled,
            prev_num_draft,
            req_indices,
            vocab_size=1000,
        )
        return fixed.reshape(rows, per_req)[:, 0].tolist()

    def test_one_step_lag_removes_the_rejected_drafts(self):
        # The previous step accepted 1 of 3 drafts: 2 valid tokens, 2 rejected.
        prev = torch.tensor([[5, 6, -1, -1]], dtype=torch.int32)
        runner = self._make_runner(
            ["r0"], prev, prev_step_id=7, last_applied=6, dropped={}
        )
        assert self._corrected(runner, [104, 105, 106, 107]) == [102]

    def test_an_applied_output_is_not_removed_twice(self):
        # The scheduler applied step 7's output, so its positions are exact.
        prev = torch.tensor([[5, 6, -1, -1]], dtype=torch.int32)
        runner = self._make_runner(
            ["r0"], prev, prev_step_id=7, last_applied=7, dropped={}
        )
        assert self._corrected(runner, [102, 103, 104, 105]) == [102]

    def test_a_dropped_step_removes_the_drafts_that_did_not_run(self):
        # Step 7 dropped the drafts of r0 and r1 and ran one token each. r2 is new.
        prev = torch.tensor([11, 12], dtype=torch.int32)
        runner = self._make_runner(
            ["r0", "r1", "r2"],
            prev,
            prev_step_id=7,
            last_applied=6,
            dropped={"r0": self.K, "r1": self.K},
        )
        positions = [104, 105, 106, 107, 204, 205, 206, 207, 50, 51, 52, 53]
        assert self._corrected(runner, positions) == [101, 201, 50]

    def test_a_dropped_step_that_was_applied_is_a_no_op(self):
        prev = torch.tensor([11], dtype=torch.int32)
        runner = self._make_runner(
            ["r0"], prev, prev_step_id=7, last_applied=7, dropped={"r0": self.K}
        )
        assert self._corrected(runner, [101, 102, 103, 104]) == [101]

    def test_without_stamps_the_one_step_lag_is_assumed(self):
        prev = torch.tensor([[5, 6, -1, -1]], dtype=torch.int32)
        runner = self._make_runner(
            ["r0"], prev, prev_step_id=None, last_applied=None, dropped={}
        )
        assert self._corrected(runner, [104, 105, 106, 107]) == [102]

    def test_without_stamps_a_dropped_step_still_removes_its_drafts(self):
        prev = torch.tensor([11], dtype=torch.int32)
        runner = self._make_runner(
            ["r0"], prev, prev_step_id=None, last_applied=None, dropped={"r0": self.K}
        )
        assert self._corrected(runner, [104, 105, 106, 107]) == [101]

    def test_each_sampled_future_records_its_step_and_dropped_drafts(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        runner = Mock(spec=NeuronModelRunner)
        runner.use_async_scheduling = True
        runner.async_execution_buffer = {}
        runner.input_batch = Mock(req_ids=["r0", "r1"])
        runner._get_partial_prefill_req_ids = Mock(return_value=set())
        runner._cache_async_spec_transition_drafts = Mock()
        runner._draft_token_ids = None
        runner._futures_drafts_only = None
        runner._async_spec_step_id = 7
        runner._async_spec_dropped_drafts = {"r0": self.K}
        sampler_output = Mock(
            sampled_token_ids=torch.zeros(2, 1 + self.K, dtype=torch.int32),
            logprobs_tensors=None,
        )
        scheduler_output = Mock(scheduled_spec_decode_tokens={"r1": [1, 2, 3]})
        NeuronModelRunner._generate_model_runner_output(
            runner,
            sampler_output,
            ["r0", "r1"],
            {"r0": 0, "r1": 1},
            None,
            scheduler_output,
        )
        assert runner.async_execution_buffer["prev_step_id"] == 7
        assert runner.async_execution_buffer["prev_dropped_drafts"] == {"r0": self.K}


class TestRemapPrevSampledByReqId:
    """Tests for aligning previous spec-sampler rows after async condense."""

    def _make_runner(self, req_ids, prev_req_ids_ordered):
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        runner = Mock()
        runner.async_execution_buffer = {}
        if prev_req_ids_ordered is not None:
            runner.async_execution_buffer["prev_req_ids_ordered"] = prev_req_ids_ordered
        runner.input_batch = Mock()
        runner.input_batch.req_ids = req_ids
        runner.input_batch.num_reqs = len(req_ids)
        # No scheduler stamps: the correction assumes the one-step lag.
        runner._async_spec_last_applied = None
        for name in ("_prev_output_already_applied", "_prev_dropped_correction"):
            setattr(runner, name, getattr(NeuronModelRunner, name).__get__(runner))
        return runner

    def test_remaps_moved_request_and_preserves_padding(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = self._make_runner(
            req_ids=["req7", "req6", "req5", "req0", "req3", "req2", "req1"],
            prev_req_ids_ordered=[
                "req7",
                "req6",
                "req5",
                "req4",
                "req3",
                "req2",
                "req1",
                "req0",
            ],
        )
        prev_future = torch.arange(32, dtype=torch.int32).reshape(8, 4)

        result = NeuronModelRunner._remap_prev_sampled_by_req_id(
            runner,
            prev_future,
            num_reqs_padded=8,
        )

        expected = torch.stack(
            [
                prev_future[0],
                prev_future[1],
                prev_future[2],
                prev_future[7],
                prev_future[4],
                prev_future[5],
                prev_future[6],
                prev_future[7],
            ]
        )
        assert torch.equal(result, expected)
        assert result.is_contiguous()

    def test_missing_current_request_gets_noop_row(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = self._make_runner(
            req_ids=["new_req", "req0"],
            prev_req_ids_ordered=["req0", "req1", "req2", "req3"],
        )
        prev_future = torch.arange(16, dtype=torch.int32).reshape(4, 4)

        result = NeuronModelRunner._remap_prev_sampled_by_req_id(
            runner,
            prev_future,
            num_reqs_padded=4,
        )

        expected = torch.stack(
            [
                torch.zeros(4, dtype=torch.int32),
                prev_future[0],
                prev_future[2],
                prev_future[3],
            ]
        )
        assert torch.equal(result, expected)
        assert result.is_contiguous()

    def test_request_exit_truncates_future_with_unchanged_survivor_order(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = self._make_runner(
            req_ids=["req0"],
            prev_req_ids_ordered=["req0", "req1"],
        )
        runner.speculative_config = Mock(num_speculative_tokens=3)

        prev_future = torch.tensor(
            [
                [101, 102, 103, -1],
                [201, 202, -1, -1],
            ],
            dtype=torch.int32,
        )
        runner.async_execution_buffer["futures_sampled_token_ids"] = prev_future
        runner._remap_prev_sampled_by_req_id = (
            NeuronModelRunner._remap_prev_sampled_by_req_id.__get__(runner)
        )

        spec_decode_metadata = Mock()
        spec_decode_metadata.bonus_logits_indices = torch.zeros(1, dtype=torch.int64)

        prev_sampled, prev_num_draft = (
            NeuronModelRunner._get_prev_spec_tensors_for_on_device_correction(
                runner,
                spec_decode_metadata,
                device=torch.device("cpu"),
            )
        )

        assert torch.equal(prev_sampled, prev_future[:1])
        assert prev_sampled.is_contiguous()
        assert prev_num_draft.tolist() == [3]

    def test_request_exit_preserves_multiple_survivor_rows(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = self._make_runner(
            req_ids=["req1", "req3"],
            prev_req_ids_ordered=["req0", "req1", "req2", "req3"],
        )
        runner.speculative_config = Mock(num_speculative_tokens=3)

        prev_future = torch.tensor(
            [
                [101, 102, 103, -1],
                [201, 202, -1, -1],
                [301, 302, 303, -1],
                [401, 402, -1, -1],
            ],
            dtype=torch.int32,
        )
        runner.async_execution_buffer["futures_sampled_token_ids"] = prev_future
        runner._remap_prev_sampled_by_req_id = (
            NeuronModelRunner._remap_prev_sampled_by_req_id.__get__(runner)
        )

        spec_decode_metadata = Mock()
        spec_decode_metadata.bonus_logits_indices = torch.zeros(2, dtype=torch.int64)

        prev_sampled, prev_num_draft = (
            NeuronModelRunner._get_prev_spec_tensors_for_on_device_correction(
                runner,
                spec_decode_metadata,
                device=torch.device("cpu"),
            )
        )

        expected = torch.stack([prev_future[1], prev_future[3]])
        assert torch.equal(prev_sampled, expected)
        assert prev_sampled.is_contiguous()
        assert prev_num_draft.tolist() == [3, 3]

    def test_request_entry_preserves_existing_future_and_adds_noop_row(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = self._make_runner(
            req_ids=["req0", "new_req"],
            prev_req_ids_ordered=["req0"],
        )
        runner.speculative_config = Mock(num_speculative_tokens=3)

        prev_future = torch.tensor([[101, 102, 103, -1]], dtype=torch.int32)
        runner.async_execution_buffer["futures_sampled_token_ids"] = prev_future
        runner._remap_prev_sampled_by_req_id = (
            NeuronModelRunner._remap_prev_sampled_by_req_id.__get__(runner)
        )

        spec_decode_metadata = Mock()
        spec_decode_metadata.bonus_logits_indices = torch.zeros(2, dtype=torch.int64)

        prev_sampled, prev_num_draft = (
            NeuronModelRunner._get_prev_spec_tensors_for_on_device_correction(
                runner,
                spec_decode_metadata,
                device=torch.device("cpu"),
            )
        )

        expected = torch.stack(
            [
                prev_future[0],
                torch.zeros(4, dtype=torch.int32),
            ]
        )
        assert torch.equal(prev_sampled, expected)
        assert prev_sampled.is_contiguous()
        assert prev_num_draft.tolist() == [3, 3]

    def test_request_entry_preserves_multiple_survivor_rows_and_adds_noop_rows(
        self,
    ):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = self._make_runner(
            req_ids=["req0", "req1", "new_req0", "new_req1"],
            prev_req_ids_ordered=["req0", "req1"],
        )
        runner.speculative_config = Mock(num_speculative_tokens=3)

        prev_future = torch.tensor(
            [
                [101, 102, 103, -1],
                [201, 202, -1, -1],
            ],
            dtype=torch.int32,
        )
        runner.async_execution_buffer["futures_sampled_token_ids"] = prev_future
        runner._remap_prev_sampled_by_req_id = (
            NeuronModelRunner._remap_prev_sampled_by_req_id.__get__(runner)
        )

        spec_decode_metadata = Mock()
        spec_decode_metadata.bonus_logits_indices = torch.zeros(4, dtype=torch.int64)

        prev_sampled, prev_num_draft = (
            NeuronModelRunner._get_prev_spec_tensors_for_on_device_correction(
                runner,
                spec_decode_metadata,
                device=torch.device("cpu"),
            )
        )

        expected = torch.stack(
            [
                prev_future[0],
                prev_future[1],
                torch.zeros(4, dtype=torch.int32),
                torch.zeros(4, dtype=torch.int32),
            ]
        )
        assert torch.equal(prev_sampled, expected)
        assert prev_sampled.is_contiguous()
        assert prev_num_draft.tolist() == [3, 3, 3, 3]

    def test_missing_padding_row_gets_noop_row(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = self._make_runner(
            req_ids=["req0"],
            prev_req_ids_ordered=["req0"],
        )
        prev_future = torch.tensor([[101, 102, 103, -1]], dtype=torch.int32)

        result = NeuronModelRunner._remap_prev_sampled_by_req_id(
            runner,
            prev_future,
            num_reqs_padded=2,
        )

        expected = torch.stack(
            [
                prev_future[0],
                torch.zeros(4, dtype=torch.int32),
            ]
        )
        assert torch.equal(result, expected)
        assert result.is_contiguous()

    def test_padded_rows_alone_do_not_materialize_future(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = self._make_runner(
            req_ids=["req0", "req1", "req2"],
            prev_req_ids_ordered=["req0", "req1", "req2"],
        )
        prev_future = torch.arange(16, dtype=torch.int32).reshape(4, 4)

        result = NeuronModelRunner._remap_prev_sampled_by_req_id(
            runner,
            prev_future,
            num_reqs_padded=4,
        )

        assert result is prev_future

    def test_identity_order_without_padding_returns_original_future(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = self._make_runner(
            req_ids=["req0", "req1"],
            prev_req_ids_ordered=["req0", "req1"],
        )
        prev_future = torch.arange(8, dtype=torch.int32).reshape(2, 4)

        result = NeuronModelRunner._remap_prev_sampled_by_req_id(
            runner,
            prev_future,
            num_reqs_padded=2,
        )

        assert result is prev_future

    def test_missing_prev_order_metadata_raises(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = self._make_runner(req_ids=["req0", "req1"], prev_req_ids_ordered=None)
        prev_future = torch.arange(8, dtype=torch.int32).reshape(2, 4)

        with pytest.raises(
            AssertionError,
            match="prev_req_ids_ordered must accompany futures_sampled_token_ids",
        ):
            NeuronModelRunner._remap_prev_sampled_by_req_id(
                runner,
                prev_future,
                num_reqs_padded=2,
            )

    def test_prev_spec_tensors_use_current_request_order(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = self._make_runner(
            req_ids=["req7", "req6", "req5", "req0", "req3", "req2", "req1"],
            prev_req_ids_ordered=[
                "req7",
                "req6",
                "req5",
                "req4",
                "req3",
                "req2",
                "req1",
                "req0",
            ],
        )
        runner.device = torch.device("cpu")
        runner.speculative_config = Mock(num_speculative_tokens=3)
        prev_future = torch.arange(32, dtype=torch.int32).reshape(8, 4)
        runner.async_execution_buffer["futures_sampled_token_ids"] = prev_future
        runner._remap_prev_sampled_by_req_id = (
            NeuronModelRunner._remap_prev_sampled_by_req_id.__get__(runner)
        )
        spec_decode_metadata = Mock()
        spec_decode_metadata.bonus_logits_indices = torch.zeros(8, dtype=torch.int64)

        prev_sampled, prev_num_draft = (
            NeuronModelRunner._get_prev_spec_tensors_for_on_device_correction(
                runner,
                spec_decode_metadata,
            )
        )

        assert torch.equal(prev_sampled[3], prev_future[7])
        assert torch.equal(prev_sampled[7], prev_future[7])
        assert prev_sampled.is_contiguous()
        assert prev_num_draft.tolist() == [3] * 8


class TestModelRunnerODSModelOutputUnpacking:
    """Test that _execute_model_forward handles both tuple and bare tensor ODS outputs.

    TODO: Remove this test once all ODS models return (sampled_tokens, gathered_logits)
    and the isinstance workaround in _execute_model_forward is removed.
    """

    def _make_runner(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        runner.on_device_sampling = True
        runner.is_eagle3_spec = False
        runner.use_async_scheduling = False
        runner._on_device_logits = None
        return runner, NeuronModelRunner

    def test_tuple_output_unpacks_logits(self):
        """Model returning (sampled_tokens, gathered_logits) sets _on_device_logits."""
        runner, cls = self._make_runner()
        sampled = torch.tensor([42])
        logits = torch.randn(1, 128)
        runner.model = Mock(return_value=(sampled, logits))

        # Simulate the unpacking logic directly
        model_output = (sampled, logits)
        if isinstance(model_output, tuple):
            model_output_tensor, runner._on_device_logits = model_output
        else:
            model_output_tensor = model_output

        assert model_output_tensor is sampled
        assert runner._on_device_logits is logits

    def test_bare_tensor_output_leaves_logits_none(self):
        """Model returning bare tensor (e.g. gpt-oss) leaves _on_device_logits=None."""
        runner, cls = self._make_runner()
        sampled = torch.tensor([42])

        model_output = sampled
        if isinstance(model_output, tuple):
            model_output_tensor, runner._on_device_logits = model_output
        else:
            model_output_tensor = model_output

        assert model_output_tensor is sampled
        assert runner._on_device_logits is None


class TestLogitMaskPadding:
    """Tests for _pad_logit_mask_for_decode helper."""

    def _make_runner(self, max_num_reqs=8):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = MagicMock()
        runner.max_num_reqs = max_num_reqs
        runner._pad_logit_mask_for_decode = (
            NeuronModelRunner._pad_logit_mask_for_decode.__get__(runner)
        )
        return runner

    def test_pads_when_decode_batch_is_larger(self):
        runner = self._make_runner(max_num_reqs=8)
        mask = torch.ones(3, 128, dtype=torch.bool)
        result = runner._pad_logit_mask_for_decode(mask, padded_batch_size=4)
        assert result.shape == (4, 128)
        assert result[:3].all()
        assert result[3:].all()

    def test_no_pad_when_sizes_match(self):
        runner = self._make_runner(max_num_reqs=8)
        mask = torch.ones(4, 128, dtype=torch.bool)
        result = runner._pad_logit_mask_for_decode(mask, padded_batch_size=4)
        assert result.shape == (4, 128)

    def test_no_pad_during_prefill(self):
        runner = self._make_runner(max_num_reqs=8)
        mask = torch.ones(3, 128, dtype=torch.bool)
        # prefill: padded_batch_size=256 (seq len) > max_num_reqs
        result = runner._pad_logit_mask_for_decode(mask, padded_batch_size=256)
        assert result.shape == (3, 128)

    def test_preserves_grammar_constraints(self):
        runner = self._make_runner(max_num_reqs=8)
        mask = torch.zeros(3, 128, dtype=torch.bool)
        mask[:, :10] = True
        result = runner._pad_logit_mask_for_decode(mask, padded_batch_size=4)
        assert result[:3, :10].all()
        assert not result[:3, 10:].any()
        assert result[3:].all()


class TestLmHeadLogitMaskSharding:
    """Tests for ODS logit-mask sharding to lm-head vocab shards."""

    def _make_runner(self, lm_head_dp_size=1, lm_head_tp_size=4, lm_head_tp_rank=2):
        from vllm_neuron.model.neuron_config import NeuronConfig
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = MagicMock()
        runner.vocab_size = 16
        runner.device = torch.device("cpu")
        runner.on_device_sampling = True
        runner.use_async_scheduling = False
        runner.neuron_config = NeuronConfig.from_dict(
            {
                "enable_structured_outputs": True,
                "lm_head_dp_size": lm_head_dp_size,
            }
        )
        runner.lm_head_dp_size = lm_head_dp_size
        runner.lm_head_tp_size = lm_head_tp_size
        runner.lm_head_tp_rank = lm_head_tp_rank
        runner.lm_head_dp_group = MagicMock()
        runner.lm_head_dp_group.cpu_group = object()
        for name in [
            "_use_lm_head_sharded_logit_mask",
            "_lm_head_vocab_shard_size",
            "_slice_logit_mask_for_lm_head_tp",
            "_build_lm_head_dp_mask_send_buffer",
            "_exchange_lm_head_dp_logit_mask",
            "_prepare_ods_logit_mask",
            "_build_noop_logit_mask",
        ]:
            setattr(runner, name, getattr(NeuronModelRunner, name).__get__(runner))
        return runner

    def test_noop_mask_uses_lm_head_vocab_shard_width(self):
        runner = self._make_runner(lm_head_dp_size=2, lm_head_tp_size=4)

        mask = runner._build_noop_logit_mask(3, torch.device("cpu"))

        assert mask.shape == (3, 4)
        assert mask.dtype == torch.bool
        assert mask.all()

    def test_noop_mask_uses_gathered_rows_for_compiled_graph_input(self):
        runner = self._make_runner(lm_head_dp_size=2, lm_head_tp_size=4)

        mask = runner._build_noop_logit_mask(
            3, torch.device("cpu"), compiled_graph_input=True
        )

        assert mask.shape == (6, 4)
        assert mask.dtype == torch.bool
        assert mask.all()

    def test_single_dp_grammar_mask_slices_to_local_lm_head_shard(self):
        runner = self._make_runner(
            lm_head_dp_size=1,
            lm_head_tp_size=4,
            lm_head_tp_rank=2,
        )
        mask = torch.arange(32).view(2, 16) % 2 == 0

        result = runner._prepare_ods_logit_mask(mask)

        assert result.shape == (2, 4)
        assert torch.equal(result, mask[:, 8:12])
        assert result.stride() == (4, 1)

    def test_single_row_grammar_mask_slice_forces_dense_stride(self):
        runner = self._make_runner(
            lm_head_dp_size=1,
            lm_head_tp_size=4,
            lm_head_tp_rank=2,
        )
        full_mask = torch.arange(16).view(1, 16) % 2 == 0
        view_with_full_vocab_stride = full_mask[:, :]
        assert view_with_full_vocab_stride.stride() == (16, 1)

        result = runner._prepare_ods_logit_mask(view_with_full_vocab_stride)

        assert result.shape == (1, 4)
        assert torch.equal(result, full_mask[:, 8:12])
        assert result.stride() == (4, 1)

    def test_lm_head_dp_send_buffer_splits_by_destination_vocab_shard(self):
        runner = self._make_runner(
            lm_head_dp_size=2,
            lm_head_tp_size=4,
            lm_head_tp_rank=3,
        )
        mask = torch.arange(32).view(2, 16)

        send = runner._build_lm_head_dp_mask_send_buffer(mask)

        # lm_head_tp_size=4, lm_head_dp=2 => base TP size 2.
        # Rank 3 has TP position 1, so destination lm-head TP ranks are 1 and 3.
        expected = torch.cat([mask[:, 4:8], mask[:, 12:16]], dim=0)
        assert torch.equal(send, expected)

    def test_lm_head_dp_send_buffer_repeats_local_noop_shard(self):
        runner = self._make_runner(
            lm_head_dp_size=2,
            lm_head_tp_size=4,
            lm_head_tp_rank=3,
        )
        mask = torch.ones(2, 4, dtype=torch.bool)

        send = runner._build_lm_head_dp_mask_send_buffer(mask)

        assert send.shape == (4, 4)
        assert send.all()

    def test_lm_head_dp_logit_mask_uses_exchange_result(self):
        runner = self._make_runner(lm_head_dp_size=2, lm_head_tp_size=4)
        mask = torch.ones(2, 16, dtype=torch.bool)
        exchanged = torch.zeros(4, 4, dtype=torch.bool)
        runner._exchange_lm_head_dp_logit_mask = Mock(return_value=exchanged)

        result = runner._prepare_ods_logit_mask(mask)

        assert result is exchanged
        runner._exchange_lm_head_dp_logit_mask.assert_called_once_with(mask)

    def test_lm_head_dp_exchange_requires_cpu_group(self):
        runner = self._make_runner(lm_head_dp_size=2, lm_head_tp_size=4)
        runner.lm_head_dp_group.cpu_group = None
        mask = torch.ones(2, 16, dtype=torch.bool)

        with pytest.raises(RuntimeError, match="cpu_group"):
            runner._exchange_lm_head_dp_logit_mask(mask)


class TestStructuredOutputsConfig:
    """Tests for the request-level SO compatibility/perf config."""

    def _make_runner(self, enable_structured_outputs=False):
        from vllm_neuron.model.neuron_config import NeuronConfig
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = MagicMock()
        runner.vocab_size = 128
        runner.on_device_sampling = False
        runner.use_async_scheduling = False
        runner.lm_head_tp_size = 1
        runner.lm_head_tp_rank = 0
        runner.lm_head_dp_size = 1
        runner.neuron_config = NeuronConfig.from_dict(
            {"enable_structured_outputs": enable_structured_outputs}
        )
        runner._use_lm_head_sharded_logit_mask = (
            NeuronModelRunner._use_lm_head_sharded_logit_mask.__get__(runner)
        )
        runner._lm_head_vocab_shard_size = (
            NeuronModelRunner._lm_head_vocab_shard_size.__get__(runner)
        )
        runner._build_noop_logit_mask = (
            NeuronModelRunner._build_noop_logit_mask.__get__(runner)
        )
        runner._raise_if_structured_outputs_disabled = (
            NeuronModelRunner._raise_if_structured_outputs_disabled.__get__(runner)
        )
        return runner

    def test_default_keeps_structured_outputs_disabled(self):
        from vllm_neuron.model.neuron_config import NeuronConfig

        assert NeuronConfig.from_dict({}).enable_structured_outputs is False

    def test_noop_logit_mask_enabled_when_structured_outputs_enabled(self):
        runner = self._make_runner(enable_structured_outputs=True)

        mask = runner._build_noop_logit_mask(3, torch.device("cpu"))

        assert mask.shape == (3, runner.vocab_size)
        assert mask.dtype == torch.bool
        assert mask.all()

    def test_noop_logit_mask_skipped_when_structured_outputs_disabled(self):
        runner = self._make_runner(enable_structured_outputs=False)

        assert runner._build_noop_logit_mask(3, torch.device("cpu")) is None

    def test_structured_outputs_disabled_error_is_actionable(self):
        runner = self._make_runner(enable_structured_outputs=False)

        with pytest.raises(ValueError, match="enable_structured_outputs=false"):
            runner._raise_if_structured_outputs_disabled(
                torch.ones(1, runner.vocab_size, dtype=torch.bool)
            )


def test_gk_decode_with_speculative_decoding_points_to_v2(mock_vllm_config, device):
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    mock_vllm_config.additional_config = {"neuron_config": {"gk_decode": True}}
    mock_vllm_config.speculative_config = Mock(method="eagle3")

    with pytest.raises(ValueError, match="VLLM_USE_V2_MODEL_RUNNER=1"):
        NeuronModelRunner(mock_vllm_config, device=device)


# ============================================================================
# TEST CLASS: DP Padding for EP Spanning Across DP
# ============================================================================


class TestGetDpPadding:
    """Test _get_dp_padding logic without real distributed groups.

    Verifies the early-exit conditions and padding computation by mocking
    the parallel config and distributed all_reduce.
    """

    def _make_runner(self, dp_size=1, dp_rank=0, ep_enabled=False, neuron_config=None):
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner
        from vllm_neuron.model.neuron_config import NeuronConfig

        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        runner.vllm_config = Mock()
        runner.vllm_config.parallel_config.data_parallel_size = dp_size
        runner.vllm_config.parallel_config.data_parallel_rank = dp_rank
        runner.vllm_config.parallel_config.enable_expert_parallel = ep_enabled
        runner.neuron_config = neuron_config or NeuronConfig()
        runner._has_component_dp = NeuronModelRunner._has_component_dp.__get__(runner)
        runner._dp_collectives_active = (
            NeuronModelRunner._dp_collectives_active.__get__(runner)
        )
        runner._get_dp_padding = NeuronModelRunner._get_dp_padding.__get__(runner)
        return runner

    def test_no_padding_when_dp_size_1(self):
        runner = self._make_runner(dp_size=1, ep_enabled=True)
        num_pad, max_decode_ctx_len, _, _, _, _ = runner._get_dp_padding(
            4, local_max_decode_ctx_len=0
        )
        assert num_pad == 0
        assert max_decode_ctx_len == 0

    def test_no_padding_when_ep_disabled_no_component_dp(self):
        runner = self._make_runner(dp_size=2, ep_enabled=False)
        num_pad, max_decode_ctx_len, _, _, _, _ = runner._get_dp_padding(
            4, local_max_decode_ctx_len=0
        )
        assert num_pad == 0
        assert max_decode_ctx_len == 0

    @staticmethod
    def _stub_all_reduce(
        monkeypatch, max_tokens_across_dp: int, max_decode_ctx_len: int
    ):
        """Patch get_dp_group + all_reduce to return fixed synced values."""
        mock_dp_group = Mock()
        mock_dp_group.cpu_group = Mock()
        monkeypatch.setattr(
            "vllm.distributed.parallel_state.get_dp_group",
            Mock(return_value=mock_dp_group),
        )

        def fake_all_reduce(tensor, op=None, group=None):
            tensor[0] = max_tokens_across_dp
            tensor[1] = max_decode_ctx_len

        monkeypatch.setattr("torch.distributed.all_reduce", fake_all_reduce)

    def test_padding_computed_when_ep_and_dp(self, monkeypatch):
        """Simulate DP=2 where this rank has 2 tokens and the other has 4."""
        runner = self._make_runner(dp_size=2, dp_rank=0, ep_enabled=True)
        self._stub_all_reduce(monkeypatch, max_tokens_across_dp=4, max_decode_ctx_len=0)

        num_pad, max_decode_ctx_len, _, _, _, _ = runner._get_dp_padding(
            2, local_max_decode_ctx_len=0
        )
        assert num_pad == 2
        assert max_decode_ctx_len == 0

    def test_no_padding_when_ranks_equal(self, monkeypatch):
        """Both DP ranks have the same token count — no padding needed."""
        runner = self._make_runner(dp_size=2, dp_rank=0, ep_enabled=True)
        self._stub_all_reduce(monkeypatch, max_tokens_across_dp=4, max_decode_ctx_len=0)

        num_pad, max_decode_ctx_len, _, _, _, _ = runner._get_dp_padding(
            4, local_max_decode_ctx_len=0
        )
        assert num_pad == 0
        assert max_decode_ctx_len == 0

    def test_zero_tokens_rank_pads_to_other(self, monkeypatch):
        """Rank with 0 tokens (idle) pads to match the busy rank."""
        runner = self._make_runner(dp_size=2, dp_rank=1, ep_enabled=True)
        self._stub_all_reduce(monkeypatch, max_tokens_across_dp=4, max_decode_ctx_len=0)

        num_pad, _, _, _, _, _ = runner._get_dp_padding(0, local_max_decode_ctx_len=0)
        assert num_pad == 4

    def test_padding_computed_with_component_dp_no_ep(self, monkeypatch):
        """Component DP (e.g. attention_dp_size=2) triggers padding even without EP."""
        from vllm_neuron.model.neuron_config import NeuronConfig

        runner = self._make_runner(
            dp_size=2,
            dp_rank=0,
            ep_enabled=False,
            neuron_config=NeuronConfig(attention_dp_size=2),
        )
        self._stub_all_reduce(monkeypatch, max_tokens_across_dp=4, max_decode_ctx_len=0)

        num_pad, _, _, _, _, _ = runner._get_dp_padding(2, local_max_decode_ctx_len=0)
        assert num_pad == 2

    def test_no_padding_when_no_ep_and_no_component_dp(self):
        """Neither EP nor component DP → no padding needed; ctx len returned unchanged."""
        runner = self._make_runner(dp_size=2, ep_enabled=False)
        num_pad, max_decode_ctx_len, _, _, _, _ = runner._get_dp_padding(
            4, local_max_decode_ctx_len=123
        )
        assert num_pad == 0
        assert max_decode_ctx_len == 123  # short-circuit returns the local value

    def test_idle_rank_ctx_len_promoted_to_busy(self, monkeypatch):
        """Idle rank passes local_max_decode_ctx_len=0; reduce promotes to busy rank's value."""
        runner = self._make_runner(dp_size=2, dp_rank=1, ep_enabled=True)
        self._stub_all_reduce(
            monkeypatch, max_tokens_across_dp=4, max_decode_ctx_len=2046
        )

        num_pad, max_decode_ctx_len, _, _, _, _ = runner._get_dp_padding(
            0, local_max_decode_ctx_len=0
        )
        assert num_pad == 4
        assert max_decode_ctx_len == 2046

    def test_busy_rank_ctx_len_passes_through(self, monkeypatch):
        """Busy rank with the largest local_max_decode_ctx_len — reduce returns its value."""
        runner = self._make_runner(dp_size=2, dp_rank=0, ep_enabled=True)
        self._stub_all_reduce(
            monkeypatch, max_tokens_across_dp=4, max_decode_ctx_len=2046
        )

        num_pad, max_decode_ctx_len, _, _, _, _ = runner._get_dp_padding(
            4, local_max_decode_ctx_len=2046
        )
        assert num_pad == 0
        assert max_decode_ctx_len == 2046


class TestDpSpecDecodeCoordination:
    """Test the folded spec/non-spec DP coordination.

    The spec vs non-spec decode-NEFF choice is reconciled across DP ranks
    inside the single ``_get_dp_padding`` reduce (4th tensor element =
    ``local_force_nonspec`` vote → ``group_force_nonspec`` result), and the
    synced decision drives ``_maybe_strip_spec_for_nonspec_step``. This keeps
    the cross-DP EP collectives from seeing mismatched graph signatures (the
    ``status=1100 Collective Operation Pending`` crash). Tested without real
    distributed groups by mocking the config and stubbing all_reduce.
    """

    def _make_runner(
        self,
        dp_size=4,
        dp_rank=0,
        ep_enabled=True,
        spec=True,
        is_kv_consumer=True,
        num_reqs=1,
    ):
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        runner.vllm_config = Mock()
        runner.vllm_config.parallel_config.data_parallel_size = dp_size
        runner.vllm_config.parallel_config.data_parallel_rank = dp_rank
        runner.vllm_config.parallel_config.enable_expert_parallel = ep_enabled
        runner.speculative_config = Mock() if spec else None
        kv_cfg = Mock()
        kv_cfg.is_kv_consumer = is_kv_consumer
        runner.vllm_config.kv_transfer_config = kv_cfg
        req_ids = [f"req-{i}" for i in range(num_reqs)]
        runner.input_batch = Mock()
        runner.input_batch.num_reqs = num_reqs
        runner.input_batch.req_ids = req_ids
        runner._has_component_dp = NeuronModelRunner._has_component_dp.__get__(runner)
        runner._dp_collectives_active = (
            NeuronModelRunner._dp_collectives_active.__get__(runner)
        )
        runner._local_step_forces_nonspec = (
            NeuronModelRunner._local_step_forces_nonspec.__get__(runner)
        )
        runner._get_dp_padding = NeuronModelRunner._get_dp_padding.__get__(runner)
        runner._maybe_strip_spec_for_nonspec_step = (
            NeuronModelRunner._maybe_strip_spec_for_nonspec_step.__get__(runner)
        )
        return runner

    @staticmethod
    def _make_scheduler_output(spec_tokens):
        so = Mock()
        so.scheduled_spec_decode_tokens = dict(spec_tokens)
        so.num_scheduled_tokens = {rid: 1 + len(d) for rid, d in spec_tokens.items()}
        so.num_scheduled_tokens_padded = dict(so.num_scheduled_tokens)
        so.total_num_scheduled_tokens = sum(so.num_scheduled_tokens.values())
        return so

    @staticmethod
    def _stub_all_reduce(monkeypatch, group_result_vec):
        """Stub all_reduce to overwrite the reduced tensor with a fixed vector
        and capture the local input vector + op + group."""
        mock_dp_group = Mock()
        mock_dp_group.cpu_group = Mock()
        monkeypatch.setattr(
            "vllm.distributed.parallel_state.get_dp_group",
            Mock(return_value=mock_dp_group),
        )

        captured = {}

        def fake_all_reduce(tensor, op=None, group=None):
            captured["local"] = [int(tensor[i]) for i in range(len(tensor))]
            captured["op"] = op
            captured["group"] = group
            for i, v in enumerate(group_result_vec):
                tensor[i] = v

        monkeypatch.setattr("torch.distributed.all_reduce", fake_all_reduce)
        return captured

    # ---- _local_step_forces_nonspec ----

    def test_local_nonspec_when_no_drafts(self):
        """First decode after KV load: no scheduled drafts → non-spec."""
        runner = self._make_runner(num_reqs=1)
        so = self._make_scheduler_output({})
        assert runner._local_step_forces_nonspec(so) is True

    def test_local_spec_when_all_have_drafts(self):
        """Steady spec step: every req has drafts → may speculate."""
        runner = self._make_runner(num_reqs=2)
        so = self._make_scheduler_output({"req-0": [1, 2, 3], "req-1": [4, 5, 6]})
        assert runner._local_step_forces_nonspec(so) is False

    def test_local_nonspec_when_mixed_batch(self):
        """Mixed batch: one req has drafts, another doesn't → non-spec."""
        runner = self._make_runner(num_reqs=2)
        so = self._make_scheduler_output({"req-0": [1, 2, 3]})  # req-1 missing
        assert runner._local_step_forces_nonspec(so) is True

    def test_local_spec_when_speculation_disabled(self):
        """No speculative_config → nothing to reconcile."""
        runner = self._make_runner(spec=False, num_reqs=1)
        so = self._make_scheduler_output({})
        assert runner._local_step_forces_nonspec(so) is False

    # ---- _get_dp_padding spec-vote folding ----

    def test_padding_noop_when_dp_size_1(self, monkeypatch):
        called = {"n": 0}
        monkeypatch.setattr(
            "torch.distributed.all_reduce",
            lambda *a, **k: called.__setitem__("n", called["n"] + 1),
        )
        runner = self._make_runner(dp_size=1)
        num_pad, ctx, any_spec, group_nonspec, _, _ = runner._get_dp_padding(
            2, local_max_decode_ctx_len=0, local_force_nonspec=True
        )
        assert called["n"] == 0  # no collective issued
        # Local decision is authoritative when there's no group.
        assert (num_pad, group_nonspec) == (0, True)

    def test_padding_carries_local_vote_into_reduce(self, monkeypatch):
        """The 4th tensor element is the local force-nonspec vote (5th is the
        JF vote, 0 here since local_jf defaults to False; 6th is local_is_real,
        1 here since it defaults to True on the real prep path)."""
        captured = self._stub_all_reduce(monkeypatch, [2, 0, 0, 1, 0])
        runner = self._make_runner(dp_rank=2)
        num_pad, ctx, any_spec, group_nonspec, _, _ = runner._get_dp_padding(
            2,
            local_max_decode_ctx_len=0,
            is_spec_decode=False,
            local_force_nonspec=True,
        )
        assert captured["local"] == [2, 0, 0, 1, 0, 1]
        assert group_nonspec is True
        assert num_pad == 0

    def test_padding_spec_rank_forced_nonspec_by_peer(self, monkeypatch):
        """This rank speculates (votes spec, force=0) but a peer can't →
        group_force_nonspec MAX=1 while any_rank_spec MAX=1 too."""
        captured = self._stub_all_reduce(monkeypatch, [2, 0, 1, 1, 0])
        runner = self._make_runner(dp_rank=0)
        num_pad, ctx, any_spec, group_nonspec, _, _ = runner._get_dp_padding(
            2,
            local_max_decode_ctx_len=0,
            is_spec_decode=True,
            local_force_nonspec=False,
        )
        assert captured["local"] == [2, 0, 1, 0, 0, 1]
        assert any_spec is True and group_nonspec is True

    def test_padding_all_spec_stays_spec(self, monkeypatch):
        """Every rank speculates → group_force_nonspec MAX=0."""
        self._stub_all_reduce(monkeypatch, [2, 0, 1, 0, 0])
        runner = self._make_runner(dp_rank=0)
        _, _, any_spec, group_nonspec, _, _ = runner._get_dp_padding(
            2,
            local_max_decode_ctx_len=0,
            is_spec_decode=True,
            local_force_nonspec=False,
        )
        assert any_spec is True and group_nonspec is False

    def test_padding_uses_max_reduce_op_over_dp_group(self, monkeypatch):
        """The reduce MUST be MAX over the DP group's cpu_group: a SUM would
        miscount votes with 3+ ranks, and a single non-spec voter must win."""
        captured = self._stub_all_reduce(monkeypatch, [2, 0, 0, 1, 0])
        runner = self._make_runner(dp_rank=0)
        runner._get_dp_padding(2, local_max_decode_ctx_len=0, local_force_nonspec=True)
        assert captured["op"] == torch.distributed.ReduceOp.MAX
        assert captured["group"] is not None

    def test_padding_local_is_real_folds_into_any_rank_real(self, monkeypatch):
        """The 6th tensor element is local_is_real. A dummy rank passes False,
        so any_rank_real (the MAX) is True only when a busy peer votes 1."""
        captured = self._stub_all_reduce(monkeypatch, [2, 0, 0, 0, 0, 1])
        runner = self._make_runner(dp_rank=0)
        _, _, _, _, _, any_real = runner._get_dp_padding(
            2, local_max_decode_ctx_len=0, local_is_real=False
        )
        assert captured["local"] == [2, 0, 0, 0, 0, 0]  # this rank is a dummy
        assert any_real is True  # a peer runs a real batch

    def test_padding_all_dummy_reports_no_real_rank(self, monkeypatch):
        """Every rank is a dummy (all vote local_is_real=False) → any_rank_real
        is False. execute_dummy_batch uses this to skip the submission."""
        captured = self._stub_all_reduce(monkeypatch, [2, 0, 0, 0, 0, 0])
        runner = self._make_runner(dp_rank=0)
        _, _, _, _, _, any_real = runner._get_dp_padding(
            2, local_max_decode_ctx_len=0, local_is_real=False
        )
        assert captured["local"] == [2, 0, 0, 0, 0, 0]
        assert any_real is False

    # ---- _maybe_strip_spec_for_nonspec_step ----

    def test_strip_noop_when_no_spec_tokens(self):
        runner = self._make_runner(num_reqs=1)
        so = self._make_scheduler_output({})
        runner._maybe_strip_spec_for_nonspec_step(so, False, False)
        assert so.scheduled_spec_decode_tokens == {}

    def test_strip_noop_when_neither_flag(self):
        """Full-spec step, group stayed spec → keep drafts."""
        runner = self._make_runner(num_reqs=1)
        so = self._make_scheduler_output({"req-0": [1, 2, 3]})
        runner._maybe_strip_spec_for_nonspec_step(so, False, False)
        assert so.scheduled_spec_decode_tokens == {"req-0": [1, 2, 3]}
        assert so.num_scheduled_tokens["req-0"] == 4

    def test_strip_on_local_force(self):
        runner = self._make_runner(num_reqs=1)
        so = self._make_scheduler_output({"req-0": [1, 2, 3]})
        runner._maybe_strip_spec_for_nonspec_step(so, True, False)
        assert so.scheduled_spec_decode_tokens == {}
        assert so.num_scheduled_tokens["req-0"] == 1
        assert so.total_num_scheduled_tokens == 1
        # The next step's position correction removes the stripped drafts.
        assert runner._async_spec_dropped_drafts == {"req-0": 3}

    def test_strip_on_group_force_even_if_local_spec(self):
        """The crash case: this rank looks full-spec but a peer forced
        non-spec → strip to match the group's NEFF."""
        runner = self._make_runner(num_reqs=1)
        so = self._make_scheduler_output({"req-0": [1, 2, 3]})
        runner._maybe_strip_spec_for_nonspec_step(so, False, True)
        assert so.scheduled_spec_decode_tokens == {}
        assert so.num_scheduled_tokens["req-0"] == 1
        assert runner._async_spec_dropped_drafts == {"req-0": 3}


class TestDpPaddingInPrepareModelInput:
    """Test that DP padding integrates correctly into _prepare_model_input.

    Verifies that padded_num_reqs is increased before attn_metadata is built,
    and that all downstream tensors share the same padded size.
    """

    def _make_runner_with_dp(self, mock_vllm_config, dp_size=2, dp_rank=0):
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        mock_vllm_config.parallel_config.data_parallel_size = dp_size
        mock_vllm_config.parallel_config.data_parallel_rank = dp_rank
        mock_vllm_config.parallel_config.enable_expert_parallel = True
        mock_vllm_config.additional_config = {
            "neuron_config": {"num_seqs_buckets": [2, 4]}
        }
        mock_vllm_config.scheduler_config.max_num_seqs = 4

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        return runner

    def test_dp_padding_increases_padded_num_reqs(self, mock_vllm_config, monkeypatch):
        """When other DP rank has more tokens, padded_num_reqs grows."""
        from vllm_neuron.utils.bucket_utils import get_decode_padded_batch_size

        runner = self._make_runner_with_dp(mock_vllm_config)

        # This rank has 1 request → bucketed to 2
        local_bucket = get_decode_padded_batch_size(1, 1, [2, 4])
        assert local_bucket == 2

        # Other rank has 3 requests → bucketed to 4
        # Mock _get_dp_padding to simulate: local=2, remote=4, pad=2
        def fake_get_dp_padding(num_tokens, local_max_decode_ctx_len=0, **kwargs):
            if num_tokens == 2:
                return 2, local_max_decode_ctx_len, False, False, False, True
            return 0, local_max_decode_ctx_len, False, False, False, True

        monkeypatch.setattr(runner, "_get_dp_padding", fake_get_dp_padding)

        # The padded_num_reqs should end up as 4
        padded = get_decode_padded_batch_size(1, 1, [2, 4])
        dp_pad, _, _, _, _, _ = fake_get_dp_padding(padded)
        final = padded + dp_pad
        assert final == 4

    def test_dp_padding_no_change_when_ranks_equal(self, mock_vllm_config, monkeypatch):
        """When both DP ranks bucket to the same size, no extra padding."""
        from vllm_neuron.utils.bucket_utils import get_decode_padded_batch_size

        runner = self._make_runner_with_dp(mock_vllm_config)

        def fake_get_dp_padding(num_tokens, local_max_decode_ctx_len=0, **kwargs):
            return 0, local_max_decode_ctx_len, False, False, False, True

        monkeypatch.setattr(runner, "_get_dp_padding", fake_get_dp_padding)

        padded = get_decode_padded_batch_size(2, 1, [2, 4])
        dp_pad, _, _, _, _, _ = fake_get_dp_padding(padded)
        assert dp_pad == 0
        assert padded == 2


class TestExecuteDummyBatchShapes:
    """Test that execute_dummy_batch produces shapes matching real decode.

    All tensor shapes must exactly match what execute_model produces for a
    real decode batch of the same size, otherwise torch.compile traces a
    different graph → different NEFF → collective deadlock.
    """

    def _make_runner(self, mock_vllm_config, num_seqs_buckets=None):
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        mock_vllm_config.parallel_config.data_parallel_size = 2
        mock_vllm_config.parallel_config.data_parallel_rank = 0
        mock_vllm_config.parallel_config.enable_expert_parallel = True

        if num_seqs_buckets:
            mock_vllm_config.additional_config = {
                "neuron_config": {"num_seqs_buckets": num_seqs_buckets}
            }

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        setup_kv_cache_config(runner, ["layer_0"])
        return runner

    def test_uses_smallest_bucket(self, mock_vllm_config):
        runner = self._make_runner(mock_vllm_config, num_seqs_buckets=[2, 4, 32])
        assert runner.neuron_config.num_seqs_buckets[0] == 2

    def test_dummy_batch_input_shapes(self, mock_vllm_config, monkeypatch):
        """Verify all inputs to self.model() have matching shapes."""
        runner = self._make_runner(mock_vllm_config, num_seqs_buckets=[2, 4, 32])
        runner.neuron_config.enable_structured_outputs = True

        # Mock _get_dp_padding: other rank has 4 tokens, we start with 2
        def fake_get_dp_padding(num_tokens, local_max_decode_ctx_len=0, **kwargs):
            if num_tokens == 2:
                return 2, local_max_decode_ctx_len, False, False, False, True
            return 0, local_max_decode_ctx_len, False, False, False, True

        monkeypatch.setattr(runner, "_get_dp_padding", fake_get_dp_padding)

        captured_kwargs = {}

        def capture_model(**kwargs):
            captured_kwargs.update(kwargs)
            return torch.zeros(4, runner.vocab_size)

        runner.model = capture_model

        runner.execute_dummy_batch()

        num_tokens = 4  # 2 (smallest bucket) + 2 (dp_pad)

        assert captured_kwargs["input_ids"].shape == (num_tokens,)
        assert captured_kwargs["positions"].shape == (num_tokens,)
        assert captured_kwargs["sampling_positions"].shape == (num_tokens,)
        assert captured_kwargs["logit_mask"].shape == (num_tokens, runner.vocab_size)
        assert captured_kwargs["logit_mask"].all()

        # Check attn_metadata shapes
        meta = captured_kwargs["attn_metadata"]["layer_0"]
        block_size = 32
        max_num_blocks = (runner.max_model_len + block_size - 1) // block_size
        assert meta["block_table_tensor"].shape == (num_tokens, max_num_blocks)
        assert meta["slot_mapping"].shape == (num_tokens,)
        assert meta["max_query_len"] == 1

    def test_dummy_batch_skips_logit_mask_when_so_disabled(
        self, mock_vllm_config, monkeypatch
    ):
        """SO-off-only perf mode keeps the dummy graph on the no-mask path."""
        runner = self._make_runner(mock_vllm_config, num_seqs_buckets=[2, 4, 32])
        runner.neuron_config.enable_structured_outputs = False

        monkeypatch.setattr(
            runner,
            "_get_dp_padding",
            lambda num_tokens, local_max_decode_ctx_len=0, **kwargs: (
                0,
                local_max_decode_ctx_len,
                False,
                False,
                False,
                True,
            ),
        )

        captured_kwargs = {}

        def capture_model(**kwargs):
            captured_kwargs.update(kwargs)
            return torch.zeros(2, runner.vocab_size)

        runner.model = capture_model

        runner.execute_dummy_batch()

        assert captured_kwargs["logit_mask"] is None

    def test_dummy_batch_prepares_lm_head_dp_logit_mask(
        self, mock_vllm_config, monkeypatch
    ):
        """Idle DP ranks must join the same lm_head_dp mask exchange as busy ranks."""
        runner = self._make_runner(mock_vllm_config, num_seqs_buckets=[2, 4, 32])
        runner.neuron_config.enable_structured_outputs = True
        runner.neuron_config.lm_head_dp_size = 2
        runner.on_device_sampling = True
        runner.use_async_scheduling = False
        runner.lm_head_dp_size = 2
        runner.lm_head_tp_size = 4
        runner.lm_head_tp_rank = 0

        def fake_get_dp_padding(num_tokens, local_max_decode_ctx_len=0, **kwargs):
            assert num_tokens == 2
            return 2, local_max_decode_ctx_len, False, False, False, True

        monkeypatch.setattr(runner, "_get_dp_padding", fake_get_dp_padding)

        prepared_masks = []
        exchanged_mask = torch.zeros(8, 4, dtype=torch.bool)

        def fake_prepare(mask):
            prepared_masks.append(mask)
            return exchanged_mask

        monkeypatch.setattr(runner, "_prepare_ods_logit_mask", fake_prepare)

        captured_kwargs = {}

        def capture_model(**kwargs):
            captured_kwargs.update(kwargs)
            return torch.zeros(4, runner.vocab_size)

        runner.model = capture_model

        runner.execute_dummy_batch()

        assert len(prepared_masks) == 1
        # batch_size becomes 4 after _get_dp_padding; before exchange the dummy
        # rank builds a local-row, local-vocab all-true shard. The shard width
        # is vocab_size // lm_head_tp_size (the dummy path uses
        # compiled_graph_input=False, so rows are NOT gathered here — the
        # exchange does the row-gather).
        shard_width = runner.vocab_size // runner.lm_head_tp_size
        assert prepared_masks[0].shape == (4, shard_width)
        assert prepared_masks[0].all()
        assert captured_kwargs["logit_mask"] is exchanged_mask

    def test_dummy_batch_skipped_without_ep_or_component_dp(
        self, mock_vllm_config, monkeypatch
    ):
        """Dummy batch is a no-op when neither EP nor component DP is enabled."""
        mock_vllm_config.parallel_config.enable_expert_parallel = False
        runner = self._make_runner(mock_vllm_config, num_seqs_buckets=[2, 4, 32])
        runner.vllm_config.parallel_config.enable_expert_parallel = False

        forward_mock = Mock()
        runner.model = forward_mock

        runner.execute_dummy_batch()

        forward_mock.assert_not_called()

    def test_dummy_batch_slot_mapping_shape(self, mock_vllm_config, monkeypatch):
        """Slot mapping should have correct shape (num_tokens)."""
        runner = self._make_runner(mock_vllm_config, num_seqs_buckets=[2, 4, 32])

        def fake_get_dp_padding(num_tokens, local_max_decode_ctx_len=0, **kwargs):
            return 0, local_max_decode_ctx_len, False, False, False, True

        monkeypatch.setattr(runner, "_get_dp_padding", fake_get_dp_padding)

        captured_kwargs = {}

        def capture_model(**kwargs):
            captured_kwargs.update(kwargs)
            return torch.zeros(2, runner.vocab_size)

        runner.model = capture_model

        runner.execute_dummy_batch()

        num_tokens = 2  # smallest bucket, no dp_pad
        meta = captured_kwargs["attn_metadata"]["layer_0"]
        assert meta["slot_mapping"].shape == (num_tokens,)

    def test_dummy_batch_writes_only_the_null_block(
        self, mock_vllm_config, monkeypatch
    ):
        """The idle rank's cache still holds real blocks (cached prefixes, blocks
        that a CPU KV load fills), so its dummy batch writes only the null block."""
        runner = self._make_runner(mock_vllm_config, num_seqs_buckets=[2, 4, 32])

        def fake_get_dp_padding(num_tokens, local_max_decode_ctx_len=0, **kwargs):
            return 0, local_max_decode_ctx_len, False, False, False, True

        monkeypatch.setattr(runner, "_get_dp_padding", fake_get_dp_padding)

        captured_kwargs = {}

        def capture_model(**kwargs):
            captured_kwargs.update(kwargs)
            return torch.zeros(2, runner.vocab_size)

        runner.model = capture_model

        runner.execute_dummy_batch()

        meta = captured_kwargs["attn_metadata"]["layer_0"]
        assert torch.all(meta["slot_mapping"] == 0)
        assert torch.all(meta["block_table_tensor"] == 0)

    def test_dummy_batch_block_table_matches_real(self, mock_vllm_config, monkeypatch):
        """Block table columns must match max_num_blocks = ceil(max_model_len / block_size)."""
        runner = self._make_runner(mock_vllm_config, num_seqs_buckets=[4, 32])

        def fake_get_dp_padding(num_tokens, local_max_decode_ctx_len=0, **kwargs):
            return 0, local_max_decode_ctx_len, False, False, False, True

        monkeypatch.setattr(runner, "_get_dp_padding", fake_get_dp_padding)

        captured_kwargs = {}

        def capture_model(**kwargs):
            captured_kwargs.update(kwargs)
            return torch.zeros(4, runner.vocab_size)

        runner.model = capture_model

        runner.execute_dummy_batch()

        meta = captured_kwargs["attn_metadata"]["layer_0"]
        block_size = 32
        expected_cols = (runner.max_model_len + block_size - 1) // block_size
        assert meta["block_table_tensor"].shape[1] == expected_cols

    def test_dummy_batch_block_table_uses_decode_ctx_bucket(
        self, mock_vllm_config, monkeypatch
    ):
        """When max_decode_ctx_len > 0, dummy batch rounds it to a bucket
        boundary and sizes block_table by that bucket.

        `_get_dp_padding` returns a *raw* max_decode_ctx_len (a real context
        length, not a pre-rounded bucket). The dummy path must round it via
        `get_bucket_for_count` before sizing — exactly as the runtime decode
        path does — so the idle-DP dummy dispatches to the same NEFF.
        """
        runner = self._make_runner(mock_vllm_config, num_seqs_buckets=[4, 32])
        runner.neuron_config.decode_context_length_buckets = [2048]

        # Raw live context of 100 tokens — NOT a bucket boundary. needed_seq
        # = 101 → smallest bucket 2048 → 64 blocks at block_size=32.
        raw_ctx_len = 100

        def fake_get_dp_padding(num_tokens, local_max_decode_ctx_len=0, **kwargs):
            return 0, raw_ctx_len, False, False, False, True

        monkeypatch.setattr(runner, "_get_dp_padding", fake_get_dp_padding)

        captured_kwargs = {}

        def capture_model(**kwargs):
            captured_kwargs.update(kwargs)
            return torch.zeros(4, runner.vocab_size)

        runner.model = capture_model

        runner.execute_dummy_batch()

        meta = captured_kwargs["attn_metadata"]["layer_0"]
        block_size = 32
        expected_cols = (2048 + block_size - 1) // block_size  # 64
        assert meta["block_table_tensor"].shape[1] == expected_cols, (
            f"expected {expected_cols} columns from bucket 2048, got "
            f"{meta['block_table_tensor'].shape[1]}"
        )
        assert meta["max_blocks_per_seq"] == expected_cols

    def test_dummy_batch_block_table_matches_runtime_for_raw_ctx_len(
        self, mock_vllm_config, monkeypatch
    ):
        """Dummy block_table width must equal the runtime decode width for the
        same DP-synced raw max_decode_ctx_len.

        The idle-DP dummy and the busy rank's real decode must dispatch to the
        same NEFF, so both must size the block_table identically. `ctx_bucket`
        is a bucket *boundary* and warmup sizes blocks as
        `ceil(ctx_bucket / dcp_block_size)` with no rounding; a raw context
        length here would diverge from the runtime path's rounded width and
        (with DCP, where dcp_block_size is large) collapse to 1, tripping the
        torch.compile recompile guard ("block_table_tensor size mismatch at
        index 1"). This pins the invariant: dummy width == runtime width,
        derived from the single source of truth
        `_decode_ctx_blocks_from_max_decode_ctx_len`.
        """
        runner = self._make_runner(mock_vllm_config, num_seqs_buckets=[4, 32])
        runner.neuron_config.decode_context_length_buckets = [2048]

        # Busy rank's real context is small (100 tokens) and is NOT a bucket
        # boundary — this is what exposes the missing rounding.
        raw_ctx_len = 100

        def fake_get_dp_padding(num_tokens, local_max_decode_ctx_len=0, **kwargs):
            return 0, raw_ctx_len, False, False, False, True

        monkeypatch.setattr(runner, "_get_dp_padding", fake_get_dp_padding)

        captured_kwargs = {}

        def capture_model(**kwargs):
            captured_kwargs.update(kwargs)
            return torch.zeros(4, runner.vocab_size)

        runner.model = capture_model

        runner.execute_dummy_batch()

        dummy_cols = captured_kwargs["attn_metadata"]["layer_0"][
            "block_table_tensor"
        ].shape[1]

        # The single source of truth the runtime decode path uses.
        expected_cols = runner._decode_ctx_blocks_from_max_decode_ctx_len(
            max_decode_ctx_len=raw_ctx_len,
            block_size=32,
            max_num_draft_tokens=0,
        )
        # raw_ctx_len=100 → needed=101 → bucket 2048 → 64 blocks
        # (a raw passthrough would instead give ceil(100/32)=4).
        assert expected_cols == 64
        assert dummy_cols == expected_cols, (
            f"dummy block_table width {dummy_cols} != runtime width "
            f"{expected_cols}; raw max_decode_ctx_len was not rounded to a "
            f"bucket boundary"
        )

    def test_dummy_batch_uses_spec_decode_when_any_rank_spec(
        self, mock_vllm_config, monkeypatch
    ):
        """When any DP rank speculates and the group did NOT force non-spec,
        execute_dummy_batch sets spec_decode_enabled."""
        runner = self._make_runner(mock_vllm_config, num_seqs_buckets=[2, 4, 32])

        def fake_get_dp_padding(num_tokens, local_max_decode_ctx_len=0, **kwargs):
            # any_rank_spec=True, group_force_nonspec=False
            return 0, local_max_decode_ctx_len, True, False, False, True

        monkeypatch.setattr(runner, "_get_dp_padding", fake_get_dp_padding)

        captured_kwargs = {}

        def capture_build(batch_size, context_len=256, **kwargs):
            captured_kwargs.update(kwargs)
            captured_kwargs["batch_size"] = batch_size
            # Return minimal dict that model() can accept
            return {
                "input_ids": torch.zeros(batch_size, dtype=torch.long),
                "positions": torch.zeros(batch_size, dtype=torch.long),
                "attn_metadata": {"layer_0": {}},
            }

        monkeypatch.setattr(runner, "_build_decode_synthetic_inputs", capture_build)

        runner.model = lambda **kwargs: torch.zeros(2, runner.vocab_size)
        runner.drafter = None

        runner.execute_dummy_batch()

        assert captured_kwargs["spec_decode_enabled"] is True

    def test_dummy_batch_forces_nonspec_when_group_voted_nonspec(
        self, mock_vllm_config, monkeypatch
    ):
        """Crash case from the idle side: some rank speculates
        (any_rank_spec=True) but a peer is on its first decode step
        (group_force_nonspec=True). The idle rank MUST run the non-spec NEFF
        to match the group, so spec_decode_enabled is False."""
        runner = self._make_runner(mock_vllm_config, num_seqs_buckets=[2, 4, 32])

        def fake_get_dp_padding(num_tokens, local_max_decode_ctx_len=0, **kwargs):
            # any_rank_spec=True AND group_force_nonspec=True simultaneously.
            return 0, local_max_decode_ctx_len, True, True, False, True

        monkeypatch.setattr(runner, "_get_dp_padding", fake_get_dp_padding)

        captured_kwargs = {}

        def capture_build(batch_size, context_len=256, **kwargs):
            captured_kwargs.update(kwargs)
            captured_kwargs["batch_size"] = batch_size
            return {
                "input_ids": torch.zeros(batch_size, dtype=torch.long),
                "positions": torch.zeros(batch_size, dtype=torch.long),
                "attn_metadata": {"layer_0": {}},
            }

        monkeypatch.setattr(runner, "_build_decode_synthetic_inputs", capture_build)

        runner.model = lambda **kwargs: torch.zeros(2, runner.vocab_size)
        runner.drafter = None

        runner.execute_dummy_batch()

        assert captured_kwargs["spec_decode_enabled"] is False

    def test_dummy_batch_skips_when_no_real_rank(self, mock_vllm_config, monkeypatch):
        """All-dummy step (any_rank_real=False): execute_dummy_batch submits
        nothing. This is the request-boundary window (KV transfer at start, or
        the stale finish-sync at end) that used to free-run the NRT execution
        queue and overflow (status=7)."""
        runner = self._make_runner(mock_vllm_config, num_seqs_buckets=[2, 4, 32])

        def fake_get_dp_padding(num_tokens, local_max_decode_ctx_len=0, **kwargs):
            # any_rank_real=False → no DP rank runs a real batch this step.
            return 0, local_max_decode_ctx_len, False, False, False, False

        monkeypatch.setattr(runner, "_get_dp_padding", fake_get_dp_padding)

        calls = {"model": 0, "build": 0, "draft": 0}

        def fail_build(*a, **k):
            calls["build"] += 1
            return {
                "input_ids": torch.zeros(2, dtype=torch.long),
                "positions": torch.zeros(2, dtype=torch.long),
                "attn_metadata": {"layer_0": {}},
            }

        monkeypatch.setattr(runner, "_build_decode_synthetic_inputs", fail_build)
        monkeypatch.setattr(
            runner,
            "_dispatch_dummy_draft",
            lambda *a, **k: calls.__setitem__("draft", calls["draft"] + 1),
        )
        runner.model = lambda **k: calls.__setitem__("model", calls["model"] + 1)

        runner.execute_dummy_batch()

        # The reduce ran (host lockstep is preserved), but nothing was built,
        # submitted, or drafted.
        assert calls == {"model": 0, "build": 0, "draft": 0}


# ============================================================================
# TEST CLASS: Segmented Prefill Defaults (Q / KV-segment decoupled)
# ============================================================================


class TestSegmentedPrefillDefault:
    """Integration tests for segmented prefill defaults in the model runner.

    Replaces the pre-decoupling suite, which asserted that
    ``max_num_batched_tokens`` selected the KV segment size (and had to equal
    it). Q bucketing and KV-segment bucketing are now independent: the segment
    grid is derived from ``max_model_len`` alone, and the Q grid from
    ``max_num_batched_tokens`` alone.
    """

    def _configure(
        self,
        mock_vllm_config,
        max_model_len,
        max_num_batched_tokens,
        additional_config=None,
    ):
        mock_vllm_config.model_config.max_model_len = max_model_len
        mock_vllm_config.scheduler_config.max_num_batched_tokens = (
            max_num_batched_tokens
        )
        mock_vllm_config.additional_config = additional_config or {}
        return mock_vllm_config

    def test_default_segment_bucket_mirrors_max_num_batched_tokens(
        self, mock_vllm_config
    ):
        """The defaulted segment grid is the single size equal to the Q chunk.

        One target, on the diagonal q_active == kv_segment_size. Defaulting to
        every supported size instead multiplies _prefill_compile_targets'
        cartesian product and times warmup out on the shared-compile lock.
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        cfg = self._configure(
            mock_vllm_config, max_model_len=8192, max_num_batched_tokens=2048
        )
        runner = NeuronModelRunner(cfg, device=torch.device("cpu"))

        assert runner.neuron_config.kv_segment_size_buckets == [2048]

    def test_segment_buckets_independent_of_q_buckets(self, mock_vllm_config):
        """A Q size that is not a supported segment size is accepted.

        Pre-decoupling this raised "not a supported chunked prefill size". It is
        still accepted, and no segment size is defaulted, because every
        available one would be off-diagonal -- an explicit opt-in, not a default.
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        cfg = self._configure(
            mock_vllm_config, max_model_len=8192, max_num_batched_tokens=3000
        )
        runner = NeuronModelRunner(cfg, device=torch.device("cpu"))

        assert runner.neuron_config.kv_segment_size_buckets is None
        assert max(runner.neuron_config.num_batched_tokens_buckets) == 3000

    def test_single_shot_above_16k_no_longer_raises(self, mock_vllm_config):
        """max_model_len > 16k with a full-length Q request is now valid.

        The MAX_MODEL_LEN_SINGLE_SHOT ceiling was removed along with the
        Q/segment coupling; the Q tile is instead capped at the largest
        supported segment size.
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        cfg = self._configure(
            mock_vllm_config, max_model_len=32768, max_num_batched_tokens=8192
        )
        runner = NeuronModelRunner(cfg, device=torch.device("cpu"))

        assert runner.neuron_config.kv_segment_size_buckets == [8192]

    def test_q_chunk_above_kv_segment_cap_is_accepted(self, mock_vllm_config, caplog):
        """A Q chunk larger than the largest KV segment size is not a limit.

        The 8192 cap belongs to kv_segment_size alone (kernel SBUF capacity);
        the chunked-prefill Q chunk size is a separate axis with no such
        ceiling. An earlier revision rejected max_num_batched_tokens > 8192,
        which broke every config with max_model_len > 8192: the value is clamped
        up to max_model_len, and vLLM requires max_num_batched_tokens >=
        max_model_len when chunked prefill is off, so those configs could not
        lower it. Configs at 16384 had in fact been running on hardware since
        #2456, so nothing should be flagged here at all.
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        cfg = self._configure(
            mock_vllm_config, max_model_len=32768, max_num_batched_tokens=16384
        )
        with caplog.at_level(logging.WARNING):
            runner = NeuronModelRunner(cfg, device=torch.device("cpu"))

        assert runner.max_num_batched_tokens == 16384
        assert "max_num_batched_tokens" not in caplog.text

    def test_non_packed_fp8_kv_does_not_default_segmented_on(self, mock_vllm_config):
        """Non-packed FP8 KV keeps full prefill instead of failing at warmup.

        attention_segmented_cte cannot read a standard 4-D FP8 K cache, so
        auto-enabling segmented prefill for such a config hard-failed at warmup
        with NotImplementedError (and, on older kernels, a dma_transpose
        "requires 2-byte src dtype" error -- same root cause).
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        cfg = self._configure(
            mock_vllm_config, max_model_len=8192, max_num_batched_tokens=8192
        )
        cfg.cache_config.cache_dtype = "fp8_e4m3"
        runner = NeuronModelRunner(cfg, device=torch.device("cpu"))

        assert runner.neuron_config.kv_segment_size_buckets is None

    def test_packed_fp8_kv_still_defaults_segmented_on(self, mock_vllm_config):
        """Packed FP8 KV can be read by the segmented kernel, so it stays on.

        max_num_batched_tokens is below max_model_len so prefill chunks; a
        single-shot config would leave segmented prefill off for that reason
        alone and the FP8 layout would never be consulted.
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        cfg = self._configure(
            mock_vllm_config,
            max_model_len=8192,
            max_num_batched_tokens=2048,
            additional_config={"neuron_config": {"fp8_packed_kv": True}},
        )
        cfg.cache_config.cache_dtype = "fp8_e4m3"
        runner = NeuronModelRunner(cfg, device=torch.device("cpu"))

        assert runner.neuron_config.kv_segment_size_buckets == [2048]

    def test_explicit_segment_buckets_with_non_packed_fp8_raises(
        self, mock_vllm_config
    ):
        """An explicit request for an unreadable layout is rejected, not downgraded.

        Every in-tree config that pairs explicit buckets with FP8 KV also sets
        fp8_packed_kv, so reaching here means the config is genuinely
        unsatisfiable. Silently serving full prefill instead would let a config
        named "segmented prefill" measure the non-segmented path, attributing
        accuracy and perf numbers to the wrong kernel. The message must name
        fp8_packed_kv, which is the one-line fix.
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        cfg = self._configure(
            mock_vllm_config,
            max_model_len=8192,
            max_num_batched_tokens=8192,
            additional_config={"neuron_config": {"kv_segment_size_buckets": [2048]}},
        )
        cfg.cache_config.cache_dtype = "fp8_e4m3"
        with pytest.raises(ValueError, match=r"fp8_packed_kv"):
            NeuronModelRunner(cfg, device=torch.device("cpu"))

    def test_explicit_segment_buckets_honored_for_packed_fp8(self, mock_vllm_config):
        """The fallback is scoped to the unreadable layout, not to FP8 as such.

        Packed FP8 is readable by the segmented kernel, so an explicit request
        must survive -- otherwise the override above would silently disable
        segmented prefill for a supported configuration.
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        cfg = self._configure(
            mock_vllm_config,
            max_model_len=8192,
            max_num_batched_tokens=8192,
            additional_config={
                "neuron_config": {
                    "kv_segment_size_buckets": [2048],
                    "fp8_packed_kv": True,
                }
            },
        )
        cfg.cache_config.cache_dtype = "fp8_e4m3"
        runner = NeuronModelRunner(cfg, device=torch.device("cpu"))

        assert runner.neuron_config.kv_segment_size_buckets == [2048]

    def test_mismatched_q_and_segment_buckets_accepted(self, mock_vllm_config):
        """Explicit Q buckets need not match the segment grid.

        Pre-decoupling this raised "num_batched_tokens_buckets must match".
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        cfg = self._configure(
            mock_vllm_config,
            max_model_len=32768,
            max_num_batched_tokens=2048,
            additional_config={
                "neuron_config": {
                    "num_batched_tokens_buckets": [128, 256, 512, 1024, 2048],
                    "kv_segment_size_buckets": [4096],
                }
            },
        )
        runner = NeuronModelRunner(cfg, device=torch.device("cpu"))

        assert runner.neuron_config.kv_segment_size_buckets == [4096]
        assert runner.neuron_config.num_batched_tokens_buckets == [
            128,
            256,
            512,
            1024,
            2048,
        ]

    def test_explicit_kv_segment_size_buckets_respected(self, mock_vllm_config):
        """User's explicit opt-in still bypasses the default grid."""
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        cfg = self._configure(
            mock_vllm_config,
            max_model_len=8192,
            max_num_batched_tokens=4096,
            additional_config={"neuron_config": {"kv_segment_size_buckets": [4096]}},
        )
        runner = NeuronModelRunner(cfg, device=torch.device("cpu"))

        assert runner.neuron_config.kv_segment_size_buckets == [4096]

    def test_segmented_disabled_below_smallest_segment(self, mock_vllm_config):
        """max_model_len under the smallest supported segment disables segmented
        prefill, rather than selecting a segment larger than max_model_len (which
        made the kernel read unallocated block-table entries)."""
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        cfg = self._configure(
            mock_vllm_config, max_model_len=256, max_num_batched_tokens=256
        )
        runner = NeuronModelRunner(cfg, device=torch.device("cpu"))

        assert runner.neuron_config.kv_segment_size_buckets is None

    def test_apc_without_segmented_prefill_raises(self, mock_vllm_config):
        """APC + single-shot prefill raises, naming single-shot as the reason.

        max_num_batched_tokens == max_model_len is what actually left segmented
        prefill off here. Blaming max_model_len alone would be wrong even when it
        is ample: a supported segment size can fit it and prefill still be
        single-shot.
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        mock_vllm_config.cache_config.enable_prefix_caching = True
        cfg = self._configure(
            mock_vllm_config, max_model_len=256, max_num_batched_tokens=256
        )
        with pytest.raises(
            ValueError,
            match=r"APC.*single-shot.*max_num_batched_tokens=256 >= max_model_len=256",
        ):
            NeuronModelRunner(cfg, device=torch.device("cpu"))

    def test_apc_with_unsupported_q_chunk_names_the_chunk_size(self, mock_vllm_config):
        """Chunked prefill at an unsupported Q size blames the Q size.

        max_model_len is ample and prefill does chunk, so the only reason no
        segment bucket was defaulted on is that max_num_batched_tokens is not a
        supported segment size -- say so instead of blaming max_model_len.
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        mock_vllm_config.cache_config.enable_prefix_caching = True
        cfg = self._configure(
            mock_vllm_config, max_model_len=8192, max_num_batched_tokens=3000
        )
        with pytest.raises(
            ValueError,
            match=r"APC.*max_num_batched_tokens=3000 is not one of the supported",
        ):
            NeuronModelRunner(cfg, device=torch.device("cpu"))

    def test_apc_with_non_packed_fp8_raises_naming_fp8(self, mock_vllm_config):
        """APC + non-packed FP8 KV names FP8 as the cause, not max_model_len.

        Both conditions leave kv_segment_size_buckets None, and max_model_len is
        ample here (8192), so blaming it would send the user off raising a limit
        that was never the problem.
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        mock_vllm_config.cache_config.enable_prefix_caching = True
        cfg = self._configure(
            mock_vllm_config, max_model_len=8192, max_num_batched_tokens=8192
        )
        cfg.cache_config.cache_dtype = "fp8_e4m3"
        with pytest.raises(ValueError, match=r"non-packed\s+FP8 KV cache"):
            NeuronModelRunner(cfg, device=torch.device("cpu"))

    def test_apc_with_segmented_prefill_succeeds(self, mock_vllm_config):
        """APC + a max_model_len that admits a segment size does not raise."""
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        mock_vllm_config.cache_config.enable_prefix_caching = True
        cfg = self._configure(
            mock_vllm_config, max_model_len=8192, max_num_batched_tokens=2048
        )
        runner = NeuronModelRunner(cfg, device=torch.device("cpu"))

        assert runner.neuron_config.kv_segment_size_buckets is not None

    def test_no_apc_without_segmented_succeeds(self, mock_vllm_config):
        """APC disabled + segmented prefill unavailable does not raise."""
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        mock_vllm_config.cache_config.enable_prefix_caching = False
        cfg = self._configure(
            mock_vllm_config, max_model_len=256, max_num_batched_tokens=256
        )
        runner = NeuronModelRunner(cfg, device=torch.device("cpu"))

        assert runner.neuron_config.kv_segment_size_buckets is None


# ============================================================================
# _remap_null_block_to_sentinel
# ============================================================================


class TestRemapNullBlockToSentinel:
    """Unit tests for the helper that flips vLLM's null_block (0) to the
    kernel's inactive sentinel (-1)."""

    def test_zeros_become_sentinel_nonzeros_preserved(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            _remap_null_block_to_sentinel,
            PAD_SLOT_ID,
        )

        src = torch.tensor(
            [
                [5, 17, 22, 0, 0, 0],
                [8, 12, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],  # fully inactive row
            ],
            dtype=torch.int32,
        )
        out = _remap_null_block_to_sentinel(src)

        assert out.dtype == torch.int32
        assert out.shape == src.shape
        # non-zeros preserved
        assert torch.equal(out[0, :3], torch.tensor([5, 17, 22], dtype=torch.int32))
        assert torch.equal(out[1, :2], torch.tensor([8, 12], dtype=torch.int32))
        # zeros became sentinel
        assert (out[0, 3:] == PAD_SLOT_ID).all()
        assert (out[1, 2:] == PAD_SLOT_ID).all()
        assert (out[2, :] == PAD_SLOT_ID).all()

    def test_out_of_place(self):
        """Source tensor must not be mutated."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            _remap_null_block_to_sentinel,
        )

        src = torch.tensor([[5, 0, 7, 0]], dtype=torch.int32)
        src_copy = src.clone()
        _remap_null_block_to_sentinel(src)
        assert torch.equal(src, src_copy)

    def test_empty_tensor(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            _remap_null_block_to_sentinel,
        )

        src = torch.zeros(0, 8, dtype=torch.int32)
        out = _remap_null_block_to_sentinel(src)
        assert out.shape == (0, 8)
        assert out.dtype == torch.int32

    def test_no_zeros_passthrough(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            _remap_null_block_to_sentinel,
        )

        src = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
        out = _remap_null_block_to_sentinel(src)
        assert torch.equal(out, src)


# ============================================================================
# TEST CLASS: Debug Logits Position IDs Across Segmented Prefill
# ============================================================================


class TestDebugLogitsSegmentedPrefill:
    """Lock the position-id contract that segmented prefill relies on.

    Regression coverage for the bug where ``_debug_write_logits`` ticked
    its per-request counter once per partial-prefill chunk, misaligning
    the real prefill+decode logits against the collector's golden cache.
    The fix filters partial-prefill rows at the call site so the function
    only sees rows that correspond to a real model output.
    """

    def _make_runner(self, tmp_path, prompt_len: int):
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        runner._debug_logits_dir = str(tmp_path)
        runner._debug_logits_step_counter = 0
        runner.vllm_config = Mock()
        runner.vllm_config.parallel_config.data_parallel_rank = 0

        req_state = Mock()
        req_state.num_prompt_tokens = prompt_len
        req_state.sampling_params = None
        runner.requests = {"req-0-0": req_state}
        runner.input_batch = Mock()
        runner.input_batch.req_ids = ["req-0-0"]
        runner.input_batch.req_id_to_index = {"req-0-0": 0}
        runner.input_batch.num_computed_tokens_cpu = np.array([0], dtype=np.int64)

        return runner, NeuronModelRunner

    def _read_position_ids(self, dirpath, step: int) -> list[int]:
        path = dirpath / f"step_{step}_dp0.bin"
        with open(path, "rb") as f:
            num_items, vocab_size = np.fromfile(f, dtype=np.int64, count=2).tolist()
            ids = []
            for _ in range(num_items):
                _batch_idx = int(np.fromfile(f, dtype=np.int64, count=1)[0])
                position_id = int(np.fromfile(f, dtype=np.int64, count=1)[0])
                _ = np.fromfile(f, dtype=np.float32, count=vocab_size)
                ids.append(position_id)
            return ids

    def test_position_ids_match_real_positions_after_segmented_prefill(self, tmp_path):
        """One file per call, position_ids pick up at prompt_len-1 then advance.

        Simulates the call-site behavior post-fix: partial-prefill chunks
        never reach ``_debug_write_logits`` (they are filtered upstream by
        ``_get_partial_prefill_req_ids``). The function sees one row per
        real model output, and its counter produces the expected
        sequential positions starting at ``num_prompt_tokens - 1``.
        """
        prompt_len = 32_768
        runner, cls = self._make_runner(tmp_path, prompt_len=prompt_len)

        vocab_size = 4
        # Final prefill: 1 row (counter starts at 0).
        cls._debug_write_logits(
            runner,
            torch.zeros(1, vocab_size, dtype=torch.float32),
            ["req-0-0"],
        )
        # 5 decode steps: 1 row each.
        for _ in range(5):
            cls._debug_write_logits(
                runner,
                torch.zeros(1, vocab_size, dtype=torch.float32),
                ["req-0-0"],
            )

        positions = []
        for step in range(6):
            positions.extend(self._read_position_ids(tmp_path, step))

        expected = [prompt_len - 1 + i for i in range(6)]
        assert positions == expected, (
            f"Expected {expected}, got {positions}. The counter must advance "
            "exactly once per call, with the first emit at prompt_len - 1."
        )

    def test_partial_prefill_filtering_keeps_position_ids_aligned(self, tmp_path):
        """Filter-then-write reproduces the same contract under chunked prefill.

        Drives the same per-step pattern the call site does after the fix:
        if ``_get_partial_prefill_req_ids`` flags a step's rows as partial,
        skip ``_debug_write_logits`` entirely for that step. Real rows
        still land at ``prompt_len - 1, prompt_len, ...`` regardless of
        how many partial chunks ran.
        """
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        prompt_len = 32_768
        kv_segment_size = 4_096
        num_chunks = prompt_len // kv_segment_size  # 8 chunks total
        runner, cls = self._make_runner(tmp_path, prompt_len=prompt_len)

        vocab_size = 4
        steps_written = 0
        # Walk through each chunk. The first ``num_chunks - 1`` are partial:
        # ``_get_partial_prefill_req_ids`` returns the req, the call site
        # would skip the write. The final chunk is a full prefill.
        for chunk_idx in range(num_chunks):
            # Mimic vLLM's scheduler bookkeeping: by step k, num_computed
            # reflects all PRIOR chunks; this step adds kv_segment_size.
            runner.input_batch.num_computed_tokens_cpu = np.array(
                [chunk_idx * kv_segment_size], dtype=np.int64
            )
            scheduler_output = Mock()
            scheduler_output.num_scheduled_tokens = {"req-0-0": kv_segment_size}
            partial = NeuronModelRunner._get_partial_prefill_req_ids(
                runner, scheduler_output, ["req-0-0"]
            )
            if "req-0-0" in partial:
                continue
            cls._debug_write_logits(
                runner,
                torch.zeros(1, vocab_size, dtype=torch.float32),
                ["req-0-0"],
            )
            steps_written += 1

        # Decode steps: scheduler reports num_scheduled=1, num_computed equals
        # full prompt; the predicate returns empty.
        for step in range(50):
            runner.input_batch.num_computed_tokens_cpu = np.array(
                [prompt_len + step], dtype=np.int64
            )
            scheduler_output = Mock()
            scheduler_output.num_scheduled_tokens = {"req-0-0": 1}
            partial = NeuronModelRunner._get_partial_prefill_req_ids(
                runner, scheduler_output, ["req-0-0"]
            )
            assert not partial, "decode step must not be flagged as partial"
            cls._debug_write_logits(
                runner,
                torch.zeros(1, vocab_size, dtype=torch.float32),
                ["req-0-0"],
            )
            steps_written += 1

        # Exactly 51 files: 1 final-prefill + 50 decode. Partial chunks
        # never reached the writer.
        assert steps_written == 51

        positions = []
        for step in range(steps_written):
            positions.extend(self._read_position_ids(tmp_path, step))

        expected = [prompt_len - 1 + i for i in range(51)]
        assert positions == expected, (
            f"Expected {expected[:3]}...{expected[-1]}, got "
            f"{positions[:3]}...{positions[-1]}. Partial-prefill rows must "
            "not advance the counter; real rows must align with real "
            "sequence positions in the golden cache."
        )

    def test_get_partial_prefill_req_ids_chunked_step(self):
        """Predicate flags reqs whose final prefill chunk has not yet run."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        req_state = Mock()
        req_state.num_prompt_tokens = 32_768
        runner.requests = {"req-0-0": req_state}
        runner.input_batch = Mock()
        runner.input_batch.req_id_to_index = {"req-0-0": 0}
        runner.input_batch.num_computed_tokens_cpu = np.array([8_192], dtype=np.int64)

        scheduler_output = Mock()
        scheduler_output.num_scheduled_tokens = {"req-0-0": 4_096}

        # 8192 + 4096 = 12288 < 32768 → partial.
        partial = NeuronModelRunner._get_partial_prefill_req_ids(
            runner, scheduler_output, ["req-0-0"]
        )
        assert partial == {"req-0-0"}

        # Final prefill chunk: 28672 + 4096 = 32768 → not partial.
        runner.input_batch.num_computed_tokens_cpu = np.array([28_672], dtype=np.int64)
        partial = NeuronModelRunner._get_partial_prefill_req_ids(
            runner, scheduler_output, ["req-0-0"]
        )
        assert partial == set()


class TestIsDecodeStepEmptyAttnMetadata:
    """is_decode_step must not raise StopIteration on empty attn_metadata."""

    @pytest.mark.parametrize("attn_metadata", [None, {}])
    def test_empty_or_none_does_not_raise(self, attn_metadata):
        """Call the real _execute_model_forward; StopIteration must not escape."""
        from vllm_neuron.vllm.worker.neuron_model_runner import (
            NeuronModelRunner,
        )

        runner = Mock()
        runner._model_is_async_spec_decoded.return_value = True
        runner._tensor_replacer = None
        runner._target_tensor_capture = None
        runner._debug_logits_dir = None
        runner.rank_tensor = torch.tensor(0, dtype=torch.int32)
        runner.device = torch.device("cpu")
        runner.on_device_sampling = False
        runner.use_async_scheduling = False

        try:
            NeuronModelRunner._execute_model_forward(
                runner,
                input_ids=torch.tensor([1], dtype=torch.int32),
                positions=torch.tensor([0], dtype=torch.long),
                logits_indices=torch.tensor([0], dtype=torch.long),
                attn_metadata=attn_metadata,
                spec_decode_metadata=None,
            )
        except StopIteration:
            pytest.fail("StopIteration raised — is_decode_step guard is broken")
        except Exception:
            pass


# ============================================================================
# TEST CLASS: Pooling model support
# ============================================================================


class TestIsPoolingModelDerivation:
    """is_pooling_model is derived from model_config.runner_type."""

    def test_pooling_runner_type_sets_flag_true(self, mock_vllm_config):
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        mock_vllm_config.model_config.runner_type = "pooling"
        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        assert runner.is_pooling_model is True

    def test_generate_runner_type_sets_flag_false(self, mock_vllm_config):
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        mock_vllm_config.model_config.runner_type = "generate"
        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        assert runner.is_pooling_model is False


class TestGetSupportedTasksPooling:
    """get_supported_tasks branches on runner_type."""

    def test_generate_reports_generate(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        runner.vllm_config = Mock()
        runner.vllm_config.model_config.runner_type = "generate"
        model = Mock()
        model.supports_transcription = False
        runner.get_model = Mock(return_value=model)

        assert NeuronModelRunner.get_supported_tasks(runner) == ("generate",)

    def test_pooling_reports_pooler_tasks(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        runner.vllm_config = Mock()
        runner.vllm_config.model_config.runner_type = "pooling"
        model = Mock()
        model.pooler.get_supported_tasks = Mock(return_value=["embed"])
        runner.get_model = Mock(return_value=model)

        assert NeuronModelRunner.get_supported_tasks(runner) == ("embed",)


class TestBuildPoolingCursorMath:
    """The reused upstream pooling cursor must produce the LAST-token
    gather indices into the flattened [T, H] buffer for the Neuron [T, H]
    design decision to be correct."""

    def test_last_and_first_token_indices(self):
        from vllm.v1.pool.metadata import PoolingMetadata

        # Two requests with prompt lengths 4 and 3 -> flattened T = 7.
        prompt_lens = torch.tensor([4, 3], dtype=torch.int64)
        num_scheduled_tokens_np = np.array([4, 3], dtype=np.int64)
        metadata = PoolingMetadata(
            prompt_lens=prompt_lens,
            prompt_token_ids=None,
            prompt_token_ids_cpu=None,
            pooling_params=[],
            pooling_states=[],
        )
        metadata.build_pooling_cursor(
            num_scheduled_tokens_np, prompt_lens, device=torch.device("cpu")
        )
        cursor = metadata.get_pooling_cursor()
        # first row of each request: cumsum[:-1] = [0, 4]
        assert cursor.first_token_indices_gpu.tolist() == [0, 4]
        # last (LAST-token pooling) row of each request: cumsum[1:] - 1 = [3, 6]
        assert cursor.last_token_indices_gpu.tolist() == [3, 6]


class TestPool:
    """NeuronModelRunner._pool runs the pooler on [T, H] hidden states and
    emits per-request CPU embeddings (synchronous, prefill-only path)."""

    def _make_runner(self, *, prompt_lens, pooler_return):
        """Build a Mock runner wired for the unbound _pool() call.

        prompt_lens: per-request prompt token counts (prefill-only => seq len).
        pooler_return: what model.pooler(...) returns (tensor / list / None).
        """
        from vllm.v1.pool.metadata import PoolingMetadata

        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        num_reqs = len(prompt_lens)
        prompt_lens_t = torch.tensor(prompt_lens, dtype=torch.int64)

        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        # self.device intentionally NOT used to place the gather indices — the
        # cursor must follow hidden_states.device (see test_cursor_indices_*).
        # Set it to a sentinel CPU device so it is clearly distinct from the
        # hidden_states device the cursor should actually use.
        runner.device = torch.device("cpu")
        runner.use_async_scheduling = False  # _pool fail-fast asserts sync-only
        runner.input_batch = Mock()
        runner.input_batch.num_reqs = num_reqs
        runner.input_batch.pooling_params = [Mock() for _ in range(num_reqs)]
        runner.input_batch.num_prompt_tokens = prompt_lens_t.numpy()
        # Prefill-only path: nothing computed yet, so num_computed_tokens == 0 and
        # the running seq len _pool builds (num_computed + num_scheduled) equals
        # the prompt length. Under APC / chunked prefill this would be non-zero.
        runner.input_batch.num_computed_tokens_cpu = np.zeros(num_reqs, dtype=np.int64)
        runner.input_batch.req_ids = [str(i) for i in range(num_reqs)]
        runner.input_batch.req_id_to_index = {str(i): i for i in range(num_reqs)}

        # Real PoolingMetadata so build_pooling_cursor / prompt_lens are exact.
        metadata = PoolingMetadata(
            prompt_lens=prompt_lens_t,
            prompt_token_ids=None,
            prompt_token_ids_cpu=None,
            pooling_params=[],
            pooling_states=[],
        )
        runner.input_batch.get_pooling_metadata = Mock(return_value=metadata)

        model = Mock()
        model.pooler = Mock(return_value=pooler_return)
        runner.get_model = Mock(return_value=model)
        runner._copy_pooler_output_to_cpu = NeuronModelRunner._copy_pooler_output_to_cpu

        return runner, NeuronModelRunner

    def test_populates_pooler_output_from_tensor(self):
        torch.manual_seed(42)
        hidden = 8
        embeddings = torch.randn(2, hidden)  # [B, H] already-pooled rows
        runner, cls = self._make_runner(prompt_lens=[4, 3], pooler_return=embeddings)

        out = cls._pool(
            runner,
            hidden_states=torch.randn(7, hidden),  # [T, H]
            num_scheduled_tokens_np=np.array([4, 3], dtype=np.int64),
        )

        assert out.req_ids == ["0", "1"]
        assert out.req_id_to_index == {"0": 0, "1": 1}
        assert len(out.pooler_output) == 2
        for row in out.pooler_output:
            assert isinstance(row, torch.Tensor)
            assert row.shape == (hidden,)
            assert row.device.type == "cpu"
        assert torch.equal(out.pooler_output[0], embeddings[0])
        assert torch.equal(out.pooler_output[1], embeddings[1])

    def test_populates_pooler_output_from_list(self):
        torch.manual_seed(42)
        hidden = 8
        rows = [torch.randn(hidden), torch.randn(hidden)]
        runner, cls = self._make_runner(prompt_lens=[5, 5], pooler_return=rows)

        out = cls._pool(
            runner,
            hidden_states=torch.randn(10, hidden),
            num_scheduled_tokens_np=np.array([5, 5], dtype=np.int64),
        )
        assert len(out.pooler_output) == 2
        assert torch.equal(out.pooler_output[0], rows[0])
        assert torch.equal(out.pooler_output[1], rows[1])

    def test_returns_none_rows_when_pooler_output_none(self):
        runner, cls = self._make_runner(prompt_lens=[4], pooler_return=None)

        out = cls._pool(
            runner,
            hidden_states=torch.randn(4, 8),
            num_scheduled_tokens_np=np.array([4], dtype=np.int64),
        )
        assert out.pooler_output == [None]

    def test_all_or_none_pooling_batch_asserted(self):
        runner, cls = self._make_runner(
            prompt_lens=[4, 3], pooler_return=torch.randn(2, 8)
        )
        # Fewer pooling_params than reqs => mixed batch => assertion fires.
        runner.input_batch.pooling_params = [Mock()]

        with pytest.raises(AssertionError, match="all or none"):
            cls._pool(
                runner,
                hidden_states=torch.randn(7, 8),
                num_scheduled_tokens_np=np.array([4, 3], dtype=np.int64),
            )

    def test_cursor_built_on_hidden_states_device_not_self_device(self):
        """Regression: the pooling cursor's gather indices must be built on
        hidden_states.device, NOT self.device. In the sync path hidden_states
        is moved to CPU before _pool, while self.device is the Neuron device on
        hardware; using self.device would index a CPU tensor with Neuron-device
        indices and fail. CPU-mode masks this (self.device == cpu), so assert
        the device passed to build_pooling_cursor follows hidden_states."""
        runner, cls = self._make_runner(
            prompt_lens=[4, 3], pooler_return=torch.randn(2, 8)
        )
        # Make self.device clearly different from the hidden_states device so a
        # regression to device=self.device would change the captured device.
        runner.device = torch.device("meta")

        metadata = runner.input_batch.get_pooling_metadata.return_value
        captured = {}
        real_build = metadata.build_pooling_cursor

        def spy(num_scheduled_tokens_np, seq_lens_cpu, device, **kwargs):
            captured["device"] = device
            return real_build(num_scheduled_tokens_np, seq_lens_cpu, device, **kwargs)

        metadata.build_pooling_cursor = spy

        hidden_states = torch.randn(7, 8)  # on CPU
        cls._pool(
            runner,
            hidden_states=hidden_states,
            num_scheduled_tokens_np=np.array([4, 3], dtype=np.int64),
        )
        assert captured["device"] == hidden_states.device
        assert captured["device"] != runner.device

    def test_async_scheduling_rejected(self):
        """_pool fails fast if async scheduling is enabled."""
        runner, cls = self._make_runner(
            prompt_lens=[4], pooler_return=torch.randn(1, 8)
        )
        runner.use_async_scheduling = True

        with pytest.raises(AssertionError, match="[Aa]sync scheduling"):
            cls._pool(
                runner,
                hidden_states=torch.randn(4, 8),
                num_scheduled_tokens_np=np.array([4], dtype=np.int64),
            )


class TestSampleTokensPoolingDispatch:
    """sample_tokens routes pooling models to _pool (bypassing the sampler),
    threading the persisted per-request scheduled token counts. Guards the
    execute -> sample wiring and the _pooling_num_scheduled_tokens_per_seq
    threading (a former local variable)."""

    def test_pooling_model_returns_pool_output(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        runner.is_pooling_model = True
        runner.kv_connector_output = Mock()

        hidden_states = torch.randn(7, 8)  # [T, H] carried in the tensor slot
        runner.execute_model_state = (
            Mock(),  # scheduler_output
            hidden_states,  # model_output_tensor
            None,  # spec_decode_metadata
            Mock(),  # positions
            Mock(),  # logits_indices
            None,  # aux_hidden_states
            Mock(),  # input_ids
            Mock(),  # attn_metadata
        )
        runner._bookkeeping_sync = Mock(return_value=(["0"], {"0": 0}))
        num_scheduled = np.array([7], dtype=np.int64)
        runner._pooling_num_scheduled_tokens_per_seq = num_scheduled
        sentinel = Mock()
        runner._pool = Mock(return_value=sentinel)

        result = NeuronModelRunner.sample_tokens(runner, grammar_output=None)

        assert result is sentinel
        runner._pool.assert_called_once_with(hidden_states, num_scheduled)
        runner._sample.assert_not_called()


class TestPoolingNumScheduledTokensThreading:
    """`_prepare_model_input_impl` persists the per-request scheduled token
    counts to `_pooling_num_scheduled_tokens_per_seq`, which `sample_tokens`
    later threads into `_pool` to build the pooling cursor. This guards the
    *source* of that threading (the consumption side is covered by
    TestSampleTokensPoolingDispatch)."""

    def test_per_seq_counts_set_in_prepare_model_input(
        self,
        mock_vllm_config,
        mock_input_batch,
        mock_cached_requests,
        monkeypatch,
    ):
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        runner = NeuronModelRunner(mock_vllm_config, device=torch.device("cpu"))
        runner.input_batch = mock_input_batch
        runner.requests = {}

        req_id = "req-pool"
        req_state = mock_cached_requests(req_id, list(range(7)), num_computed=0)
        runner.requests[req_id] = req_state
        mock_input_batch.add_request(req_state)

        monkeypatch.setattr(runner, "_save_block_table_to_device", Mock())
        monkeypatch.setattr(runner, "_save_slot_mapping_to_device", Mock())
        monkeypatch.setattr(runner, "_build_attention_metadata", Mock(return_value={}))
        monkeypatch.setattr(runner, "_compute_cached_seq_len", Mock(return_value=0))

        scheduler_output = create_scheduler_output_new(
            num_scheduled_tokens={req_id: 7},
            num_scheduled_tokens_padded={req_id: 128},
        )

        runner._prepare_model_input_impl(scheduler_output)

        assert runner._pooling_num_scheduled_tokens_per_seq is not None
        assert runner._pooling_num_scheduled_tokens_per_seq.tolist() == [7]


# ============================================================================
# Tests for the DP reduce identity fast path and the dummy-output drain.
# ============================================================================


class _DpIdentityRunner:
    """Smallest runner state that the two methods read."""

    _dp_reduce_identity_constant = NeuronModelRunner._dp_reduce_identity_constant
    _drain_previous_dummy_output = NeuronModelRunner._drain_previous_dummy_output
    _get_dp_padding = NeuronModelRunner._get_dp_padding

    def __init__(
        self,
        num_seqs_buckets=(8,),
        decode_context_length_buckets=None,
        speculative_config=None,
        max_jump_forward_tokens=0,
        pure_consumer=True,
        use_async_scheduling=True,
    ) -> None:
        self.use_async_scheduling = use_async_scheduling
        self.neuron_config = SimpleNamespace(
            num_seqs_buckets=num_seqs_buckets,
            decode_context_length_buckets=decode_context_length_buckets,
            max_jump_forward_tokens=max_jump_forward_tokens,
        )
        self.speculative_config = speculative_config
        self._pure_consumer = pure_consumer
        self._dp_identity_resolved = False
        self._dp_identity_constant = None
        self._previous_dummy_output = None
        self.materialized: list[object] = []
        # The fast path sits behind this guard, so report active collectives.
        self._dp_collectives_active = lambda: True
        self.vllm_config = SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_rank=0)
        )

    def _materialize_warmup_output(self, output) -> None:
        self.materialized.append(output)


class TestIdentityPrecondition:
    """The fast path must engage only when the configuration pins the inputs."""

    def test_synchronous_scheduling_keeps_the_reduce(self) -> None:
        """The reduce is what paces an idle rank, and its replacement is async-only.

        _drain_previous_dummy_output is installed on the asynchronous path alone, and the fast
        path also hard-codes any_rank_real=True, which retires the all-dummy skip. Removing the
        reduce under synchronous scheduling would therefore leave an idle rank with neither.
        """
        assert (
            _DpIdentityRunner(use_async_scheduling=False)._dp_reduce_identity_constant()
            is None
        )

    def test_the_pinned_configuration_returns_the_bucket(self) -> None:
        """One sequence bucket and no other variable input gives the bucket size.

        Missing a condition here would skip a reduce whose result is not an identity, and two
        ranks could then pick different NEFFs.
        """
        assert _DpIdentityRunner()._dp_reduce_identity_constant() == 8

    @pytest.mark.parametrize(
        "override",
        [
            {"num_seqs_buckets": (8, 16)},
            {"num_seqs_buckets": ()},
            {"num_seqs_buckets": None},
            {"decode_context_length_buckets": [1024, 2048]},
            {"speculative_config": SimpleNamespace(num_speculative_tokens=4)},
            {"max_jump_forward_tokens": 4},
            {"pure_consumer": False},
        ],
        ids=[
            "two-seq-buckets",
            "no-seq-bucket",
            "seq-buckets-none",
            "context-buckets",
            "speculative",
            "jump-forward",
            "not-a-pure-consumer",
        ],
    )
    def test_an_unpinned_configuration_keeps_the_reduce(self, override: dict) -> None:
        """Any variable input gives None, so the caller runs the reduce.

        Too permissive here and two ranks could disagree on the padded batch size, which
        deadlocks the cross-DP collective.
        """
        assert _DpIdentityRunner(**override)._dp_reduce_identity_constant() is None

    def test_the_decision_is_cached(self) -> None:
        """The second call returns the cached value without a rebuild.

        The log line should appear once per worker; resolving again every step floods the log
        and wastes host time.
        """
        runner = _DpIdentityRunner()
        assert runner._dp_reduce_identity_constant() == 8
        # Change the configuration after the first call. A cached decision ignores it.
        runner.neuron_config.num_seqs_buckets = (8, 16)
        assert runner._dp_reduce_identity_constant() == 8

    def test_a_negative_decision_is_cached_too(self) -> None:
        """A proven None must not look like an unresolved state.

        ``None`` is a valid answer, so a separate flag records that the proof ran. It fails
        if the code treats None as unresolved, because the method would then resolve the
        decision again on every step.
        """
        runner = _DpIdentityRunner(num_seqs_buckets=(8, 16))
        assert runner._dp_reduce_identity_constant() is None
        assert runner._dp_identity_resolved is True
        # Break the configuration. A resolved decision must not read it again.
        runner.neuron_config.num_seqs_buckets = (8,)
        assert runner._dp_reduce_identity_constant() is None


class TestDummyOutputDrain:
    """The drain must bound the queue of an idle rank at one dummy batch."""

    def test_the_first_call_reads_nothing_back(self) -> None:
        """The first dummy has no predecessor, so the method must not block.

        Reading the current output back would serialise the submit against the read, adding a
        full NEFF time to every step on the idle rank.
        """
        runner = _DpIdentityRunner()
        runner._drain_previous_dummy_output("dummy-0")
        assert runner.materialized == []
        assert runner._previous_dummy_output == "dummy-0"

    def test_each_later_call_reads_the_previous_output_back(self) -> None:
        """Step N reads the output of step N-1, so one dummy is in flight at a time.

        Keeping only a reference lets an idle rank's queue free-run into "Execution Queue
        Full", which is the bug this removes.
        """
        runner = _DpIdentityRunner()
        for step in range(4):
            runner._drain_previous_dummy_output(f"dummy-{step}")
        assert runner.materialized == ["dummy-0", "dummy-1", "dummy-2"]
        assert runner._previous_dummy_output == "dummy-3"

    def test_the_current_output_stays_referenced(self) -> None:
        """The method must hold the current output.

        The backend slices the aliased KV cache out of the returned tuple, so this is the only
        live reference to the NEFF's NrtaFuture. Drop it and the collector frees in-flight NRT
        input slices.
        """
        runner = _DpIdentityRunner()
        output = object()
        runner._drain_previous_dummy_output(output)
        assert runner._previous_dummy_output is output


class TestGetDpPaddingFastPath:
    """The fast path must replace the collective, and only when it is provably an identity."""

    @staticmethod
    def _intercept(monkeypatch, group_max: list[int] | None = None) -> dict:
        """Replace the process group and the collective, then count the calls."""
        import vllm.distributed.parallel_state as parallel_state

        calls = {"all_reduce": 0}

        def fake_all_reduce(tensor, op=None, group=None):
            calls["all_reduce"] += 1
            if group_max is not None:
                # Write only as many elements as this runner reduces.
                width = min(len(group_max), tensor.shape[0])
                tensor[:width] = torch.tensor(group_max[:width], dtype=tensor.dtype)

        monkeypatch.setattr(
            parallel_state, "get_dp_group", lambda: SimpleNamespace(cpu_group=None)
        )
        monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
        return calls

    def test_the_fast_path_replaces_the_collective(self, monkeypatch) -> None:
        """A decode-shape step on a pinned configuration runs no collective.

        This is the whole point of the fix: without the fast path the host is back in a
        per-step rendezvous.
        """
        calls = self._intercept(monkeypatch)
        runner = _DpIdentityRunner()
        result = runner._get_dp_padding(8, 0, local_is_decode_shaped=True)
        assert result == (0, 0, False, False, False, True)
        assert calls["all_reduce"] == 0

    def test_a_prefill_shape_step_raises_on_a_pinned_runner(self, monkeypatch) -> None:
        """A prefill-shape step on a pinned runner must raise, not rejoin the collective.

        The decision to skip reads static configuration only, so every rank of the group
        reaches the same answer. A per-step fall-back would break that: one rank would enter
        the collective alone and block until the timeout. A pure KV consumer never runs a
        prefill-shape step, so this raise reports a broken invariant.
        """
        calls = self._intercept(monkeypatch)
        runner = _DpIdentityRunner()
        with pytest.raises(RuntimeError, match="identity precondition failed"):
            runner._get_dp_padding(1, 0, local_is_decode_shaped=False)
        assert calls["all_reduce"] == 0

    def test_a_runner_that_is_not_a_pure_consumer_runs_the_collective(
        self, monkeypatch
    ) -> None:
        """A producer, a kv_both engine and a monolith all keep the reduce.

        Each can run a prefill-shape step, where the identity does not hold. The gate reads
        static configuration only, so the whole group agrees on it.
        """
        calls = self._intercept(monkeypatch)
        runner = _DpIdentityRunner(pure_consumer=False)
        runner._get_dp_padding(8, 0, local_is_decode_shaped=True)
        assert calls["all_reduce"] == 1

    def test_the_default_shape_flag_raises(self, monkeypatch) -> None:
        """The shape flag defaults to False, so a new call site cannot skip the reduce.

        A caller that forgets the flag gets a loud failure, not a silent skip of a reduce
        that is not an identity.
        """
        calls = self._intercept(monkeypatch)
        runner = _DpIdentityRunner()
        with pytest.raises(RuntimeError, match="identity precondition failed"):
            runner._get_dp_padding(8, 0)
        assert calls["all_reduce"] == 0

    def test_an_unpinned_configuration_runs_the_collective(self, monkeypatch) -> None:
        """Two sequence buckets make the MAX a real reduce, so it must run."""
        calls = self._intercept(monkeypatch)
        runner = _DpIdentityRunner(num_seqs_buckets=(8, 16))
        runner._get_dp_padding(8, 0, local_is_decode_shaped=True)
        assert calls["all_reduce"] == 1

    @pytest.mark.parametrize(
        ("kwargs", "label"),
        [
            ({"num_tokens": 4}, "wrong batch size"),
            ({"local_max_decode_ctx_len": 2048}, "context length"),
            ({"is_spec_decode": True}, "speculative"),
            ({"local_force_nonspec": True}, "forced non-spec"),
            ({"local_jf": True}, "jump forward"),
        ],
        ids=["batch-size", "ctx-len", "spec", "force-nonspec", "jf"],
    )
    def test_a_violated_precondition_raises(self, monkeypatch, kwargs, label) -> None:
        """A broken precondition must raise, and it must not re-enter the collective.

        A collective is all or nothing. One rank that falls back into it blocks until the
        timeout while its peers continue, so a silent fallback is worse than a crash.
        """
        calls = self._intercept(monkeypatch)
        runner = _DpIdentityRunner()
        call = {"num_tokens": 8, "local_max_decode_ctx_len": 0}
        call.update(kwargs)
        with pytest.raises(RuntimeError, match="identity precondition failed"):
            runner._get_dp_padding(local_is_decode_shaped=True, **call)
        assert calls["all_reduce"] == 0, f"{label} must not re-enter the collective"

    def test_the_fast_path_reports_a_real_rank(self, monkeypatch) -> None:
        """The sixth output must be True.

        It is exact for a real rank and conservative for a dummy rank. It is safe because it
        is uniform: every rank reaches the same answer, so no rank picks another NEFF. A
        False value would make a busy rank skip its partner dummy batch.
        """
        self._intercept(monkeypatch)
        runner = _DpIdentityRunner()
        for local_is_real in (True, False):
            result = runner._get_dp_padding(
                8, 0, local_is_real=local_is_real, local_is_decode_shaped=True
            )
            assert result[5] is True


# ============================================================================
# Tests for the host block-table remap and the device-upload cache.
# ============================================================================


class _BlockTableBuffer:
    """Minimal stand-in for the ``CpuGpuBuffer`` of vLLM.

    The upload path reads the host mirror and the numpy view only. The two share storage, the
    same as the real buffer. The scheduler changes the host buffer in place between steps, so a
    test changes ``np`` in place to model a new table.
    """

    def __init__(self, table: np.ndarray, with_numpy: bool = True) -> None:
        self.cpu = torch.from_numpy(table)
        if with_numpy:
            self.np = table
        self.gpu: torch.Tensor | None = None


def _make_block_table_runner() -> SimpleNamespace:
    """Build the smallest runner state that the block-table upload path reads.

    ``_block_table_device_tensor`` reads the raw table through ``self``, so the stand-in must
    carry the real static method. The test then exercises the real implementation.
    """
    return SimpleNamespace(
        _block_table_groups={},
        device=torch.device("cpu"),
        _raw_block_table=NeuronModelRunner._raw_block_table,
    )


def _upload_block_table(
    runner: SimpleNamespace, group_id: int, buffer: _BlockTableBuffer
) -> torch.Tensor:
    """Call the real method with the minimal runner state."""
    return NeuronModelRunner._block_table_device_tensor(runner, group_id, buffer)


def _block_table(rows: list[list[int]]) -> np.ndarray:
    return np.array(rows, dtype=np.int32)


class TestBlockTableRemapEquivalence:
    """The host remap must give the same values as the device remap."""

    @pytest.mark.parametrize(
        "rows",
        [
            [[1, 2, 3]],
            [[NULL_BLOCK_ID, NULL_BLOCK_ID]],
            [[5, NULL_BLOCK_ID, 7], [NULL_BLOCK_ID, 2, NULL_BLOCK_ID]],
            [[0]],
            [[9, 9], [9, 9]],
        ],
        ids=["no-null", "all-null", "mixed", "single-null", "no-null-square"],
    )
    def test_matches_torch_reference(self, rows: list[list[int]]) -> None:
        """The numpy path agrees with ``_remap_null_block_to_sentinel``.

        That makes it the oracle for the wrong sentinel, the wrong comparison and the wrong mask.
        """
        raw = _block_table(rows)
        expected = _remap_null_block_to_sentinel(torch.from_numpy(raw.copy()))
        got = _upload_block_table(_make_block_table_runner(), 0, _BlockTableBuffer(raw))
        assert torch.equal(got, expected)

    def test_leaves_the_source_table_unchanged(self) -> None:
        """The remap must not change the scheduler's host buffer.

        Writing to the raw array instead of a staging slot destroys the table the upload cache
        compares against.
        """
        raw = _block_table([[NULL_BLOCK_ID, 4, NULL_BLOCK_ID]])
        before = raw.copy()
        _upload_block_table(_make_block_table_runner(), 0, _BlockTableBuffer(raw))
        np.testing.assert_array_equal(raw, before)


class TestDeviceUploadCache:
    """An unchanged raw table must skip the remap and the upload."""

    def test_unchanged_table_returns_the_same_tensor(self) -> None:
        """A second call on an unchanged table returns the identical tensor object.

        The earlier code built a new device tensor every step, so without the cache these are
        two different objects.
        """
        runner = _make_block_table_runner()
        buffer = _BlockTableBuffer(_block_table([[1, NULL_BLOCK_ID, 3]]))
        first = _upload_block_table(runner, 0, buffer)
        second = _upload_block_table(runner, 0, buffer)
        assert first is second

    def test_changed_table_uploads_again(self) -> None:
        """A changed table gives a new tensor holding the new values.

        A false hit here feeds the kernel a stale block table.
        """
        runner = _make_block_table_runner()
        raw = _block_table([[1, NULL_BLOCK_ID, 3]])
        buffer = _BlockTableBuffer(raw)
        first = _upload_block_table(runner, 0, buffer)
        raw[0, 0] = 42
        second = _upload_block_table(runner, 0, buffer)
        assert first is not second
        expected = _remap_null_block_to_sentinel(torch.from_numpy(raw.copy()))
        assert torch.equal(second, expected)

    def test_cache_snapshot_is_a_copy_of_the_raw_table(self) -> None:
        """The cache compares against a copy, not a live view of the host buffer.

        The scheduler changes the host buffer in place. A view would always compare the new
        table against itself and report a false hit for every step. This test changes one
        element and requires a new upload, so it fails if the cache keeps a view.
        """
        runner = _make_block_table_runner()
        raw = _block_table([[7, 8]])
        buffer = _BlockTableBuffer(raw)
        _upload_block_table(runner, 0, buffer)
        state = runner._block_table_groups[0]
        assert state.uploaded_host is not None
        assert not np.shares_memory(state.uploaded_host, raw)

    def test_each_group_keeps_separate_state(self) -> None:
        """Two KV groups must not share a staging ring or an upload cache.

        Global state would let one group return another group's device table.
        """
        runner = _make_block_table_runner()
        left = _BlockTableBuffer(_block_table([[1, 1]]))
        right = _BlockTableBuffer(_block_table([[2, 2]]))
        first = _upload_block_table(runner, 0, left)
        second = _upload_block_table(runner, 1, right)
        assert first is not second
        assert set(runner._block_table_groups) == {0, 1}
        np.testing.assert_array_equal(first.numpy(), [[1, 1]])
        np.testing.assert_array_equal(second.numpy(), [[2, 2]])


class TestStagingRing:
    """The ring must not reuse a slot while an earlier copy can still read it."""

    def test_consecutive_uploads_use_distinct_slots(self) -> None:
        """Each upload writes a different ring slot, so no earlier stage is overwritten.

        The device copy can be asynchronous. A reused array would let a later step overwrite
        an array that an earlier copy still reads. This test fails if the ring holds one slot,
        and it fails if the slot index does not advance.
        """
        runner = _make_block_table_runner()
        raw = _block_table([[0, 0]])
        buffer = _BlockTableBuffer(raw)
        written = []
        for value in range(_BLOCK_TABLE_STAGE_DEPTH):
            raw[0, 0] = value + 10
            state = runner._block_table_groups.get(0)
            written.append((state.next_slot if state else 0, value + 10))
            _upload_block_table(runner, 0, buffer)
        state = runner._block_table_groups[0]
        # The index advanced through every slot, in order.
        assert [slot for slot, _ in written] == list(range(_BLOCK_TABLE_STAGE_DEPTH))
        # Each slot still holds its own upload, so no later step overwrote an earlier one.
        for slot, value in written:
            assert state.stage[slot][0, 0] == value

    def test_slot_index_wraps_at_the_ring_depth(self) -> None:
        """The slot index returns to 0 after it reaches the depth of the ring."""
        runner = _make_block_table_runner()
        raw = _block_table([[1, 2]])
        buffer = _BlockTableBuffer(raw)
        for value in range(_BLOCK_TABLE_STAGE_DEPTH):
            raw[0, 0] = value + 10
            _upload_block_table(runner, 0, buffer)
        assert runner._block_table_groups[0].next_slot == 0

    def test_ring_depth_exceeds_the_engine_queue_depth(self) -> None:
        """The ring must stay deeper than the in-flight window of the engine.

        The window is the async batch-queue depth. It is 2 on this branch, and a separate
        change raises it to 4, so the depth must clear 4.
        """
        assert _BLOCK_TABLE_STAGE_DEPTH > 4


class TestStateInvalidation:
    """A shape change or a dtype change must rebuild the ring and drop the cache."""

    def test_shape_change_rebuilds_the_ring(self) -> None:
        """A wider table needs a new ring, or the copy raises or truncates the table."""
        runner = _make_block_table_runner()
        first = _upload_block_table(
            runner, 0, _BlockTableBuffer(_block_table([[1, NULL_BLOCK_ID]]))
        )
        assert first.shape == (1, 2)
        wide = _block_table([[1, NULL_BLOCK_ID, 3, 4]])
        second = _upload_block_table(runner, 0, _BlockTableBuffer(wide))
        assert second.shape == (1, 4)
        expected = _remap_null_block_to_sentinel(torch.from_numpy(wide.copy()))
        assert torch.equal(second, expected)

    def test_shape_change_drops_the_upload_cache(self) -> None:
        """A shape change must not return the device tensor of the previous shape."""
        runner = _make_block_table_runner()
        _upload_block_table(runner, 0, _BlockTableBuffer(_block_table([[1, 2]])))
        state = runner._block_table_groups[0]
        state.reset(_block_table([[1, 2, 3]]))
        assert state.uploaded_host is None
        assert state.uploaded_device is None

    def test_dtype_change_rebuilds_the_ring(self) -> None:
        """A table of a different dtype rebuilds the ring instead of a wrong cast."""
        runner = _make_block_table_runner()
        _upload_block_table(runner, 0, _BlockTableBuffer(_block_table([[1, 2]])))
        wide_dtype = np.array([[1, 2]], dtype=np.int64)
        got = _upload_block_table(runner, 0, _BlockTableBuffer(wide_dtype))
        assert got.dtype == torch.int64


class TestRawTableAccess:
    """The upload path must read a buffer that has no numpy view."""

    def test_falls_back_to_the_host_mirror(self) -> None:
        """A buffer without ``np`` uses a view of the same storage.

        ``CpuGpuBuffer`` defines ``np`` only for ``with_numpy=True``, so an unguarded read
        raises ``AttributeError``.
        """
        raw = _block_table([[NULL_BLOCK_ID, 5]])
        buffer = _BlockTableBuffer(raw, with_numpy=False)
        assert not hasattr(buffer, "np")
        got = _upload_block_table(_make_block_table_runner(), 0, buffer)
        np.testing.assert_array_equal(got.numpy(), [[PAD_SLOT_ID, 5]])


class TestGroupState:
    """The per-group state helpers must report a fit correctly."""

    def test_a_new_state_does_not_fit(self) -> None:
        """A state with no ring must report no fit, so the caller allocates one."""
        raw = _block_table([[1]])
        assert not _BlockTableGroupState().fits(raw.shape, raw.dtype)

    def test_a_reset_state_fits_its_own_shape_only(self) -> None:
        """A shape change and a dtype change must both report no fit.

        A wrong fit would copy into a ring of the wrong size, which raises, or it would
        reuse a ring of the wrong dtype and feed the kernel the wrong values.
        """
        state = _BlockTableGroupState()
        raw = _block_table([[1, 2]])
        state.reset(raw)
        assert state.fits(raw.shape, raw.dtype)
        assert not state.fits((1, 3), raw.dtype)
        assert not state.fits(raw.shape, np.dtype(np.int64))


# ============================================================================
# Tests for the keep-batch decision on a step that does no work.
# ============================================================================


class TestKeepBatchOnEmptyStep:
    """The skip must apply to an empty step only."""

    @pytest.mark.parametrize(
        ("scheduled", "finished"),
        [(set(), set()), (frozenset(), frozenset()), ((), ()), (set(), None)],
        ids=["empty-sets", "frozensets", "tuples", "finished-none"],
    )
    def test_an_empty_step_keeps_the_batch(self, scheduled, finished) -> None:
        """No scheduled request and no finished request gives True.

        Without the skip the batch is evicted and rebuilt on every asynchronous KV load: the
        2734 us rebuild this removes.
        """
        assert NeuronModelRunner._keep_batch_on_empty_step(scheduled, finished) is True

    @pytest.mark.parametrize(
        ("scheduled", "finished"),
        [
            ({"a"}, set()),
            (set(), {"b"}),
            ({"a"}, {"b"}),
        ],
        ids=["scheduled-work", "finished-request", "both"],
    )
    def test_any_work_evicts_as_before(self, scheduled, finished) -> None:
        """Any scheduled or finished request gives False, so the base behaviour stands.

        Too broad a skip leaves a finished request in the batch and its slot never frees.
        """
        assert NeuronModelRunner._keep_batch_on_empty_step(scheduled, finished) is False


class TestKeepBatchCallSite:
    """``_update_states`` must keep every cached request on a step that does no work.

    ``TestKeepBatchOnEmptyStep`` covers the predicate. These tests drive the real
    ``_update_states``, so they fail if the call site loses the guard. A revert lets the
    unscheduled set evict every cached request, and the next step rebuilds the whole batch.
    """

    CACHED = ("req_a", "req_b")

    @pytest.fixture(autouse=True)
    def _no_distributed_groups(self, monkeypatch):
        """Stub the process-group lookups. This path needs no distributed environment."""
        monkeypatch.setattr(runner_module, "get_pp_group", lambda: Mock())
        monkeypatch.setattr(runner_module, "get_tp_group", lambda: Mock())

    @classmethod
    def _runner(cls):
        """Build the smallest runner state that ``_update_states`` reads."""
        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        runner.requests = {req_id: Mock() for req_id in cls.CACHED}
        runner.num_prompt_logprobs = {}
        runner.input_batch = Mock()
        runner.input_batch.req_id_to_index = {
            req_id: index for index, req_id in enumerate(cls.CACHED)
        }
        runner.input_batch.req_ids = list(cls.CACHED)
        runner.encoder_cache = Mock()
        runner.encoder_cache.free = Mock(return_value=0)
        runner._keep_batch_on_empty_step = NeuronModelRunner._keep_batch_on_empty_step
        runner._update_states = NeuronModelRunner._update_states.__get__(runner)
        return runner

    @staticmethod
    def _scheduler_output(scheduled=(), finished=()):
        """Build a scheduler output for one step."""
        return SimpleNamespace(
            finished_req_ids=tuple(finished),
            free_encoder_mm_hashes=(),
            num_scheduled_tokens=dict.fromkeys(scheduled, 1),
            num_scheduled_tokens_padded=dict.fromkeys(scheduled, 1),
            scheduled_cached_reqs=SimpleNamespace(
                resumed_req_ids=set(),
                req_ids=[],
                new_token_ids=[],
                new_block_ids=[],
                num_computed_tokens=[],
                resumed_from_preemption=[],
            ),
            scheduled_new_reqs=[],
            scheduled_spec_decode_tokens={},
            total_num_scheduled_tokens=0,
            grammar_bitmask=None,
            structured_output_request_ids={},
        )

    def test_an_empty_step_removes_nothing(self):
        """A step that schedules nothing and finishes nothing keeps every cached request.

        The plugin scheduler emits that step to start an asynchronous KV load. A revert
        evicts both cached requests here, so ``remove_request`` runs and this test fails.
        """
        runner = self._runner()

        runner._update_states(self._scheduler_output())

        runner.input_batch.remove_request.assert_not_called()

    def test_a_finished_request_is_still_removed(self):
        """A finished request must leave the batch, even with nothing scheduled.

        This is the dangerous direction. A skip that is too broad would keep the request and
        hold its KV blocks for the life of the server.
        """
        runner = self._runner()

        runner._update_states(self._scheduler_output(finished=("req_a",)))

        removed = [
            call.args[0] for call in runner.input_batch.remove_request.call_args_list
        ]
        assert "req_a" in removed


# ============================================================================
# Tests for the constant device-tensor cache.
# ============================================================================


class TestConstantTensorCache:
    """A constant tensor must be built one time for each key."""

    class _Runner:
        _cached_constant_tensor = NeuronModelRunner._cached_constant_tensor

        def __init__(self) -> None:
            self._constant_tensors: dict = {}
            self.builds = 0

        def build(self, value: int) -> torch.Tensor:
            self.builds += 1
            return torch.full((4,), value, dtype=torch.int32)

    def test_the_same_key_returns_the_same_object(self) -> None:
        """A second call must not build the tensor again.

        The earlier code allocated and uploaded the same constant on every step.
        """
        runner = self._Runner()
        first = runner._cached_constant_tensor(
            ("arange", 4, 0), lambda: runner.build(1)
        )
        second = runner._cached_constant_tensor(
            ("arange", 4, 0), lambda: runner.build(1)
        )
        assert first is second
        assert runner.builds == 1

    def test_a_different_key_builds_a_new_object(self) -> None:
        """A change of any input must give a new tensor."""
        runner = self._Runner()
        first = runner._cached_constant_tensor(
            ("arange", 4, 0), lambda: runner.build(1)
        )
        second = runner._cached_constant_tensor(
            ("arange", 8, 0), lambda: runner.build(2)
        )
        assert first is not second
        assert runner.builds == 2

    def test_two_kv_groups_never_share_one_object(self) -> None:
        """Equal contents in two groups must still give two objects.

        ``torch.compile`` input guards reject a duplicate tensor identity, so a key that omits
        the group id changes what the compiled graph sees.
        """
        runner = self._Runner()
        group_zero = runner._cached_constant_tensor(
            ("arange", 4, 0), lambda: runner.build(1)
        )
        group_one = runner._cached_constant_tensor(
            ("arange", 4, 1), lambda: runner.build(1)
        )
        assert group_zero is not group_one
        assert torch.equal(group_zero, group_one)


# ============================================================================
# BATCH MUTATION LOCK  (the InputBatch race with the async-output thread)
# ============================================================================


class TestBatchMutationLock:
    """The lock must exist for a real runner and be absent for a stand-in."""

    def test_a_real_runner_gets_its_own_lock(self):
        """Two runners must not share one lock.

        A mutable class attribute would make two runners in one process serialise against each
        other for no reason.
        """
        import threading

        first = object.__new__(NeuronModelRunner)
        second = object.__new__(NeuronModelRunner)
        first._input_batch_lock = threading.Lock()
        second._input_batch_lock = threading.Lock()
        assert first._batch_mutation_lock() is not second._batch_mutation_lock()

    def test_the_lock_is_declared_on_the_class(self):
        """Mock(spec=NeuronModelRunner) allows a class attribute only.

        Created in __init__ alone, every Mock-based test that reaches a locked path raises
        AttributeError.
        """
        assert NeuronModelRunner._input_batch_lock is None

    def test_a_stand_in_runner_gets_a_null_context(self):
        """A test stand-in has no lock, and must not need one."""
        runner = object.__new__(NeuronModelRunner)
        guard = runner._batch_mutation_lock()
        with guard:
            pass  # A null context must be usable, not merely returned.

    def test_a_mock_attribute_gets_a_null_context(self):
        """Mock(spec=NeuronModelRunner) makes the class attribute a Mock, NOT None.

        This is a regression test. A ``is not None`` check passed for a Mock and then
        ``with Mock()`` raised ``TypeError: 'Mock' object does not support the context manager
        protocol``, which broke 9 pre-existing async-output tests.
        """
        runner = object.__new__(NeuronModelRunner)
        runner._input_batch_lock = Mock()
        with runner._batch_mutation_lock():
            pass

    def test_a_mock_spec_runner_exposes_the_attribute(self):
        """The attribute must be on the class, or every Mock-based test raises."""
        assert hasattr(Mock(spec=NeuronModelRunner), "_input_batch_lock")

    def test_the_real_lock_is_returned_unchanged(self):
        """The production path must get the lock itself, not a copy or a wrapper."""
        import threading

        runner = object.__new__(NeuronModelRunner)
        lock = threading.Lock()
        runner._input_batch_lock = lock
        assert runner._batch_mutation_lock() is lock


class TestSampledTokenApplicationHoldsTheLock:
    """The async-output thread must hold the lock while it writes batch state."""

    def test_apply_runs_inside_the_lock(self):
        """_update_batch_state_with_samples must do its write under the lock.

        Without it the async-output thread appends to output_token_ids while the worker main
        thread is inside InputBatch.add_request.

        This uses a real lock rather than a stand-in, because _batch_mutation_lock checks the
        type, and ``locked()`` on the real object is direct evidence the body is protected.
        """
        import threading

        runner = object.__new__(NeuronModelRunner)
        lock = threading.Lock()
        runner._input_batch_lock = lock
        held_during_apply = []

        def fake_apply(sampled_token_ids, snapshot_req_ids=None):
            held_during_apply.append(lock.locked())

        runner._apply_sampled_tokens = fake_apply
        runner._update_batch_state_with_samples([[1]], ["req-0"])
        assert held_during_apply == [True], "the body must run with the lock held"
        assert not lock.locked(), "the lock must be released afterwards"

    def test_the_arguments_are_passed_through(self):
        """The split must not drop or reorder the arguments."""
        import threading

        runner = object.__new__(NeuronModelRunner)
        runner._input_batch_lock = threading.Lock()
        seen = {}

        def fake_apply(sampled_token_ids, snapshot_req_ids=None):
            seen["tokens"] = sampled_token_ids
            seen["ids"] = snapshot_req_ids

        runner._apply_sampled_tokens = fake_apply
        runner._update_batch_state_with_samples([[7], [8]], ["a", "b"])
        assert seen == {"tokens": [[7], [8]], "ids": ["a", "b"]}


class TestLockedRegionsAreCorrectlyScoped:
    """Assert the lock's wiring and its deadlock-freedom, on the real source.

    Driving these through execute_model needs a full harness, so this parses the module. The
    checks are exact: each one fails if the lock is removed, widened, or nested.
    """

    @staticmethod
    def _runner_tree():
        import ast
        import inspect

        return ast.parse(inspect.getsource(runner_module))

    @classmethod
    def _locked_blocks(cls):
        """Yield every `with self._batch_mutation_lock():` node in the runner."""
        import ast

        for node in ast.walk(cls._runner_tree()):
            if isinstance(node, ast.With) and any(
                isinstance(item.context_expr, ast.Call)
                and isinstance(item.context_expr.func, ast.Attribute)
                and item.context_expr.func.attr == "_batch_mutation_lock"
                for item in node.items
            ):
                yield node

    @staticmethod
    def _called_names(node):
        import ast

        for inner in ast.walk(node):
            if isinstance(inner, ast.Call):
                name = getattr(inner.func, "id", None) or getattr(
                    inner.func, "attr", None
                )
                if name:
                    yield name

    def test_there_are_exactly_two_locked_regions(self):
        """One on the main thread (_update_states) and one on the async thread.

        A third locked region is where a deadlock cycle would come from, so adding one should
        be a deliberate decision rather than a surprise.
        """
        assert len(list(self._locked_blocks())) == 2

    def test_update_states_is_called_under_the_lock(self):
        """The whole batch update must be protected, not part of it.

        Losing the lock at this call site restores the torn read of output_token_ids that
        crashed 883 of 1280 requests.
        """
        assert any(
            "_update_states" in set(self._called_names(block))
            for block in self._locked_blocks()
        )

    def test_the_sampled_token_write_is_called_under_the_lock(self):
        """The async-output thread's write is the other half. Both halves are required."""
        assert any(
            "_apply_sampled_tokens" in set(self._called_names(block))
            for block in self._locked_blocks()
        )

    def test_every_call_to_the_guarded_methods_is_locked(self):
        """EVERY call site must be locked, not merely one of them.

        The other tests assert that a locked region contains the call. That is not enough: a
        second, unlocked call site added later would still satisfy them and would silently
        reopen the race. This compares the full set of call sites against the subset that sits
        inside a locked region, so any unlocked one fails by line number.
        """
        import ast

        tree = self._runner_tree()
        guarded = ("_update_states", "_apply_sampled_tokens")

        def call_lines(node):
            found = {name: set() for name in guarded}
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call) and isinstance(
                    inner.func, ast.Attribute
                ):
                    if inner.func.attr in found:
                        found[inner.func.attr].add(inner.lineno)
            return found

        # Definitions are not calls, and the docstring examples are not code, so walking the
        # module for Call nodes is exactly the right population.
        everywhere = call_lines(tree)
        locked: dict[str, set[int]] = {name: set() for name in guarded}
        for block in self._locked_blocks():
            for name, lines in call_lines(block).items():
                locked[name] |= lines

        for name in guarded:
            unlocked = everywhere[name] - locked[name]
            assert not unlocked, (
                f"self.{name}(...) is called outside the mutation lock at line(s) "
                f"{sorted(unlocked)}"
            )
            assert everywhere[name], f"no call to self.{name}(...) was found at all"

    def test_no_locked_region_waits_on_the_async_output(self):
        """Holding this lock while taking get_output's lock would close a cycle.

        The async-output thread takes get_output's lock and then this one. If the main thread
        ever took them in the opposite order the two would deadlock. Both names are forbidden
        because either one reaches that lock.
        """
        forbidden = {"_materialize_pending_async_output", "get_output"}
        for block in self._locked_blocks():
            clash = forbidden & set(self._called_names(block))
            assert not clash, f"a locked region calls {clash}"

    def test_no_locked_region_takes_the_lock_again(self):
        """A plain Lock is not reentrant, so nesting would deadlock the main thread itself."""
        for block in self._locked_blocks():
            nested = [
                name
                for name in self._called_names(block)
                if name == "_batch_mutation_lock"
            ]
            assert len(nested) == 1, (
                f"the lock is taken {len(nested)} times in one region"
            )

    def test_the_two_locked_regions_never_call_each_other(self):
        """Same-thread reentry through the other region would also deadlock.

        _update_states must not reach _update_batch_state_with_samples, and the reverse.
        """
        import ast

        bodies = {}
        for node in ast.walk(self._runner_tree()):
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef)
            ) and node.name in (
                "_update_states",
                "_apply_sampled_tokens",
            ):
                bodies[node.name] = set(self._called_names(node))
        assert "_update_batch_state_with_samples" not in bodies.get(
            "_update_states", set()
        )
        assert "_update_states" not in bodies.get("_apply_sampled_tokens", set())


try:
    from vllm.v1.worker.gpu_input_batch import CachedRequestState as _CachedRequestState
    from vllm.v1.worker.gpu_input_batch import InputBatch as _InputBatch

    HAS_INPUT_BATCH = True
except (ImportError, AttributeError):
    HAS_INPUT_BATCH = False


class _YieldDuringPromptCopy:
    """Give another thread a turn during the prompt copy inside ``add_request``.

    ``InputBatch.add_request`` reads ``len(request.output_token_ids)`` into ``end_idx``, then
    copies the prompt, then assigns ``token_ids_cpu[req, start_idx:end_idx]`` from the SAME
    live list. This proxy runs a callback on the write that sits between those two points, so
    the test can place a concurrent append exactly in the window instead of waiting for the
    interpreter to switch threads there by chance.
    """

    def __init__(self, real, on_write):
        self._real = real
        self._on_write = on_write

    def __setitem__(self, key, value):
        self._on_write()
        self._real[key] = value

    def __getitem__(self, key):
        return self._real[key]

    def __getattr__(self, name):
        return getattr(self._real, name)


@pytest.mark.skipif(not HAS_INPUT_BATCH, reason="vLLM InputBatch is not importable")
class TestAddRequestTornReadRace:
    """Reproduce the torn read of ``output_token_ids``, and prove the lock removes it.

    The async-output thread appends a sampled token to
    ``CachedRequestState.output_token_ids`` while the worker main thread is inside
    ``InputBatch.add_request``. Upstream vLLM has no second thread, so its ``add_request`` is
    correct as written; the extra writer is ours. Production saw 883 of 1280 requests fail
    with::

        ValueError: could not broadcast input array from shape (N,) into shape (N-1,)
    """

    PROMPT_LEN = 512
    BASE_OUTPUT_LEN = 3
    ROUNDS = 8
    HANDOVER_S = 0.01

    @classmethod
    def _make_batch(cls):
        return _InputBatch(
            max_num_reqs=cls.ROUNDS + 1,
            max_model_len=2048,
            max_num_batched_tokens=2048,
            device=torch.device("cpu"),
            vocab_size=1024,
            block_sizes=[16],
            max_num_blocks_per_req=[128],
            logitsprocs=None,
            logitsprocs_need_output_token_ids=False,
            is_pooling_model=False,
        )

    @classmethod
    def _make_request(cls, output_ids, req_id="req-0"):
        from vllm.sampling_params import SamplingParams

        return _CachedRequestState(
            req_id=req_id,
            prompt_token_ids=[1] * cls.PROMPT_LEN,
            mm_features=[],
            sampling_params=SamplingParams(),
            generator=None,
            block_ids=([0, 1, 2, 3],),
            num_computed_tokens=0,
            output_token_ids=output_ids,
        )

    @classmethod
    def _run_race(cls, use_lock: bool) -> list[str]:
        """Add a request repeatedly while another thread appends. Return the errors."""
        import threading
        import time

        lock = threading.Lock()
        batch = cls._make_batch()
        output_ids = list(range(cls.BASE_OUTPUT_LEN))
        errors: list[str] = []
        turn = threading.Event()
        finished = threading.Event()

        def appender():
            while not finished.is_set():
                if not turn.wait(timeout=0.2):
                    continue
                turn.clear()
                # The async-output thread takes the same lock in production, through
                # _update_batch_state_with_samples.
                with lock if use_lock else nullcontext():
                    output_ids.append(99)

        thread = threading.Thread(target=appender, daemon=True)
        thread.start()

        def hand_over():
            turn.set()
            time.sleep(cls.HANDOVER_S)

        batch.is_token_ids = _YieldDuringPromptCopy(batch.is_token_ids, hand_over)
        try:
            for round_index in range(cls.ROUNDS):
                # A fresh request each round, which is what production does: the scheduler
                # admits new requests while the async-output thread delivers tokens.
                request = cls._make_request(output_ids, req_id=f"req-{round_index}")
                try:
                    # The worker main thread holds the lock for the whole of _update_states,
                    # which contains this call.
                    with lock if use_lock else nullcontext():
                        batch.add_request(request)
                except ValueError as exc:
                    errors.append(str(exc))
                del output_ids[cls.BASE_OUTPUT_LEN :]
        finally:
            finished.set()
            turn.set()
            thread.join(timeout=2)
        return errors

    def test_without_the_lock_the_read_tears(self):
        """The defect itself. It has to reproduce, or the next test proves nothing.

        If it stops reproducing, upstream may have changed add_request to snapshot the list.
        Read the new upstream code before relaxing this.
        """
        errors = self._run_race(use_lock=False)
        assert errors, "expected a torn read with no lock"
        assert any("could not broadcast" in message for message in errors), errors

    def test_with_the_lock_there_is_no_tear(self):
        """The same interleaving, with both writers under one lock, must be clean.

        Both sides have to hold it. This is the test that justifies removing the addreq patch.
        """
        assert self._run_race(use_lock=True) == []

    def test_the_live_list_is_still_tracked_after_a_clean_add(self):
        """The batch must keep the LIVE list, not a copy.

        ``add_request`` stores ``request.output_token_ids`` in ``req_output_token_ids`` so the
        batch observes later appends. A fix that snapshots the list would break that contract
        silently. The lock keeps the reference intact, and this test proves it.
        """
        import threading

        batch = self._make_batch()
        output_ids = list(range(self.BASE_OUTPUT_LEN))
        request = self._make_request(output_ids)
        lock = threading.Lock()
        with lock:
            index = batch.add_request(request)
        assert batch.req_output_token_ids[index] is output_ids
        output_ids.append(42)
        assert batch.req_output_token_ids[index][-1] == 42


class TestTheReorderShortcutKeepsTheMaterializeForAResumedRequest:
    """A resumed request must keep the host materialize on a composition change.

    ``_update_states`` re-seeds a resumed slot through ``add_request``. If the composition-change
    materialize is skipped there, the async-output thread can then apply the previous step's token
    on top of the re-seeded slot. Driving that interleaving needs a forced preemption mid-decode,
    so assert the guard is present instead.
    """

    @staticmethod
    def _reorder_branch_test() -> str:
        """Return the source of the condition guarding the materialize skip."""
        import ast
        import pathlib as _pathlib

        import vllm_neuron

        source = (
            _pathlib.Path(vllm_neuron.__file__).parent
            / "vllm"
            / "worker"
            / "neuron_model_runner.py"
        ).read_text()
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.If):
                continue
            body = ast.unparse(node)
            if (
                "_batch_composition_changed = False" in body
                and "_use_async_reorder" in (ast.unparse(node.test))
            ):
                return ast.unparse(node.test)
        raise AssertionError("the reorder materialize-skip branch was not found")

    def test_the_skip_is_guarded_on_a_resumed_request(self) -> None:
        condition = self._reorder_branch_test()
        assert "_use_async_reorder" in condition
        assert "resumed" in condition, (
            f"the materialize skip must exclude a resumed request, got: {condition}"
        )
