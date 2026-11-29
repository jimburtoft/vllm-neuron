# SPDX-License-Identifier: Apache-2.0
"""Mock vLLM configs for the scheduler unit tests (subset of the neuron-staging
test/vllm_neuron/vllm/core/conftest.py helpers, which release 0.29 does not ship)."""

from dataclasses import dataclass
from unittest.mock import Mock


@dataclass
class MockSchedulerConfig:
    """Mock scheduler configuration."""

    max_num_seqs: int = 8
    max_num_batched_tokens: int = 2048
    max_num_scheduled_tokens: int = 2048
    max_model_len: int = 2048
    policy: str = "fcfs"
    enable_chunked_prefill: bool = True
    long_prefill_token_threshold: int = 0
    # Read by Scheduler.__init__. Defaults match upstream SchedulerConfig.
    long_prefill_token_threshold_adaptive: bool = False
    max_num_active_seqs: int | None = None
    scheduler_reserve_full_isl: bool = False
    max_num_partial_prefills: int = 1
    max_long_partial_prefills: int = 1
    max_num_encoder_input_tokens: int = 0
    disable_chunked_mm_input: bool = False
    disable_hybrid_kv_cache_manager: bool = False
    async_scheduling: bool = False
    encoder_cache_size: int = 0
    stream_interval: int = 0
    watermark: float = 0.0


def _make_mock_observability_config(**overrides):
    """Create a MagicMock observability_config with upstream defaults.

    Attributes the upstream Scheduler.__init__ reads are set to the values
    ObservabilityConfig declares, so a MagicMock's truthiness cannot flip a
    metrics path on.
    """
    from unittest.mock import MagicMock

    cfg = MagicMock()
    defaults = {
        "kv_cache_metrics": False,
        "kv_cache_metrics_sample": 0.01,
        "enable_mfu_metrics": False,
        "per_request_spec_decode_metrics": "none",
    }
    defaults.update(overrides)
    for k, v in defaults.items():
        setattr(cfg, k, v)
    return cfg


def _make_mock_model_config(**overrides):
    """Create a MagicMock model_config that auto-handles new upstream attributes.

    Uses MagicMock so any attribute added by future vLLM versions will
    return a MagicMock instead of raising AttributeError. Attributes that
    are validated or compared by the upstream Scheduler.__init__ are set
    to sensible defaults.
    """
    from unittest.mock import MagicMock

    cfg = MagicMock()
    defaults = {
        "max_model_len": 2048,
        "is_encoder_decoder": False,
        "is_multimodal_model": False,
        # Scheduler.__init__ reads this ModelConfig property; a MagicMock
        # attribute is truthy.
        "supports_multimodal_inputs": False,
        # vLLM 0.29 Scheduler.__init__ builds a routed-experts capturer when truthy.
        "enable_return_routed_experts": False,
        "uses_mrope": False,
    }
    defaults.update(overrides)
    for k, v in defaults.items():
        setattr(cfg, k, v)
    return cfg


def _make_mock_cache_config(**overrides):
    """Create a MagicMock cache_config.

    Attributes that are validated/compared in upstream Scheduler.__init__
    are set to sensible defaults.
    """
    import torch
    from unittest.mock import MagicMock

    cfg = MagicMock()
    defaults = {
        "block_size": 32,
        "num_gpu_blocks": 1000,
        "enable_prefix_caching": False,
        # Use torch.dtype directly to avoid string validation cascades
        # (cache_dtype="auto" requires model_config.dtype to also be valid)
        "cache_dtype": torch.bfloat16,
        "mamba_cache_mode": "none",
    }
    defaults.update(overrides)
    for k, v in defaults.items():
        setattr(cfg, k, v)
    return cfg


def _make_mock_vllm_config(**overrides):
    """Create a mock VllmConfig with sensible defaults.

    Returns a simple namespace-like object with all known attributes set.
    Unknown attributes return None (not Mock) to avoid arithmetic errors
    like 'Mock * Mock'.
    """

    class _MockVllmConfig:
        """Mock VllmConfig that returns None for unknown attributes."""

        def __getattr__(self, name):
            # Return None for any attribute not explicitly set.
            # This avoids MagicMock arithmetic errors (Mock * Mock)
            # and AttributeError for new upstream attributes.
            return None

    cfg = _MockVllmConfig()
    defaults = {
        "scheduler_config": MockSchedulerConfig(),
        "model_config": _make_mock_model_config(),
        "cache_config": _make_mock_cache_config(),
        "additional_config": {},
        "lora_config": None,
        "kv_events_config": None,
        "parallel_config": None,
        "speculative_config": None,
        "num_speculative_tokens": 0,
        # Scheduler.__init__ reads vllm_config.num_lookahead_tokens (0 when
        # speculative_config is None) and feeds it into allocate_slots
        # arithmetic, so None from __getattr__ breaks.
        "num_lookahead_tokens": 0,
        # Scheduler.__init__ reads num_prefill_lookahead_tokens and
        # aux_output_config.enabled; None breaks both.
        "num_prefill_lookahead_tokens": 0,
        "aux_output_config": Mock(enabled=False),
        "kv_transfer_config": None,
        "ec_transfer_config": None,
        "observability_config": None,
        # vLLM 0.27: Scheduler.__init__ calls
        # vllm_config.ec_manager_config.get_encoder_cache_manager_obj();
        # returning None selects the default EncoderCacheManager.
        "ec_manager_config": Mock(
            get_encoder_cache_manager_obj=Mock(return_value=None)
        ),
    }
    defaults.update(overrides)
    for k, v in defaults.items():
        object.__setattr__(cfg, k, v)
    return cfg


# Alias for backward compatibility — test files import this name directly
MockVllmConfig = _make_mock_vllm_config
