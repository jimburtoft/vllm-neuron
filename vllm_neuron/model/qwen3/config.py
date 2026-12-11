# SPDX-License-Identifier: Apache-2.0
"""
Qwen3 Config
============

<-- MODEL-SPECIFIC: All fields in this config are Qwen3-specific.
Qwen3-32B: 64 layers, 64 Q heads / 8 KV heads, head_dim=128, hidden=5120.
Key differences from Llama:
  - QK-norm applied per-head (q_norm / k_norm on head_dim)
  - Standard RoPE (no Llama3-style scaling)
  - rope_theta = 1_000_000
  - tie_word_embeddings varies: False on 8B+, True on 0.6B/1.7B/4B
  - no sliding window for the 32B dense variant (use_sliding_window=False)
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.config_utils import hoist_rope_parameters
from vllm_neuron.model.neuron_config import NeuronConfig


@dataclass
class Qwen3Config:
    # <-- MODEL-SPECIFIC: Qwen3-32B architecture parameters
    vocab_size: int = 151936
    hidden_size: int = 5120
    intermediate_size: int = 25600
    num_hidden_layers: int = 64
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 40960
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    rope_scaling: dict | None = None
    tie_word_embeddings: bool = False
    torch_dtype: torch.dtype = torch.bfloat16

    # Framework config
    neuron_config: NeuronConfig | None = None

    def __post_init__(self):
        if self.head_dim is None:
            self.head_dim = self.hidden_size // self.num_attention_heads

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            if hasattr(hf_config, "torch_dtype") and hf_config.torch_dtype is not None:
                config_dict["torch_dtype"] = hf_config.torch_dtype
        else:
            config_dict = hf_config

        config_dict = hoist_rope_parameters(config_dict)
        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)


@dataclass
class DFlashConfig(Qwen3Config):
    """
    Config for z-lab DFlash checkpoints using the Qwen3-based drafter architecture.
    Reference checkpoint: z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat
    """

    # Drafter Qwen3 architecture params
    vocab_size: int = 128256
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    attention_bias: bool = False

    # DFlash params
    block_size: int = 10
    mask_token_id: int | None = 128002
    target_layer_ids: list[int] = field(default_factory=lambda: [1, 8, 15, 22, 29])

    # Target hidden layout (set by the proposer from the target model).
    # ``hidden_size`` is the target's padded hidden size; the draft checkpoint
    # holds ``unpadded_hidden_size`` columns. ``target_hidden_pad_groups`` is
    # the padding layout (1: tail pad; >1: deinterleaved, see
    # ``llama3.eagle3_model.to_target_hidden_layout``).
    unpadded_hidden_size: int | None = None
    target_hidden_pad_groups: int = 1

    # Per-layer attention of the draft block (see layer_attention).
    layer_types: list[str] | None = None
    sliding_window: int | None = None
    dflash_config: dict | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.unpadded_hidden_size is None:
            self.unpadded_hidden_size = self.hidden_size

    @property
    def hidden_is_padded(self) -> bool:
        """Whether the draft runs at a padded hidden size (target padding)."""
        return self.hidden_size != self.unpadded_hidden_size

    def layer_attention(self, layer_idx: int) -> tuple[int | None, bool]:
        """Return ``(sliding_window, causal)`` of draft layer ``layer_idx``.

        Same rules as upstream vLLM ``_resolve_layer_attention``
        (``qwen3_dflash.py``) and the Hugging Face DFlash reference:

        * A ``sliding_attention`` layer attends to the context keys in
          ``(p - sliding_window, p]`` of query position ``p`` and is causal
          inside the draft block.
        * A ``full_attention`` layer attends to all context keys and to the
          full draft block (bidirectional).
        * ``dflash_config.use_swa`` makes every layer sliding when
          ``layer_types`` has no sliding layer. ``dflash_config.swa_window_size``
          overrides ``sliding_window``. ``dflash_config.causal`` overrides the
          causality of all layers.

        Without ``layer_types`` and ``use_swa`` every layer is full and
        non-causal (the earlier DFlash drafts).

        Example:
            >>> cfg = DFlashConfig(
            ...     layer_types=["sliding_attention", "full_attention"],
            ...     sliding_window=2048,
            ... )
            >>> cfg.layer_attention(0), cfg.layer_attention(1)
            ((2048, True), (None, False))
        """
        dflash = self.dflash_config or {}
        layer_types = self.layer_types
        use_swa = bool(dflash.get("use_swa", False))
        any_sliding = layer_types is not None and any(
            t == "sliding_attention" for t in layer_types
        )
        if layer_types is None or (use_swa and not any_sliding):
            is_sliding = use_swa
        else:
            is_sliding = layer_types[layer_idx] == "sliding_attention"

        window = None
        if is_sliding:
            window = dflash.get("swa_window_size", self.sliding_window)
            if window is None:
                raise ValueError(
                    "DFlash sliding attention needs a window size. Set "
                    "dflash_config.swa_window_size or sliding_window."
                )

        causal = dflash.get("causal")
        if causal is None:
            causal = (
                layer_types is not None
                and layer_types[layer_idx] == "sliding_attention"
            )
        return window, bool(causal)

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
            if getattr(hf_config, "torch_dtype", None) is not None:
                config_dict["torch_dtype"] = hf_config.torch_dtype
        else:
            config_dict = dict(hf_config)

        nested = config_dict.get("dflash_config", {}) or {}

        if "block_size" not in config_dict and "block_size" not in nested:
            raise ValueError(
                "DFlash draft config must define block_size either directly "
                "or in dflash_config"
            )

        for key in ("block_size", "mask_token_id", "target_layer_ids"):
            if key in nested:
                config_dict[key] = nested[key]

        # Keep the RoPE scaling of the draft (e.g. YaRN for the GPT-OSS
        # drafts). Unsupported types raise in the draft's rotary embedding.
        from vllm_neuron.model.rope_utils import SUPPORTED_ROPE_TYPES

        config_dict = hoist_rope_parameters(config_dict, SUPPORTED_ROPE_TYPES)
        config_dict.pop("rope_parameters", None)
        return super().from_configs(config_dict, neuron_config)
