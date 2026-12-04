# SPDX-License-Identifier: Apache-2.0
"""
Gemma4 Config
======================

Model-specific config adapter for the Gemma4 text decoder: 31B and the
E-variants (E4B).

Architecture highlights (31B values; E4B in brackets):
  - Heterogeneous layers: SWA (head_dim=256, 16 KV heads) and Global
    (head_dim=512, 4 KV heads)
  - attention_k_eq_v on global layers (V copies K, no v_proj in checkpoint)
  - QK normalization (RMSNorm), V normalization (RMSNorm without learnable scale)
  - layer_scalar per layer (learned multiplicative factor)
  - final_logit_softcapping = 30.0
  - Partial RoPE for global layers (factor=0.25)
  - GeGLU activation (gelu_pytorch_tanh)
  - Scaled embeddings (multiply by sqrt(hidden_size))
  - 4 norms per layer
  - tie_word_embeddings=True
  - vocab_size=262144

E-variants add two features (both off for 31B):
  - Per-layer input embeddings (PLE): ``hidden_size_per_layer_input`` > 0. A
    second embedding table ``[vocab_size_per_layer_input, L * P]`` plus a
    context projection feed a gated residual into every decoder layer.
  - KV sharing: the last ``num_kv_shared_layers`` layers compute only Q. Each
    reads the K/V of the last non-shared layer of its own type
    (``kv_source_layer``), as in HF ``store_full_length_kv``.

HF config nests text parameters under text_config. This config class
extracts them to top-level for convenience.

The full-attention (global) layers use their own head dim and KV head count.
``from_configs`` derives these two values from the HF config the same way
transformers does. See :func:`derive_global_attention_geometry`.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig


_DEFAULT_GLOBAL_HEAD_DIM = 512
_DEFAULT_NUM_GLOBAL_KEY_VALUE_HEADS = 4


def derive_global_attention_geometry(config_dict: dict) -> tuple[int, int]:
    """Return ``(global_head_dim, num_global_key_value_heads)`` for a Gemma4 config.

    transformers ``Gemma4TextConfig.__post_init__`` reads the ``global_head_dim``
    (default 512) and ``num_global_key_value_heads`` (default ``None``) keys and
    writes them as ``per_layer_config`` overrides for every ``full_attention``
    layer. A ``None`` KV override means the global layers use the model-wide
    ``num_key_value_heads``. ``to_dict()`` drops the two input keys and keeps
    only ``per_layer_config``, with the layer index as a string key.

    ``config_dict`` is the flat text config (the ``text_config`` fields at top
    level). This function reads the sources in this order:

    1. ``per_layer_config`` overrides of a ``full_attention`` layer.
    2. The ``global_head_dim`` / ``num_global_key_value_heads`` keys.
    3. The model-wide ``num_key_value_heads`` when ``per_layer_config`` names a
       full-attention layer without a KV override.
    4. The Gemma4-31B defaults 512 / 4.
    """
    layer_types = config_dict.get("layer_types") or []
    global_indices = {
        idx
        for idx, layer_type in enumerate(layer_types)
        if layer_type == "full_attention"
    }

    head_dim = None
    num_kv_heads = None
    saw_global_override = False
    per_layer_config = config_dict.get("per_layer_config") or {}
    for layer_key, overrides in per_layer_config.items():
        try:
            layer_idx = int(layer_key)
        except (TypeError, ValueError):
            continue
        if global_indices and layer_idx not in global_indices:
            continue
        if not isinstance(overrides, dict):
            overrides = vars(overrides)
        saw_global_override = True
        if head_dim is None and overrides.get("head_dim") is not None:
            head_dim = int(overrides["head_dim"])
        if num_kv_heads is None and overrides.get("num_key_value_heads") is not None:
            num_kv_heads = int(overrides["num_key_value_heads"])

    if head_dim is None and config_dict.get("global_head_dim") is not None:
        head_dim = int(config_dict["global_head_dim"])
    # transformers applies num_global_key_value_heads only when
    # attention_k_eq_v is set (an absent flag counts as set). With
    # attention_k_eq_v False (Gemma4 E2B/E4B) the global layers keep the
    # model-wide num_key_value_heads, whatever num_global_key_value_heads says.
    k_eq_v = config_dict.get("attention_k_eq_v", True)
    if (
        num_kv_heads is None
        and not saw_global_override
        and k_eq_v
        and config_dict.get("num_global_key_value_heads") is not None
    ):
        num_kv_heads = int(config_dict["num_global_key_value_heads"])
    if (
        num_kv_heads is None
        and not saw_global_override
        and not k_eq_v
        and config_dict.get("num_key_value_heads") is not None
    ):
        num_kv_heads = int(config_dict["num_key_value_heads"])

    if head_dim is None:
        head_dim = _DEFAULT_GLOBAL_HEAD_DIM
    if num_kv_heads is None:
        if saw_global_override and config_dict.get("num_key_value_heads") is not None:
            num_kv_heads = int(config_dict["num_key_value_heads"])
        else:
            num_kv_heads = _DEFAULT_NUM_GLOBAL_KEY_VALUE_HEADS
    return head_dim, num_kv_heads


@dataclass
class Gemma4Config:
    vocab_size: int = 262144
    hidden_size: int = 5376
    intermediate_size: int = 21504
    num_hidden_layers: int = 60
    num_attention_heads: int = 32
    num_key_value_heads: int = 16  # SWA layers
    head_dim: int = 256  # SWA layers
    global_head_dim: int = _DEFAULT_GLOBAL_HEAD_DIM  # Global layers
    num_global_key_value_heads: int = (
        _DEFAULT_NUM_GLOBAL_KEY_VALUE_HEADS  # Global layers
    )
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-6
    sliding_window: int | None = 1024
    final_logit_softcapping: float = 30.0
    attention_k_eq_v: bool = True
    tie_word_embeddings: bool = True
    # E-variant per-layer input embeddings (PLE). 0 disables PLE (31B).
    hidden_size_per_layer_input: int = 0
    vocab_size_per_layer_input: int | None = None
    # E-variant KV sharing: the last num_kv_shared_layers layers reuse K/V.
    num_kv_shared_layers: int = 0
    torch_dtype: torch.dtype = torch.bfloat16

    # MoE block (Gemma4-26B-A4B): every layer adds a routed expert MLP to the
    # dense MLP. Absent from dense checkpoints.
    enable_moe_block: bool = False
    num_experts: int | None = None
    top_k_experts: int | None = None
    moe_intermediate_size: int | None = None

    # Per-layer type list: "sliding_attention" or "full_attention"
    layer_types: list[str] = field(default_factory=list)

    # RoPE parameters per layer type
    rope_parameters: dict = field(
        default_factory=lambda: {
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
            },
            "sliding_attention": {
                "rope_theta": 10000.0,
            },
        }
    )

    # Framework config
    neuron_config: NeuronConfig | None = None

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

        # Gemma4 nests text params under text_config
        text_config = config_dict.get("text_config", {})
        if isinstance(text_config, dict):
            for k, v in text_config.items():
                if k not in config_dict:
                    config_dict[k] = v

        # transformers serializes the architectural sliding window. It halves the
        # window only for ``use_bidirectional_attention == "all"`` and restores
        # the value in ``to_dict()``. Keep the value as is.

        (
            config_dict["global_head_dim"],
            config_dict["num_global_key_value_heads"],
        ) = derive_global_attention_geometry(config_dict)

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered_dict = {k: v for k, v in config_dict.items() if k in field_names}

        if "torch_dtype" in filtered_dict and isinstance(
            filtered_dict["torch_dtype"], str
        ):
            filtered_dict["torch_dtype"] = getattr(torch, filtered_dict["torch_dtype"])

        if neuron_config is not None:
            filtered_dict["neuron_config"] = neuron_config

        return cls(**filtered_dict)

    def get_layer_head_dim(self, layer_idx: int) -> int:
        if self.layer_types[layer_idx] == "full_attention":
            return self.global_head_dim
        return self.head_dim

    def get_layer_num_kv_heads(self, layer_idx: int) -> int:
        if self.layer_types[layer_idx] == "full_attention":
            return self.num_global_key_value_heads
        return self.num_key_value_heads

    def get_layer_rope_theta(self, layer_idx: int) -> float:
        layer_type = self.layer_types[layer_idx]
        params = self.rope_parameters.get(layer_type, {})
        if layer_type == "full_attention":
            return params.get("rope_theta", 1000000.0)
        return params.get("rope_theta", 10000.0)

    def get_layer_partial_rotary_factor(self, layer_idx: int) -> float:
        layer_type = self.layer_types[layer_idx]
        if layer_type == "full_attention":
            params = self.rope_parameters.get("full_attention", {})
            return params.get("partial_rotary_factor", 0.25)
        return 1.0

    def is_global_layer(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == "full_attention"

    @property
    def has_per_layer_inputs(self) -> bool:
        return bool(self.hidden_size_per_layer_input)

    @property
    def first_kv_shared_layer_idx(self) -> int:
        """Index of the first KV-shared layer, or num_hidden_layers when none."""
        return self.num_hidden_layers - (self.num_kv_shared_layers or 0)

    def is_kv_shared_layer(self, layer_idx: int) -> bool:
        """Whether ``layer_idx`` reuses another layer's K/V (HF ``is_kv_shared_layer``)."""
        first = self.first_kv_shared_layer_idx
        return bool(self.num_kv_shared_layers) and 0 < first <= layer_idx

    def kv_source_layer(self, layer_idx: int) -> int:
        """The layer whose K/V cache ``layer_idx`` reads.

        A non-shared layer reads its own cache. A shared layer reads the last
        non-shared layer of its own type, which is the layer HF marks
        ``store_full_length_kv`` (E4B: sliding -> 22, full -> 23).
        """
        if not self.is_kv_shared_layer(layer_idx):
            return layer_idx
        prev = self.layer_types[: self.first_kv_shared_layer_idx]
        layer_type = self.layer_types[layer_idx]
        if layer_type not in prev:
            raise ValueError(
                f"KV-shared layer {layer_idx} ({layer_type}) has no earlier "
                f"non-shared layer of the same type to read K/V from"
            )
        return len(prev) - 1 - prev[::-1].index(layer_type)

    def stores_shared_kv(self, layer_idx: int) -> bool:
        """Whether a later KV-shared layer reads this layer's K/V."""
        if not self.num_kv_shared_layers or self.is_kv_shared_layer(layer_idx):
            return False
        return any(
            self.kv_source_layer(j) == layer_idx
            for j in range(self.first_kv_shared_layer_idx, self.num_hidden_layers)
        )


@dataclass
class Gemma4AssistantConfig(Gemma4Config):
    """Config adapter for the Gemma4 Assistant (MTP draft/assistant head).

    The assistant is the Multi-Token-Prediction draft head that pairs with a
    full Gemma4 target model for speculative decoding. Its own hyper-parameters
    live in the nested ``text_config`` (a ``gemma4_text`` config, 4 tiny layers,
    hidden 1024), while the top-level config adds the MTP-specific fields.

    Key structural facts (see modeling_gemma4_assistant.py):
      - ``num_kv_shared_layers == num_hidden_layers`` => ALL layers pull K/V from
        the target model's cache (drafter has no k/v projections).
      - ``backbone_hidden_size`` is the TARGET model's hidden dim. The drafter's
        ``pre_projection`` maps ``2 * backbone_hidden_size -> hidden_size`` and
        ``post_projection`` maps ``hidden_size -> backbone_hidden_size``.
      - ``use_ordered_embeddings`` selects the masked-centroid logit head; for the
        31B assistant it is False, so a plain (tied) lm_head is used.
    """

    # Assistant / MTP-specific fields (top-level in HF config)
    backbone_hidden_size: int = 5376
    use_ordered_embeddings: bool = False
    num_centroids: int = 2048
    centroid_intermediate_top_k: int = 32

    @classmethod
    def from_configs(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig = None
    ):
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                config_dict = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            config_dict = hf_config.to_dict()
        else:
            config_dict = dict(hf_config)

        # Capture assistant-level fields before they are shadowed by text merge.
        assistant_fields = {
            "backbone_hidden_size": config_dict.get("backbone_hidden_size", 5376),
            "use_ordered_embeddings": config_dict.get("use_ordered_embeddings", False),
            "num_centroids": config_dict.get("num_centroids", 2048),
            "centroid_intermediate_top_k": config_dict.get(
                "centroid_intermediate_top_k", 32
            ),
        }

        text_config = config_dict.get("text_config", {})
        if not isinstance(text_config, dict):
            text_config = text_config.to_dict()

        # Build the flattened dict the base Gemma4Config expects: text fields at
        # top level, plus a torch_dtype resolved from either config level.
        merged = dict(text_config)
        # transformers v5 stores the dtype under "dtype"; older configs used
        # "torch_dtype". Accept either, from either config level.
        resolved_dtype = (
            text_config.get("torch_dtype")
            or text_config.get("dtype")
            or config_dict.get("torch_dtype")
            or config_dict.get("dtype")
            or "bfloat16"
        )
        merged.setdefault("torch_dtype", resolved_dtype)
        merged.update(assistant_fields)
        # The assistant is always dense (validate_architecture enforces this).
        merged["enable_moe_block"] = False
        # The global layers keep their own head dim and KV head count, as for
        # the target. The E4B assistant has num_global_key_value_heads null and
        # attention_k_eq_v False, so its global layers use 2 KV heads.
        (
            merged["global_head_dim"],
            merged["num_global_key_value_heads"],
        ) = derive_global_attention_geometry(merged)

        field_names = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in merged.items() if k in field_names}

        if isinstance(filtered.get("torch_dtype"), str):
            filtered["torch_dtype"] = getattr(torch, filtered["torch_dtype"])

        if neuron_config is not None:
            filtered["neuron_config"] = neuron_config

        return cls(**filtered)
