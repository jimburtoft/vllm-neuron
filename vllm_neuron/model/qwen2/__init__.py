# SPDX-License-Identifier: Apache-2.0
"""Qwen2 / Qwen2.5 (dense) on the Llama 3 implementation.

``Qwen2ForCausalLM`` has the Llama architecture (GQA attention, default RoPE,
RMSNorm, SiLU-gated MLP) plus a bias on the Q, K and V projections. HF
``Qwen2Attention`` always creates these biases (``bias=True``) and the O
projection has none, so the config carries no ``attention_bias`` field; this
factory sets it before building the Llama 3 model, which then fuses the three
biases next to the fused QKV weight.

Not supported: sliding-window attention (``use_sliding_window: true``), rope
scaling other than the Llama 3 / default types (e.g. YaRN for 128k context).
"""

import copy

from transformers import PretrainedConfig

from vllm_neuron.model.llama3.factory import LlamaForCausalLM
from vllm_neuron.model.neuron_config import NeuronConfig


class Qwen2ForCausalLM(LlamaForCausalLM):
    """Factory: validate the Qwen2 config, then build the Llama 3 model with QKV bias."""

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ):
        hf_config = copy.deepcopy(hf_config)
        hf_config.attention_bias = True
        # Qwen2 configs carry no head_dim; LlamaConfig's dataclass default (64)
        # would win over the hidden_size / num_heads derivation (128 for 7B).
        if getattr(hf_config, "head_dim", None) is None:
            hf_config.head_dim = hf_config.hidden_size // hf_config.num_attention_heads
        return super()._select_implementation(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        if getattr(hf_config, "use_sliding_window", False):
            raise NotImplementedError(
                "Qwen2ForCausalLM with use_sliding_window=true is not supported: "
                "the Neuron Qwen2 path uses full attention only."
            )
        rope = getattr(hf_config, "rope_scaling", None) or {}
        rope_type = rope.get("rope_type", rope.get("type")) if rope else None
        if rope_type not in (None, "default"):
            raise NotImplementedError(
                f"Qwen2ForCausalLM rope_scaling type {rope_type!r} is not supported."
            )
        if getattr(hf_config, "num_attention_heads", 0) % getattr(
            hf_config, "num_key_value_heads", 1
        ):
            raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")
        super()._validate_config(hf_config, neuron_config)
