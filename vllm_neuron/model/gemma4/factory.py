# SPDX-License-Identifier: Apache-2.0
"""Factory for Gemma4 model selection based on platform and configuration."""

import os

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.model_executor.models.gemma4_mm import (
    Gemma4DummyInputsBuilder,
    Gemma4MultiModalProcessor,
    Gemma4ProcessingInfo,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig


# A DI decode engine (KV consumer) accepts multimodal embedding inputs by vLLM
# design, so it builds the multimodal budget, which needs the processor of the
# architecture. Register the upstream processor. A text-only server (every
# --limit-mm-per-prompt at 0) still runs in text-only mode.
@MULTIMODAL_REGISTRY.register_processor(
    Gemma4MultiModalProcessor,
    info=Gemma4ProcessingInfo,
    dummy_inputs=Gemma4DummyInputsBuilder,
)
class Gemma4ForConditionalGeneration(nn.Module):
    """Factory that validates config and selects the appropriate Gemma4 implementation.

    Registered as Gemma4ForConditionalGeneration to match the HuggingFace
    architecture name. Only the text decoder is implemented; vision encoder
    weights are skipped during loading.

    Implements the VllmModel protocol stubs so that vLLM's ModelRegistry
    recognizes this as a text generation model during architecture validation.
    The actual model implementation lives in model.py; the factory delegates
    to it via from_configs().
    """

    # Segmented prefill in model.py does not use ``attention_segmented_cte``.
    # It gathers the prior K/V blocks from the paged cache and dequantizes an
    # FP8 cache in torch before ``NF.flash_attention``, so a standard 4-D FP8
    # KV cache is readable without ``neuron_config.fp8_packed_kv``. The model
    # runner reads this flag before it rejects non-packed FP8 with
    # ``kv_segment_size_buckets``.
    segmented_prefill_reads_fp8_kv: bool = True

    def __init__(
        self,
        hf_config: PretrainedConfig = None,
        neuron_config: NeuronConfig | None = None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hf_config is not None:
            self._model = self._select_implementation(hf_config, neuron_config)
        else:
            self._model = None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *args,
        **kwargs,
    ):
        return self._model(input_ids, positions, *args, **kwargs)

    @property
    def swa_min_kernel_block_len(self) -> int:
        """Runner hook: SWA read-frame alignment (see Gemma4ForCausalLM)."""
        return self._model.swa_min_kernel_block_len

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Protocol stub for VllmModel interface."""
        raise NotImplementedError("Use from_configs() to create the model.")

    def compute_logits(self, hidden_states):
        """Protocol stub for VllmModelForTextGeneration interface."""
        raise NotImplementedError("Use from_configs() to create the model.")

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        effective_config = text_neuron_config or neuron_config
        return cls._select_implementation(hf_config, effective_config)

    @classmethod
    def _select_implementation(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> nn.Module:
        cls._validate_config(hf_config, neuron_config)

        from .model import Gemma4ForCausalLM as Model

        return Model.from_configs(hf_config, neuron_config)

    @classmethod
    def _validate_config(
        cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None
    ) -> None:
        # Reject the text-config features that model.py does not implement. A
        # double-wide MLP would otherwise load half of each weight with no shape
        # error. A MoE block (enable_moe_block, Gemma4-26B-A4B) is served by
        # Gemma4MoE in model.py.
        text_config = (
            hf_config.get_text_config()
            if hasattr(hf_config, "get_text_config")
            else hf_config
        )
        for flag in ("use_double_wide_mlp",):
            if getattr(text_config, flag, False):
                raise NotImplementedError(
                    f"The Gemma4 text decoder does not support {flag}=True. "
                    "Use a checkpoint without this feature."
                )
