# SPDX-License-Identifier: Apache-2.0
"""Factory for SOV-Transcribe (``SovereignAITranscribeForConditionalGeneration``).

The plugin registry registers this class for the HF architecture name. The
vLLM serving layer reads the multimodal processor and the transcription class
methods from it, so this class:

* registers the vendored SOV-Transcribe processor (``processing.py``), so the
  prompt and the token layout match the model's own vLLM plugin,
* has the ``SupportsMultiModal`` and ``SupportsTranscription`` markers,
* owns the encoder budget and the encoder-cache layout (classmethods).

``from_configs`` returns the BF16 implementation in ``model_bf16``.

Encoder buckets count 30-second windows. ``encoder_graph_shapes`` entries are
``[375, num_windows]``: the platform turns them into the window buckets.
"""

import math

import torch
import torch.nn as nn
from transformers import PretrainedConfig
from vllm.model_executor.models.interfaces import (
    SupportsMultiModal,
    SupportsTranscription,
)
from vllm.multimodal import MULTIMODAL_REGISTRY

from vllm_neuron.model.interfaces import (
    SupportsEncoderBudget,
    SupportsEncoderCacheLayout,
)
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

from .config import tokens_per_window
from .processing import (
    SovereignAITranscribeDummyInputsBuilder,
    SovereignAITranscribeMultiModalProcessor,
    SovereignAITranscribeProcessingInfo,
    SovereignAITranscribeTranscriptionMixin,
)


@MULTIMODAL_REGISTRY.register_processor(
    SovereignAITranscribeMultiModalProcessor,
    info=SovereignAITranscribeProcessingInfo,
    dummy_inputs=SovereignAITranscribeDummyInputsBuilder,
)
class SovereignAITranscribeForConditionalGeneration(
    SovereignAITranscribeTranscriptionMixin,
    nn.Module,
    SupportsMultiModal,
    SupportsTranscription,
    SupportsEncoderBudget,
    SupportsEncoderCacheLayout,
):
    """Factory that validates the config and selects the SOV-Transcribe implementation."""

    supports_transcription_only = False
    # Packed prefill (vllm_neuron/vllm/core/packed_prefill.py): the Gemma4
    # prefill attention takes the segment bounds and its MoE masks the padding
    # by packed_real_tokens.
    supports_packed_prefill = True
    # Same as the Gemma4 factory: segmented prefill reads an FP8 KV cache in torch.
    segmented_prefill_reads_fp8_kv: bool = True

    def __init__(
        self,
        hf_config: PretrainedConfig = None,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
        *,
        vllm_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self._model = (
            self._select_implementation(
                hf_config, text_neuron_config, encoder_neuron_config
            )
            if hf_config is not None
            else None
        )

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, *args, **kwargs):
        return self._model(input_ids, positions, *args, **kwargs)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Protocol stub for the VllmModel interface."""
        raise NotImplementedError("Use from_configs() to create the model.")

    def compute_logits(self, hidden_states):
        """Protocol stub for the VllmModelForTextGeneration interface."""
        raise NotImplementedError("Use from_configs() to create the model.")

    def embed_multimodal(self, **kwargs):
        """Protocol stub for the SupportsMultiModal interface."""
        raise NotImplementedError("Use from_configs() to create the model.")

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> nn.Module:
        return cls._select_implementation(
            hf_config, text_neuron_config or neuron_config, encoder_neuron_config
        )

    @classmethod
    def _select_implementation(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None,
        encoder_neuron_config: EncoderNeuronConfig | None,
    ) -> nn.Module:
        cls._validate_config(hf_config, text_neuron_config, encoder_neuron_config)

        from .model_bf16 import SovTranscribeForConditionalGeneration as Model

        return Model.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            encoder_neuron_config=encoder_neuron_config,
        )

    @classmethod
    def _validate_config(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig | None,
        encoder_neuron_config: EncoderNeuronConfig | None,
    ) -> None:
        from vllm_neuron.model.gemma4.factory import Gemma4ForConditionalGeneration

        Gemma4ForConditionalGeneration._validate_config(hf_config, text_neuron_config)
        quantization = text_neuron_config.quantization if text_neuron_config else None
        if quantization not in (None, "bf16"):
            raise ValueError(
                f"SOV-Transcribe does not support quantization {quantization!r}. "
                "Use None or 'bf16'."
            )
        if encoder_neuron_config is None:
            return
        per_window = tokens_per_window(hf_config)
        block = encoder_neuron_config.encoder_attention_block_size
        if block != per_window:
            raise ValueError(
                f"SOV-Transcribe encoder graphs have block size {block}. Set "
                f"encoder_graph_shapes to [[{per_window}, num_windows], ...]: one "
                f"block is one 30-second window of {per_window} audio tokens."
            )

    # ── SupportsEncoderBudget ─────────────────────────────────────────────
    @classmethod
    def get_max_encoder_embed_budget(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ) -> int | None:
        # embed_multimodal encodes a clip that is longer than the largest
        # window bucket in more than one encoder run, so the step budget is not
        # capped at one bucket. A clip of 20 windows (10 min) is one item of
        # 7500 embeds, and the scheduler must admit it in one step.
        return None

    # ── SupportsEncoderCacheLayout ────────────────────────────────────────
    @classmethod
    def get_encoder_cache_block_size(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
    ) -> int:
        # Default: one block is one window (375 rows), so a clip of W windows
        # owns W blocks and the cache bookkeeping has few entries. A smaller
        # value must divide 375 (1, 3, 5, 15, 25, 75, 125).
        per_window = tokens_per_window(hf_config)
        block_size = encoder_neuron_config.encoder_cache_block_size
        if block_size is None:
            return per_window
        if block_size < 1 or per_window % block_size != 0:
            raise ValueError(
                f"encoder_cache_block_size={block_size} must divide the "
                f"{per_window} audio tokens of one window. Use {per_window} or 1."
            )
        return block_size

    @classmethod
    def get_encoder_cache_blocks_needed(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig,
        encoder_cache_size: int,
    ) -> int:
        block_size = cls.get_encoder_cache_block_size(hf_config, encoder_neuron_config)
        return math.ceil(encoder_cache_size / block_size)
