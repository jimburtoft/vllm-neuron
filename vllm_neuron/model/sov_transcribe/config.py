# SPDX-License-Identifier: Apache-2.0
"""Neuron-side configuration of the SOV-Transcribe audio encoder and projector.

The text decoder uses ``vllm_neuron.model.gemma4.config.Gemma4Config``. Its
``from_configs`` already flattens ``text_config``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import EncoderNeuronConfig

# Default token id of the audio placeholder ``<|audio|>``.
DEFAULT_AUDIO_TOKEN_ID = 258881


@dataclass
class SovTranscribeAudioConfig:
    """Whisper encoder and projector dimensions.

    One 30-second window is ``num_mel_bins x mel_frames`` mel features. The
    encoder gives ``max_source_positions`` frames. The projector stacks
    ``downsample_factor`` frames and gives ``tokens_per_window`` embeddings of
    ``text_hidden_size``.
    """

    d_model: int = 1280
    encoder_layers: int = 32
    encoder_attention_heads: int = 20
    encoder_ffn_dim: int = 5120
    num_mel_bins: int = 128
    max_source_positions: int = 1500
    downsample_factor: int = 4
    text_hidden_size: int = 2816
    audio_token_id: int = DEFAULT_AUDIO_TOKEN_ID
    torch_dtype: torch.dtype = torch.bfloat16
    neuron_config: EncoderNeuronConfig | None = None

    @property
    def mel_frames(self) -> int:
        """Mel frames in one window (two per encoder frame, stride-2 conv)."""
        return 2 * self.max_source_positions

    @property
    def tokens_per_window(self) -> int:
        """Audio embeddings in one window (375 for Whisper large-v3)."""
        return self.max_source_positions // self.downsample_factor

    @classmethod
    def from_hf_config(
        cls,
        hf_config: PretrainedConfig,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ) -> "SovTranscribeAudioConfig":
        audio = hf_config.audio_config
        text = hf_config.get_text_config()
        dtype = getattr(hf_config, "torch_dtype", None) or torch.bfloat16
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        factor = int(getattr(hf_config, "downsample_factor", 4))
        if audio.max_source_positions % factor:
            raise ValueError(
                f"max_source_positions={audio.max_source_positions} is not a "
                f"multiple of downsample_factor={factor}. Use a checkpoint with "
                "whole stacked frames."
            )
        return cls(
            d_model=audio.d_model,
            encoder_layers=audio.encoder_layers,
            encoder_attention_heads=audio.encoder_attention_heads,
            encoder_ffn_dim=audio.encoder_ffn_dim,
            num_mel_bins=audio.num_mel_bins,
            max_source_positions=audio.max_source_positions,
            downsample_factor=factor,
            text_hidden_size=text.hidden_size,
            audio_token_id=getattr(hf_config, "audio_token_id", None)
            or DEFAULT_AUDIO_TOKEN_ID,
            torch_dtype=dtype,
            neuron_config=encoder_neuron_config,
        )


def tokens_per_window(hf_config: PretrainedConfig) -> int:
    """Return the audio embeddings of one 30-second window.

    Example:
        >>> # tokens_per_window(sov_hf_config) -> 375
    """
    return hf_config.audio_config.max_source_positions // int(
        getattr(hf_config, "downsample_factor", 4)
    )
