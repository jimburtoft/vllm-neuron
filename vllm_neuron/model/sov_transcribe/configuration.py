# SPDX-License-Identifier: Apache-2.0
"""Hugging Face configuration of SOV-Transcribe (model_type ``sovereignai_transcribe``).

This is a copy of ``configuration.py`` of the model's own vLLM plugin
(``sov_transcribe_vllm``). The Neuron plugin must not depend on that plugin, so
the class is vendored here. ``register_config()`` registers it with
``transformers.AutoConfig``, so that vLLM reads the checkpoint config without
``trust_remote_code``.
"""

from typing import Any

import transformers

MODEL_TYPE = "sovereignai_transcribe"
ARCHITECTURE = "SovereignAITranscribeForConditionalGeneration"


class SovereignAITranscribeConfig(transformers.PreTrainedConfig):
    r"""Configuration of ``SovereignAITranscribeForConditionalGeneration``.

    A Whisper encoder, a projector that stacks ``downsample_factor`` encoder
    frames, and a Gemma 4 decoder.

    Args:
        audio_config: Configuration of the Whisper encoder (a ``WhisperConfig``).
        text_config: Configuration of the decoder (a Gemma 4 text config).
        downsample_factor: Encoder frames stacked into one projector input.
            Each 30-second window gives
            ``max_source_positions // downsample_factor`` audio embeddings.
        audio_token_id: Token id of the audio placeholder ``<|audio|>``.
        router_dtype: ``"float32"`` runs the decoder MoE routers in FP32.
    """

    model_type = MODEL_TYPE
    sub_configs = {
        "audio_config": transformers.AutoConfig,
        "text_config": transformers.AutoConfig,
    }

    audio_config: transformers.PreTrainedConfig
    text_config: transformers.PreTrainedConfig

    def __init__(
        self,
        audio_config: dict[str, Any] | transformers.PreTrainedConfig | None = None,
        text_config: dict[str, Any] | transformers.PreTrainedConfig | None = None,
        downsample_factor: int = 4,
        audio_token_id: int | None = None,
        router_dtype: str | None = None,
        **kwargs,
    ):
        self.audio_config = _sub_config(audio_config, "whisper")
        self.text_config = _sub_config(text_config, "gemma4_text")
        self.downsample_factor = downsample_factor
        self.audio_token_id = audio_token_id
        self.router_dtype = router_dtype
        if self.audio_config.max_source_positions % downsample_factor:
            raise ValueError(
                "The Whisper window length must divide into complete stacked "
                "frames. Set downsample_factor to a divisor of "
                "max_source_positions."
            )
        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            kwargs.setdefault(key, getattr(self.text_config, key, None))
        super().__init__(**kwargs)

    def get_text_config(self, *args, **kwargs) -> transformers.PreTrainedConfig:
        return self.text_config


def _sub_config(
    value: dict[str, Any] | transformers.PreTrainedConfig | None, model_type: str
) -> transformers.PreTrainedConfig:
    if isinstance(value, transformers.PreTrainedConfig):
        return value
    value = dict(value or {})
    return transformers.CONFIG_MAPPING[value.pop("model_type", model_type)](**value)


def register_config() -> None:
    """Register the config class with AutoConfig. Repeated calls do nothing.

    A transformers or vLLM release that knows the model type keeps its own class.

    Example:
        >>> register_config()  # doctest: +SKIP
    """
    from transformers import CONFIG_MAPPING

    if MODEL_TYPE in CONFIG_MAPPING:
        return
    transformers.AutoConfig.register(MODEL_TYPE, SovereignAITranscribeConfig)
