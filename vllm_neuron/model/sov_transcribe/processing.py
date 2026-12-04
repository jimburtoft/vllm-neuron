# SPDX-License-Identifier: Apache-2.0
"""Multimodal processor and transcription prompt of SOV-Transcribe.

This code is copied from ``model.py`` of the model's own vLLM 0.32 plugin
(``sov_transcribe_vllm``), so the prompt and the token layout are byte-identical
to that plugin. The Neuron plugin must not depend on that plugin, so the code
is vendored here. Do not change the prompt logic here. Change it in the source
plugin first.

Layout: the processor pads each clip to whole 30-second windows. It extracts
the Whisper features over the full waveform, then splits them into one
``[128, 3000]`` row per window. The ``<|audio|>`` marker of the prompt becomes
``<|audio>`` + ``375 * W`` x ``<|audio|>`` + ``<audio|>``. The embeddings
replace the ``<|audio|>`` rows only.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Any, Literal, cast

import numpy as np
import torch
from transformers import BatchFeature, WhisperFeatureExtractor
from vllm.config import ModelConfig, SpeechToTextConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.config.speech_to_text import SpeechToTextParams
from vllm.inputs import MultiModalDataDict, PromptType, TokensPrompt
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems, MultiModalDataParser
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.tokenizers import cached_tokenizer_from_config
from vllm.transformers_utils.processor import cached_feature_extractor_from_config
from vllm.utils.tensor_schema import TensorSchema, TensorShape

from vllm_neuron import envs

from .configuration import SovereignAITranscribeConfig

AUDIO_PLACEHOLDER = "<|audio|>"
AUDIO_BEGIN = "<|audio>"
AUDIO_END = "<audio|>"
# Default longest audio used to profile memory, unless --limit-mm-per-prompt
# sets an audio length.
_DEFAULT_MAX_AUDIO_DURATION_S = 1800.0
# Prompt tokens kept free beside the longest dummy audio.
_DUMMY_TEXT_TOKEN_RESERVE = 256
# Context kept free for the transcript of each second of audio.
_TRANSCRIPT_TOKENS_PER_S = 4.0
# The model card's verbatim instruction, used when a transcription request has
# no prompt.
_TRANSCRIPTION_PROMPT = (
    "Transcribe the audio verbatim, outputting only spoken words in sequence."
)
# The longest audio the model transcribes at once (the model card's limit:
# single passes over longer audio can skip or repeat passages);
# /v1/audio/transcriptions splits longer audio at quiet points.
_MAX_TRANSCRIPTION_CLIP_S = 30 * 60
# The languages of the model card.
ISO639_1_SUPPORTED_LANGS = {
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "nl": "Dutch",
    "pt": "Portuguese",
}


def _tokens_per_window(config: SovereignAITranscribeConfig) -> int:
    """Audio embeddings per 30-second Whisper window (375 for Whisper)."""
    return config.audio_config.max_source_positions // config.downsample_factor


def _num_windows(feature_extractor: WhisperFeatureExtractor, num_samples: int) -> int:
    return max(1, math.ceil(num_samples / feature_extractor.n_samples))


def _fast_mel_supported(feature_extractor: WhisperFeatureExtractor) -> bool:
    """Return whether ``_fast_log_mel`` reproduces this feature extractor."""
    return (
        getattr(feature_extractor, "n_fft", None) == 400
        and getattr(feature_extractor, "hop_length", None) == 160
        and getattr(feature_extractor, "padding_value", 0.0) == 0.0
        and not getattr(feature_extractor, "dither", 0.0)
        and getattr(feature_extractor, "mel_filters", None) is not None
    )


def _fast_log_mel(
    feature_extractor: WhisperFeatureExtractor, audio: np.ndarray, count: int
) -> torch.Tensor:
    """Whisper log-mel of ``audio`` padded to ``count`` windows, ``(mel bins, frames)``.

    The result is equal to the feature extractor's output. The extractor pads the
    clip with zeros to whole windows and runs the STFT over all of it. A frame
    whose window holds only padding has zero power, so its log-mel is the clamp
    floor ``log10(1e-10)``. This function computes the STFT only over the frames
    that touch real samples and fills the other frames with that constant before
    the per-recording normalization (``max - 8``, then ``(x + 4) / 4``).
    """
    n_fft = feature_extractor.n_fft
    hop = feature_extractor.hop_length
    total = count * feature_extractor.n_samples
    num_frames = total // hop  # the extractor drops the last STFT frame
    real = min(num_frames, audio.shape[0] // hop + 4)
    length = min(total, real * hop + n_fft)
    wave = np.zeros(length, dtype=np.float32)
    wave[: audio.shape[0]] = audio
    window = torch.hann_window(n_fft)
    stft = torch.stft(
        torch.from_numpy(wave), n_fft, hop, window=window, return_complex=True
    )
    power = stft.abs() ** 2
    power = power[:, :-1] if length == total else power[:, :real]
    mel_filters = torch.from_numpy(np.asarray(feature_extractor.mel_filters)).float()
    log_mel = torch.clamp(mel_filters.T @ power.contiguous(), min=1e-10).log10()
    out = torch.empty(mel_filters.shape[1], num_frames, dtype=torch.float32)
    out[:, :real] = log_mel[:, :real]
    out[:, real:] = math.log10(1e-10)
    out = torch.maximum(out, out.max() - 8.0)
    return (out + 4.0) / 4.0


def _window_features(
    feature_extractor: WhisperFeatureExtractor, audio: np.ndarray
) -> torch.Tensor:
    """Whisper features of one clip as ``(windows, mel bins, frames)``.

    The clip is padded to whole 30-second windows and its features are
    extracted over the full waveform before splitting it into windows, as in
    training: separate per-window STFTs would change the frames at window
    boundaries and Whisper's per-recording normalization.
    """
    audio = np.asarray(audio, dtype=np.float32).flatten()
    count = _num_windows(feature_extractor, audio.shape[0])
    if envs.VLLM_NEURON_SOV_TRANSCRIBE_FAST_MEL and _fast_mel_supported(
        feature_extractor
    ):
        features = _fast_log_mel(feature_extractor, audio, count)
        frames = feature_extractor.nb_max_frames
        return features.reshape(-1, count, frames).permute(1, 0, 2)
    features = feature_extractor(
        [audio],
        sampling_rate=feature_extractor.sampling_rate,
        padding="max_length",
        max_length=count * feature_extractor.n_samples,
        truncation=False,
        return_tensors="pt",
    )["input_features"][0]
    frames = feature_extractor.nb_max_frames
    return features.reshape(-1, count, frames).permute(1, 0, 2)


class SovereignAITranscribeAudioInputs(TensorSchema):
    """Dimensions:
    - w: Number of 30-second windows, over all audio clips
    - nmb: Number of mel bins
    - t: Mel frames per window
    - b: Number of audio clips
    """

    type: Literal["audio_features"] = "audio_features"
    input_features: Annotated[
        torch.Tensor | list[torch.Tensor], TensorShape("w", "nmb", "t")
    ]
    audio_num_windows: Annotated[torch.Tensor, TensorShape("b")]


class SovereignAITranscribeProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> SovereignAITranscribeConfig:
        # No type check: a transformers release with native support has its own
        # config class with the same fields.
        return self.ctx.get_hf_config()

    def get_feature_extractor(self) -> WhisperFeatureExtractor:
        return cached_feature_extractor_from_config(self.ctx.model_config)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        # The model was trained with one recording per prompt.
        return {"audio": 1}

    def get_data_parser(self) -> MultiModalDataParser:
        return MultiModalDataParser(
            target_sr=self.get_feature_extractor().sampling_rate, target_channels=1
        )

    def get_num_audio_tokens(self, num_samples: int) -> int:
        windows = _num_windows(self.get_feature_extractor(), num_samples)
        return windows * _tokens_per_window(self.get_hf_config())

    def get_max_audio_samples(
        self, seq_len: int, override_samples: int | None = None
    ) -> int:
        """Longest audio whose embeddings fit in ``seq_len`` beside a short prompt."""
        feature_extractor = self.get_feature_extractor()
        limit = int(
            override_samples
            or _DEFAULT_MAX_AUDIO_DURATION_S * feature_extractor.sampling_rate
        )
        per_window = _tokens_per_window(self.get_hf_config())
        fits = max(1, (seq_len - _DUMMY_TEXT_TOKEN_RESERVE) // per_window)
        return min(limit, fits * feature_extractor.n_samples)

    def get_audio_length_override(self) -> int | None:
        """The audio length set with ``--limit-mm-per-prompt``, in samples."""
        options = self.ctx.get_mm_config().limit_per_prompt.get("audio")
        return getattr(options, "length", None)

    def get_mm_max_tokens_per_item(
        self, seq_len: int, mm_counts: Mapping[str, int]
    ) -> Mapping[str, int]:
        samples = self.get_max_audio_samples(seq_len, self.get_audio_length_override())
        return {"audio": self.get_num_audio_tokens(samples)}


class SovereignAITranscribeDummyInputsBuilder(
    BaseDummyInputsBuilder[SovereignAITranscribeProcessingInfo]
):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return AUDIO_PLACEHOLDER * mm_counts.get("audio", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        audio_options = mm_options.get("audio") if mm_options else None
        override = getattr(audio_options, "length", None)
        if override is None:
            override = self.info.get_audio_length_override()
        return {
            "audio": self._get_dummy_audios(
                length=self.info.get_max_audio_samples(seq_len, override),
                num_audios=mm_counts.get("audio", 0),
            )
        }


class SovereignAITranscribeMultiModalProcessor(
    BaseMultiModalProcessor[SovereignAITranscribeProcessingInfo]
):
    def _call_hf_processor(
        self,
        hf_data: Mapping[str, object],
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        feature_extractor = self.info.get_feature_extractor()
        windows = [
            _window_features(feature_extractor, audio)
            for audio in cast(Iterable[Any], hf_data.get("audio", []))
        ]
        num_windows = [len(clip) for clip in windows]
        return BatchFeature(
            {
                "input_features": torch.cat(windows),
                "audio_num_windows": torch.tensor(num_windows, dtype=torch.long),
            }
        )

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        num_windows = hf_inputs.get("audio_num_windows", torch.zeros(0))
        return dict(
            input_features=MultiModalFieldConfig.flat_from_sizes("audio", num_windows),
            audio_num_windows=MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
        )

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        tokenizer = self.info.get_tokenizer()
        vocab = tokenizer.get_vocab()
        audio_id, begin_id, end_id = (
            vocab[AUDIO_PLACEHOLDER],
            vocab[AUDIO_BEGIN],
            vocab[AUDIO_END],
        )
        per_window = _tokens_per_window(self.info.get_hf_config())
        num_windows = out_mm_kwargs.get_data().get("audio_num_windows")
        counts = [] if num_windows is None else torch.as_tensor(num_windows).tolist()

        def get_replacement(item_idx: int) -> PromptUpdateDetails:
            tokens = [audio_id] * (int(counts[item_idx]) * per_window)
            return PromptUpdateDetails.select_token_id(
                [begin_id, *tokens, end_id], embed_token_id=audio_id
            )

        return [
            PromptReplacement(
                modality="audio", target=[audio_id], replacement=get_replacement
            )
        ]


class SovereignAITranscribeTranscriptionMixin:
    """Prompt methods of ``SupportsTranscription``, copied from the source plugin.

    The serving layer calls these class methods on the registered model class.
    They use the tokenizer and the configs only, not the model body.
    """

    supported_languages = ISO639_1_SUPPORTED_LANGS

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return AUDIO_PLACEHOLDER
        raise ValueError("Only audio modality is supported")

    @classmethod
    def get_speech_to_text_config(
        cls, model_config: ModelConfig, task_type: str
    ) -> SpeechToTextConfig:
        config = model_config.hf_config
        tokens_per_s = _tokens_per_window(config) / 30 + _TRANSCRIPT_TOKENS_PER_S
        fits_s = int(
            (model_config.max_model_len - _DUMMY_TEXT_TOKEN_RESERVE) / tokens_per_s
        )
        return SpeechToTextConfig(
            sample_rate=16_000,
            max_audio_clip_s=max(1, min(_MAX_TRANSCRIPTION_CLIP_S, fits_s)),
        )

    @classmethod
    def get_generation_prompt(cls, stt_params: SpeechToTextParams) -> PromptType:
        """The request's prompt (or the training instruction) and the audio in
        one user turn. The language is validated, not given to the model."""
        if stt_params.task_type != "transcribe":
            raise ValueError(
                f"SOV-Transcribe does not support task {stt_params.task_type!r}."
            )
        tokenizer = cached_tokenizer_from_config(stt_params.model_config)
        instruction = stt_params.request_prompt or _TRANSCRIPTION_PROMPT
        prompt = tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": instruction},
                        {"type": "audio"},
                    ],
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return TokensPrompt(
            prompt_token_ids=tokenizer.encode(prompt, add_special_tokens=False),
            multi_modal_data={
                "audio": (stt_params.audio, stt_params.stt_config.sample_rate)
            },
        )

    @classmethod
    def get_num_audio_tokens(
        cls,
        audio_duration_s: float,
        stt_config: SpeechToTextConfig,
        model_config: ModelConfig,
    ) -> int:
        windows = max(1, math.ceil(audio_duration_s / 30))
        return windows * _tokens_per_window(model_config.hf_config)
