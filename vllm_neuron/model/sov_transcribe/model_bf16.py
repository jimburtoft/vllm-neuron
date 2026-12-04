# SPDX-License-Identifier: Apache-2.0
"""SOV-Transcribe composed model (BF16): Whisper audio tower + Gemma 4 decoder.

The text decoder is ``Gemma4ForCausalLM`` of ``vllm_neuron/model/gemma4``. This
class is a subclass of it, so the decoder code, the KV-cache spec, the sampler,
the MoE path and the Eagle3 / DFlash hooks are shared. The subclass adds:

* ``audio_tower`` (``SovTranscribeAudioTower``): the runner compiles it as the
  encoder graph. ``embed_multimodal`` runs it once for each step with new audio
  and it writes the projector output into the on-device encoder cache.
* The weight mappings of ``model.audio_tower.*`` and ``model.embed_audio.*``,
  so that one pipelined load reads the full checkpoint.

The prefill graph reads the encoder rows through ``encoder_embedding_buffer`` /
``encoder_slot_mapping`` and ``Gemma4Model`` scatters them into the
``<|audio|>`` rows after the ``sqrt(hidden_size)`` token-embedding scale.

Encoder cache layout: one cache block holds ``encoder_cache_block_size`` rows
(default 375, one 30-second window). Clip ``c`` of ``W_c`` windows owns
``W_c * 375 / block_size`` blocks. Encoder buckets count windows.
"""

from __future__ import annotations

import logging
import math
import time as _time

import torch
from torch import nn
from transformers import PretrainedConfig

from vllm_neuron.model.gemma4.config import Gemma4Config
from vllm_neuron.model.gemma4.model import Gemma4ForCausalLM
from vllm_neuron.model.interfaces import SupportsEncoderWarmup
from vllm_neuron.model.neuron_config import EncoderNeuronConfig, NeuronConfig

from .audio_encoder import (
    AUDIO_FP32_PARAM_SUFFIXES,
    SovTranscribeAudioTower,
    build_audio_weight_mappings,
)
from .config import SovTranscribeAudioConfig

logger = logging.getLogger(__name__)


from .audio_encoder import SHORT_FRAMES as _SHORT  # noqa: E402


def _short_fits(mel: torch.Tensor, frames: int) -> bool:
    """True when every mel frame past ``frames`` is the padding floor: the frame
    value of zero audio after the log-mel normalization is the per-recording
    minimum, so equality with the window minimum marks padding."""
    tail = mel[..., frames:]
    return bool((tail == mel.amin(dim=(-1, -2), keepdim=True)).all())


def pad_windows_to_dp(num_windows: int, dp_size: int) -> int:
    """Round a window count up to a multiple of the encoder DP degree.

    Example:
        >>> pad_windows_to_dp(5, 4)
        8
    """
    return -(-num_windows // dp_size) * dp_size


def select_window_bucket(num_windows: int, buckets: list[int], dp_size: int) -> int:
    """Return the smallest compiled window count that holds ``num_windows``.

    Each bucket is padded up to a multiple of ``dp_size``, as the compiled
    graph is. Return the largest bucket when none holds ``num_windows``; the
    caller then encodes the windows in more than one run.

    Example:
        >>> select_window_bucket(3, [1, 2, 4, 8], 1)
        4
    """
    padded = sorted(pad_windows_to_dp(b, dp_size) for b in buckets)
    for bucket in padded:
        if bucket >= num_windows:
            return bucket
    return padded[-1]


def compute_window_write_indices(
    window_rows: list[list[int] | None],
    tokens_per_window: int,
    cache_block_size: int,
    scratch_block_id: int,
) -> torch.Tensor:
    """Map each projector output row of a window batch to a flat cache row.

    Args:
        window_rows: One entry for each window of the batch. A real window
            gives the cache block ids of its ``tokens_per_window`` rows, in
            order. A pad window gives None.
        tokens_per_window: Rows that one window gives (375).
        cache_block_size: Rows in one encoder-cache block.
        scratch_block_id: The cache block that absorbs pad writes.

    Returns:
        ``[len(window_rows) * tokens_per_window]`` int64 flat cache rows.

    Example:
        >>> compute_window_write_indices([[4], None], 3, 3, 9).tolist()
        [12, 13, 14, 27, 28, 29]
    """
    j = torch.arange(tokens_per_window, dtype=torch.int64)
    scratch = scratch_block_id * cache_block_size + j % cache_block_size
    parts = []
    for blocks in window_rows:
        if blocks is None:
            parts.append(scratch)
            continue
        run = torch.as_tensor(blocks, dtype=torch.int64)
        parts.append(run[j // cache_block_size] * cache_block_size + j % cache_block_size)
    return torch.cat(parts)


class SovTranscribeForConditionalGeneration(Gemma4ForCausalLM, SupportsEncoderWarmup):
    """SOV-Transcribe: Whisper encoder + projector + Gemma 4 26B-A4B decoder.

    ``SupportsEncoderWarmup`` lets the shared encoder warmup compile the audio
    tower for each window bucket before the first request.

    DFlash target. The class inherits from ``Gemma4ForCausalLM``:

    * ``SupportsEagle3`` and ``set_aux_hidden_state_layers``: the decoder
      captures the input of each aux layer. The audio rows are in the residual
      stream before layer 0, so the captured states carry the audio, and the
      draft needs no audio input.
    * ``@async_speculative_decoding``: the epilogue appends the last accepted
      token on a verify step. This class does not override ``forward``.
    * ``model.embed_tokens`` and ``lm_head``: the DFlash draft aliases them
      (``DFlashQwen3ForCausalLM.alias_target_head``), because the draft
      checkpoint has neither. The draft embeds its block with the raw
      embedding rows, without the ``sqrt(hidden_size)`` scale, as the
      Hugging Face DFlash candidate generator does.

    The DFlash proposer gives the aux layers from the draft config
    (``dflash_aux_hidden_state_layers``). The default below is the same
    mapping for SOV-Transcribe-1-DFlash, for callers without a draft config.
    """

    # Target layers of SOV-Transcribe-1-DFlash (``dflash_config.target_layer_ids``),
    # in the Hugging Face convention: id ``i`` is the output of layer ``i``.
    DFLASH_TARGET_LAYER_IDS: tuple[int, ...] = (1, 6, 11, 17, 22, 27)

    # Bare flags, not the SupportsTranscription protocol: the factory class owns
    # the prompt methods, so this class only advertises the task.
    supports_transcription: bool = True
    supports_transcription_only: bool = False

    _fp32_param_suffixes = Gemma4ForCausalLM._fp32_param_suffixes + (
        AUDIO_FP32_PARAM_SUFFIXES
    )

    def __init__(
        self,
        config: Gemma4Config,
        audio_config: SovTranscribeAudioConfig | None = None,
    ):
        super().__init__(config)
        self.audio_config = audio_config
        nc = audio_config.neuron_config if audio_config is not None else None
        if nc is not None and (nc.mm_encoder_only or nc.mm_language_model_only):
            raise NotImplementedError(
                "SOV-Transcribe does not support disaggregated encoder pools. "
                "Remove mm_encoder_only and mm_language_model_only."
            )
        # Text-only serving (no encoder_neuron_config) builds no audio tower.
        self.audio_tower = (
            SovTranscribeAudioTower(audio_config) if nc is not None else None
        )

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        neuron_config: NeuronConfig | None = None,
        text_neuron_config: NeuronConfig | None = None,
        encoder_neuron_config: EncoderNeuronConfig | None = None,
    ):
        text_nc = text_neuron_config or neuron_config
        config = Gemma4Config.from_configs(hf_config, text_nc)
        audio_config = SovTranscribeAudioConfig.from_hf_config(
            hf_config, encoder_neuron_config
        )
        return cls(config, audio_config)

    # ------------------------------------------------------------------
    # DFlash / Eagle3 target
    # ------------------------------------------------------------------

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        """Return the capture layers of SOV-Transcribe-1-DFlash.

        The decoder captures the input of each layer, so HF id ``i`` maps to
        capture layer ``i + 1``. A decoder with fewer layers (a reduced test
        model) keeps the Gemma4 default.

        Example:
            >>> # 30-layer decoder: (2, 7, 12, 18, 23, 28)
        """
        layers = tuple(i + 1 for i in self.DFLASH_TARGET_LAYER_IDS)
        if max(layers) < len(self.model.layers):
            return layers
        return super().get_eagle3_default_aux_hidden_state_layers()

    def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:
        if self.model.aux_hidden_state_layers:
            return tuple(self.model.aux_hidden_state_layers)
        return self.get_eagle3_default_aux_hidden_state_layers()

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    def load_weights(self, checkpoint_path, device, cache_dir):
        super().load_weights(checkpoint_path, device, cache_dir)
        self._load_short_tail()

    def load_weights_lite(self, *args, **kwargs):
        out = super().load_weights_lite(*args, **kwargs)
        self._load_short_tail()
        return out

    def _load_short_tail(self):
        tower = self.audio_tower
        if tower is not None and hasattr(tower, "short_tail"):
            import os

            path = os.environ.get("VLLM_NEURON_SOV_TRANSCRIBE_SHORT_TAIL", "")
            if not path:
                raise ValueError(
                    "VLLM_NEURON_SOV_TRANSCRIBE_SHORT_FRAMES needs "
                    "VLLM_NEURON_SOV_TRANSCRIBE_SHORT_TAIL: a .pt file with the "
                    "[375, 2816] projector output of a silent window."
                )
            tail = torch.load(path, map_location="cpu").to(tower.short_tail.dtype)
            # The module may be on meta here; the runner's .to(device) moves buffers.
            tower.register_buffer("short_tail", tail.contiguous(), persistent=False)

    def _extra_weight_mappings(self) -> dict[str, str | list[str]]:
        if self.audio_tower is None:
            return {}
        return build_audio_weight_mappings(self.audio_config.encoder_layers)

    # ------------------------------------------------------------------
    # Encoder warmup (SupportsEncoderWarmup)
    # ------------------------------------------------------------------

    def get_encoder(self) -> nn.Module | None:
        """Return the audio tower. None on a text-only server."""
        return self.audio_tower

    def _dp_size(self) -> int:
        return self.audio_tower.dp_size if self.audio_tower is not None else 1

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Return shape-only audio tower inputs for one window bucket.

        ``bucket`` counts 30-second windows. ``write_indices`` is part of the
        inputs because ``embed_multimodal`` always passes it, so the warmup
        graph matches the serving call. The runner adds
        ``encoder_cache_buffer``.
        """
        ac = self.audio_config
        num_windows = pad_windows_to_dp(bucket, self._dp_size())
        frames = ac.mel_frames
        return {
            "input_features": torch.zeros(
                num_windows,
                ac.num_mel_bins,
                frames,
                dtype=ac.torch_dtype,
                device=device,
            ),
            "write_indices": torch.zeros(
                num_windows * ac.tokens_per_window, dtype=torch.int64, device=device
            ),
        }

    def extra_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> list[dict[str, torch.Tensor]]:
        """The short 1-window graph (VLLM_NEURON_SOV_TRANSCRIBE_SHORT_FRAMES):
        compiled and warmed up next to the full 1-window graph."""
        if not _SHORT or bucket != 1:
            return []
        ac = self.audio_config
        num_windows = pad_windows_to_dp(bucket, self._dp_size())
        return [{
            "input_features": torch.zeros(
                num_windows, ac.num_mel_bins, _SHORT, dtype=ac.torch_dtype, device=device
            ),
            "write_indices": torch.zeros(
                num_windows * ac.tokens_per_window, dtype=torch.int64, device=device
            ),
        }]

    # ------------------------------------------------------------------
    # Audio path
    # ------------------------------------------------------------------

    def embed_multimodal(
        self,
        input_features: torch.Tensor | list[torch.Tensor] | None = None,
        audio_num_windows: torch.Tensor | list | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode the audio clips of one step into the on-device encoder cache.

        Args:
            input_features: ``[sum_W, 128, 3000]`` mel features, one row per
                30-second window, concatenated over the clips (the processor's
                ``flat_from_sizes`` field), or a list of per-clip tensors.
            audio_num_windows: ``[num_clips]`` windows of each clip.
            encoder_cache: The runner's ``EncoderCacheBlocks``.
            mm_hashes: One identifier per clip, in clip order.
        """
        if input_features is None or audio_num_windows is None:
            raise ValueError(
                "SOV-Transcribe embed_multimodal received no input_features or "
                "audio_num_windows. Send the audio through the SOV-Transcribe "
                "multimodal processor."
            )
        if self.audio_tower is None:
            raise RuntimeError(
                "SOV-Transcribe received audio, but the server has no audio "
                "encoder. Set encoder_neuron_config in additional_config."
            )
        t_start = _time.perf_counter()
        ac = self.audio_config
        if isinstance(input_features, (list, tuple)):
            input_features = torch.cat(
                [f.reshape(-1, *f.shape[-2:]) for f in input_features]
            )
        counts = [int(n) for n in torch.as_tensor(audio_num_windows).flatten()]
        if mm_hashes is None or len(mm_hashes) != len(counts):
            raise ValueError(
                f"SOV-Transcribe embed_multimodal expects one mm_hash per clip: "
                f"{len(counts)} clips, "
                f"{0 if mm_hashes is None else len(mm_hashes)} hashes."
            )
        if input_features.shape[0] != sum(counts):
            raise ValueError(
                f"input_features has {input_features.shape[0]} windows, but "
                f"audio_num_windows gives {sum(counts)}."
            )

        per_window = ac.tokens_per_window
        block_size = encoder_cache.block_size
        if per_window % block_size != 0:
            raise ValueError(
                f"encoder_cache_block_size={block_size} does not divide the "
                f"{per_window} rows of one window. Use a divisor of {per_window}."
            )
        blocks_per_window = per_window // block_size

        # 1. Reserve the cache blocks of each clip. Each window owns a run of
        #    blocks_per_window full blocks.
        window_rows: list[list[int]] = []
        for mm_hash, num_windows in zip(mm_hashes, counts, strict=True):
            num_blocks = num_windows * blocks_per_window
            block_ids = encoder_cache.allocate(mm_hash, [block_size] * num_blocks)
            for w in range(num_windows):
                window_rows.append(
                    block_ids[w * blocks_per_window : (w + 1) * blocks_per_window]
                )

        # 2. Encode the windows in runs of one compiled bucket. Pad each run
        #    with zero windows that write to the scratch block.
        buckets = ac.neuron_config.num_encoder_input_buckets
        if not buckets:
            raise ValueError(
                "The audio encoder has no compiled graph. Set encoder_graph_shapes "
                "in encoder_neuron_config, for example [[375, 1], [375, 4]]."
            )
        dp_size = self._dp_size()
        device = next(self.audio_tower.parameters()).device
        total = len(window_rows)
        start = 0
        while start < total:
            bucket = select_window_bucket(total - start, buckets, dp_size)
            stop = min(total, start + bucket)
            mel = input_features[start:stop]
            pad = bucket - (stop - start)
            if pad:
                mel = torch.nn.functional.pad(mel, (0, 0, 0, 0, 0, pad))
            if _SHORT and bucket == pad_windows_to_dp(1, dp_size) and stop - start == 1 and _short_fits(mel, _SHORT):
                # APPROXIMATION: the audio ends within the first _SHORT frames;
                # run the short 1-window graph on those frames only
                # (audio_encoder.SHORT_FRAMES). Longer clips keep the full graph.
                mel = mel[..., :_SHORT].contiguous()
            rows = window_rows[start:stop] + [None] * pad
            write_indices = compute_window_write_indices(
                rows, per_window, block_size, encoder_cache.scratch_block_id
            )
            # Cast on the source device first. A combined device and dtype .to()
            # on Neuron raises "Expected self.dtype() == dst.dtype()".
            self.audio_tower(
                input_features=mel.to(dtype=ac.torch_dtype).to(device=device),
                write_indices=write_indices.to(device),
                encoder_cache_buffer=encoder_cache.buffer,
            )
            start = stop
        logger.debug(
            "[embed_multimodal] %d clips, %d windows: %.1fms",
            len(counts),
            total,
            (_time.perf_counter() - t_start) * 1000,
        )


def encoder_cache_blocks_needed(encoder_cache_size: int, block_size: int) -> int:
    """Return the cache blocks for a token budget (each clip fills whole blocks).

    Example:
        >>> encoder_cache_blocks_needed(750, 375)
        2
    """
    return math.ceil(encoder_cache_size / block_size)
