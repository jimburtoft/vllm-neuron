# SPDX-License-Identifier: Apache-2.0
"""SOV-Transcribe audio tower: Whisper large-v3 encoder + projector (BF16).

The encoder classes are copied from the Whisper model of the native backend
(``vllm_neuron/model/whisper/model_bf16.py`` on the Whisper 0.32 perf line).
The decoder, the cross-KV buffers and the Whisper environment flags are
removed.

``SovTranscribeAudioTower`` is the module that the runner compiles as the
encoder graph (attribute name ``audio_tower``). One call encodes a batch of
30-second windows ``[W, 128, 3000]``, stacks 4 encoder frames into one
projector input, runs the projector, and scatter-writes the ``W * 375``
embedding rows into the on-device encoder cache.

Whisper properties:
  * 20 attention heads (MHA), head_dim 64. 20 % 8 != 0, so encoder TP is 1, 2
    or 4.
  * q_proj and v_proj have a bias. k_proj has no bias.
  * out_proj and fc2 keep an fp32 bias. RowParallelLinear accepts only an
    fp32 bias at tp > 1, so the bias is added after the all-reduce.
  * Exact (erf) GELU, written out. ``F.gelu`` breaks the full graph.
  * Each window is encoded in full, padding included, without an attention
    mask, as in training.

Projector (HF ``SovereignAITranscribeMultiModalProjector``): stack 4 frames
``[W, 1500, 1280] -> [W, 375, 5120]``, linear_1 ``5120 -> 2816``, exact GELU,
linear_2 ``2816 -> 2816``. No biases. The embeddings are not scaled by
``sqrt(hidden_size)``.

PARALLELISM:
  TP: attention heads, fc1 / linear_1 output and fc2 / linear_2 input are
      sharded on the encoder TP group (get_neuron_encoder_tp_group).
  DP: with encoder dp_size > 1, each DP rank encodes ``W / dp_size`` windows,
      then the ranks all-gather the embeddings before the cache write.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_neuron import envs
from vllm_neuron.nn import ColumnParallelLinear, RowParallelLinear

from .config import SovTranscribeAudioConfig

HF_AUDIO_TOWER_PREFIX = "model.audio_tower"
# Short encoder mode (APPROXIMATION, default 0 = off): mel frames of the short
# window graph (a multiple of 8; e.g. 800 = 8 s). See SovTranscribeAudioTower.
SHORT_FRAMES = int(os.environ.get("VLLM_NEURON_SOV_TRANSCRIBE_SHORT_FRAMES", "0"))
HF_PROJECTOR_PREFIX = "model.embed_audio"

# Parameters that stay in FP32 after the load (the row-parallel biases).
AUDIO_FP32_PARAM_SUFFIXES = (".self_attn.out_proj.bias", ".mlp.fc2.bias")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def gelu(x: torch.Tensor) -> torch.Tensor:
    """Return the exact (erf) GELU, written out so that Dynamo can trace it.

    With ``VLLM_NEURON_SOV_TRANSCRIBE_FP32_GELU`` the GELU is computed in fp32 and
    the result is cast back to the input dtype. In bf16, ``1 + erf(x)`` loses
    most of its digits for x below approximately -2 (the same fp32 GELU fix as the Qwen3-ASR
    audio encoder).
    """
    if envs.VLLM_NEURON_SOV_TRANSCRIBE_FP32_GELU:
        xf = x.float()
        return (xf * 0.5 * (1.0 + torch.erf(xf / math.sqrt(2.0)))).to(x.dtype)
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def encoder_tp_info() -> tuple[object | None, int, int]:
    """Return ``(device_group, world_size, rank)`` of the encoder TP group.

    Return ``(None, 1, 0)`` when the vLLM parallel state is not initialized,
    for example in a CPU unit test.
    """
    try:
        from vllm_neuron.parallel.neuron_parallel_state import (
            get_neuron_encoder_tp_group,
        )

        group = get_neuron_encoder_tp_group()
    except (AssertionError, RuntimeError, ImportError):
        return None, 1, 0
    return group.device_group, group.world_size, group.rank_in_group


def encoder_dp_group():
    """Return the encoder DP GroupCoordinator, or None when encoder DP is off."""
    try:
        from vllm_neuron.parallel.neuron_parallel_state import (
            get_neuron_encoder_dp_group,
        )

        return get_neuron_encoder_dp_group()
    except (AssertionError, RuntimeError, ImportError):
        return None


class RowParallelLinearFP32Bias(nn.Module):
    """A RowParallelLinear without bias, then an fp32 bias add.

    The add occurs after the all-reduce. Cast the bias to the activation dtype
    and add in that dtype. This order matches the byte-identical Whisper
    reference.
    """

    def __init__(self, in_features, out_features, dtype, tp_group=None):
        super().__init__()
        self.rpl = RowParallelLinear(
            in_features, out_features, bias=False, dtype=dtype, tp_group=tp_group
        )
        self.bias = nn.Parameter(torch.empty(out_features, dtype=torch.float32))

    def forward(self, x):
        y = self.rpl(x)
        return y + self.bias.to(y.dtype)


def _cpl(in_f, out_f, bias, dtype, tp_group):
    return ColumnParallelLinear(
        in_f, out_f, bias=bias, gather_output=False, dtype=dtype, tp_group=tp_group
    )


# --------------------------------------------------------------------------- #
# Encoder
# --------------------------------------------------------------------------- #
class EncoderSelfAttention(nn.Module):
    """Non-causal encoder self-attention. The softmax is in fp32."""

    def __init__(self, embed_dim, num_heads, dtype, tp_group, tp):
        super().__init__()
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim**-0.5
        if num_heads % tp != 0:
            raise ValueError(
                f"Encoder heads {num_heads} are not divisible by encoder TP {tp}. "
                "Set encoder tp_size to 1, 2 or 4."
            )
        self.num_heads = num_heads // tp
        self.q_proj = _cpl(embed_dim, embed_dim, True, dtype, tp_group)
        self.k_proj = _cpl(embed_dim, embed_dim, False, dtype, tp_group)
        self.v_proj = _cpl(embed_dim, embed_dim, True, dtype, tp_group)
        self.out_proj = RowParallelLinearFP32Bias(embed_dim, embed_dim, dtype, tp_group)
        # Read the flag one time: a read in forward adds an os.environ guard.
        self.flash = envs.VLLM_NEURON_SOV_TRANSCRIBE_ENCODER_FLASH
        self.dmajor = os.environ.get("VLLM_NEURON_SOV_TRANSCRIBE_ENCODER_DMAJOR", "0") == "1"

    def _shape(self, x, seqlen, bsz):
        return x.view(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, hidden_states):
        bsz, seqlen, _ = hidden_states.shape
        if self.flash:
            return self._forward_flash(hidden_states)
        q = self._shape(self.q_proj(hidden_states) * self.scaling, seqlen, bsz)
        k = self._shape(self.k_proj(hidden_states), seqlen, bsz)
        v = self._shape(self.v_proj(hidden_states), seqlen, bsz)
        attn = torch.matmul(q, k.transpose(-1, -2))
        attn = F.softmax(attn.to(torch.float32), dim=-1).to(v.dtype)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(bsz, seqlen, self.num_heads * self.head_dim)
        return self.out_proj(out)

    def _forward_flash(self, hidden_states):
        """Run the encoder attention with the NKI flash attention kernel (non-causal)."""
        from vllm_neuron import functional as NF

        bsz, seqlen, _ = hidden_states.shape
        q = self._shape(self.q_proj(hidden_states) * self.scaling, seqlen, bsz)
        k = self._shape(self.k_proj(hidden_states), seqlen, bsz)
        v = self._shape(self.v_proj(hidden_states), seqlen, bsz)
        bh = bsz * self.num_heads
        if self.dmajor:
            # Q and K handed to attention_cte in its native [B, D, S] layout
            # (tp_q / tp_k False): the kernel then skips its own transposes
            # (attention 360 -> 146 us per layer at 5 heads x 1500, rank shape).
            out = NF.flash_attention(
                q.reshape(bh, seqlen, self.head_dim).transpose(1, 2),
                k.reshape(bh, seqlen, self.head_dim).transpose(1, 2),
                v.reshape(bh, seqlen, self.head_dim),
                scale=1.0,
                causal_mask=False,
                tp_q=False,
                tp_k=False,
                tp_out=False,
            )
        else:
            out = NF.flash_attention(
                q.reshape(bh, seqlen, self.head_dim),
                k.reshape(bh, seqlen, self.head_dim),
                v.reshape(bh, seqlen, self.head_dim),
                scale=1.0,
                causal_mask=False,
                tp_q=True,
                tp_k=True,
                tp_out=False,
            )
        out = out.view(bsz, self.num_heads, seqlen, self.head_dim).transpose(1, 2)
        return self.out_proj(out.reshape(bsz, seqlen, self.num_heads * self.head_dim))


class MLP(nn.Module):
    def __init__(self, embed_dim, ffn_dim, dtype, tp_group):
        super().__init__()
        self.fc1 = _cpl(embed_dim, ffn_dim, True, dtype, tp_group)
        self.fc2 = RowParallelLinearFP32Bias(ffn_dim, embed_dim, dtype, tp_group)

    def forward(self, x):
        return self.fc2(gelu(self.fc1(x)))


class EncoderLayer(nn.Module):
    def __init__(self, cfg: SovTranscribeAudioConfig, dtype, tp_group, tp):
        super().__init__()
        d = cfg.d_model
        self.self_attn = EncoderSelfAttention(
            d, cfg.encoder_attention_heads, dtype, tp_group, tp
        )
        self.self_attn_layer_norm = nn.LayerNorm(d, dtype=dtype)
        self.mlp = MLP(d, cfg.encoder_ffn_dim, dtype, tp_group)
        self.final_layer_norm = nn.LayerNorm(d, dtype=dtype)

    def forward(self, x):
        x = x + self.self_attn(self.self_attn_layer_norm(x))
        x = x + self.mlp(self.final_layer_norm(x))
        return x


class WhisperEncoder(nn.Module):
    """Audio encoder: mel ``[b, 128, 3000]`` to hidden ``[b, 1500, d]``."""

    def __init__(self, cfg: SovTranscribeAudioConfig, dtype, tp_group, tp):
        super().__init__()
        d = cfg.d_model
        self.conv1 = nn.Conv1d(
            cfg.num_mel_bins, d, kernel_size=3, padding=1, dtype=dtype
        )
        self.conv2 = nn.Conv1d(d, d, kernel_size=3, stride=2, padding=1, dtype=dtype)
        self.embed_positions = nn.Embedding(cfg.max_source_positions, d, dtype=dtype)
        self.layers = nn.ModuleList(
            [EncoderLayer(cfg, dtype, tp_group, tp) for _ in range(cfg.encoder_layers)]
        )
        self.layer_norm = nn.LayerNorm(d, dtype=dtype)

    def forward(self, input_features):
        # input_features may be a truncated window ([b, 128, F], F < 3000, short
        # encoder mode): the positions are sliced to the F / 2 encoder frames.
        x = gelu(self.conv1(input_features))
        x = gelu(self.conv2(x))
        x = x.transpose(1, 2)
        x = x + self.embed_positions.weight[: x.shape[1], :]
        for layer in self.layers:
            x = layer(x)
        return self.layer_norm(x)


# --------------------------------------------------------------------------- #
# Projector
# --------------------------------------------------------------------------- #
def stack_frames(frames: torch.Tensor, factor: int) -> torch.Tensor:
    """Stack ``factor`` consecutive encoder frames of each window.

    ``[W, T, D] -> [W, T // factor, D * factor]``. This is the same as the HF
    ``reshape(-1, D * factor)`` over all windows, because ``T`` is a multiple
    of ``factor``, so no stacked frame crosses a window boundary.

    Example:
        >>> stack_frames(torch.zeros(2, 1500, 1280), 4).shape
        torch.Size([2, 375, 5120])
    """
    windows, length, dim = frames.shape
    return frames.reshape(windows, length // factor, dim * factor)


class SovTranscribeProjector(nn.Module):
    """Linear, exact GELU, Linear (no biases), TP-sharded on the hidden dim."""

    def __init__(self, cfg: SovTranscribeAudioConfig, dtype, tp_group):
        super().__init__()
        self.factor = cfg.downsample_factor
        hidden = cfg.text_hidden_size
        self.linear_1 = _cpl(cfg.d_model * self.factor, hidden, False, dtype, tp_group)
        self.linear_2 = RowParallelLinear(
            hidden, hidden, bias=False, dtype=dtype, tp_group=tp_group
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        stacked = stack_frames(frames, self.factor)
        return self.linear_2(gelu(self.linear_1(stacked)))


# --------------------------------------------------------------------------- #
# Audio tower (the encoder graph)
# --------------------------------------------------------------------------- #
class SovTranscribeAudioTower(nn.Module):
    """The ``audio_tower`` graph: encoder, projector and the encoder-cache write."""

    def __init__(self, cfg: SovTranscribeAudioConfig):
        super().__init__()
        self.config = cfg
        tp_group, tp, _ = encoder_tp_info()
        dtype = cfg.torch_dtype
        self.dp_group = encoder_dp_group()
        self.dp_size = self.dp_group.world_size if self.dp_group else 1
        self.encoder = WhisperEncoder(cfg, dtype, tp_group, tp)
        self.projector = SovTranscribeProjector(cfg, dtype, tp_group)
        # Embeddings of a silent 30 s window, the fill of the short encoder mode.
        # Short encoder mode: a parameter (so the meta-device build and the device
        # move treat it like the weights), filled from SHORT_TAIL at load time.
        if SHORT_FRAMES > 0:
            # A non-persistent buffer: not in the checkpoint; the model replaces it
            # with real data in load_weights, before the device move.
            self.register_buffer(
                "short_tail",
                torch.zeros(cfg.tokens_per_window, cfg.text_hidden_size, dtype=dtype),
                persistent=False,
            )

    def forward(
        self,
        input_features: torch.Tensor,
        write_indices: torch.Tensor | None = None,
        encoder_cache_buffer: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a window batch and write the embeddings into the encoder cache.

        Args:
            input_features: ``[W, num_mel_bins, 3000]`` mel features, one row per
                30-second window. ``W`` is a compiled bucket. Pad windows are
                zeros.
            write_indices: ``[W * tokens_per_window]`` int64. Row ``w * 375 + j``
                of the projector output goes to flat cache row
                ``write_indices[w * 375 + j]`` (``block * block_size + offset``).
                Pad windows go to the scratch block.
            encoder_cache_buffer: ``[num_cache_blocks, cache_block_size,
                text_hidden_size]``, the on-device cache (input-output alias).

        Returns:
            The updated ``encoder_cache_buffer``, or the embeddings
            ``[W, tokens_per_window, text_hidden_size]`` without a cache.
        """
        x = input_features
        # APPROXIMATION (VLLM_NEURON_SOV_TRANSCRIBE_SHORT_FRAMES=F): a window whose
        # audio fits in the first F mel frames is encoded over those F frames only
        # (the model was trained on whole 30 s windows), and the remaining rows of
        # the 375 embeddings are taken from ``short_tail``: the embeddings of a
        # silent window (set at load time, see set_short_tail).
        short = SHORT_FRAMES > 0 and x.shape[-1] == SHORT_FRAMES and x.shape[-1] < self.config.mel_frames
        if self.dp_size > 1:
            from vllm_neuron.parallel.neuron_parallel_state import shard_select

            # >>> PARALLELISM: DP scatter, each rank encodes its own windows <<<
            x = shard_select(x, 0, self.dp_group)
        emb = self.projector(self.encoder(x))
        if short:
            n = emb.shape[1]
            # Rows n.. of a silent window (the projector output is full width on
            # every rank: linear_2 is row-parallel with an all-reduce).
            tail = self.short_tail[n:].to(emb.dtype).unsqueeze(0).expand(emb.shape[0], -1, -1)
            emb = torch.cat([emb, tail], dim=1)
        if self.dp_size > 1:
            emb = self.dp_group.all_gather(emb, dim=0)

        if encoder_cache_buffer is None:
            return emb
        # Split each flat row into (block, offset) and index the 3D buffer. An
        # in-place write through a reshaped view does not reach the aliased
        # buffer on the XLA backend.
        cache_block_size = encoder_cache_buffer.shape[1]
        hidden = encoder_cache_buffer.shape[-1]
        encoder_cache_buffer.index_put_(
            (write_indices // cache_block_size, write_indices % cache_block_size),
            emb.reshape(-1, hidden).to(encoder_cache_buffer.dtype),
        )
        return encoder_cache_buffer


# --------------------------------------------------------------------------- #
# Weight mappings
# --------------------------------------------------------------------------- #
def build_audio_weight_mappings(
    encoder_layers: int, prefix: str = "audio_tower"
) -> dict[str, str]:
    """Map each audio-tower parameter name to its checkpoint key.

    The checkpoint keeps HF Whisper encoder names under ``model.audio_tower``
    and the projector under ``model.embed_audio``. The model adds the ``mlp``
    level to fc1 / fc2 and stores the weight of a row-parallel layer with an
    fp32 bias as ``<name>.rpl.weight``. k_proj has no bias.

    Example:
        >>> m = build_audio_weight_mappings(1)
        >>> m["audio_tower.encoder.layers.0.mlp.fc2.rpl.weight"]
        'model.audio_tower.layers.0.fc2.weight'
    """
    enc, hf = f"{prefix}.encoder", HF_AUDIO_TOWER_PREFIX
    mappings: dict[str, str] = {}
    for name in ("conv1", "conv2", "layer_norm"):
        for p in ("weight", "bias"):
            mappings[f"{enc}.{name}.{p}"] = f"{hf}.{name}.{p}"
    mappings[f"{enc}.embed_positions.weight"] = f"{hf}.embed_positions.weight"
    for i in range(encoder_layers):
        our, ck = f"{enc}.layers.{i}", f"{hf}.layers.{i}"
        for proj in ("q_proj", "k_proj", "v_proj"):
            mappings[f"{our}.self_attn.{proj}.weight"] = (
                f"{ck}.self_attn.{proj}.weight"
            )
        for proj in ("q_proj", "v_proj"):
            mappings[f"{our}.self_attn.{proj}.bias"] = f"{ck}.self_attn.{proj}.bias"
        mappings[f"{our}.self_attn.out_proj.rpl.weight"] = (
            f"{ck}.self_attn.out_proj.weight"
        )
        mappings[f"{our}.self_attn.out_proj.bias"] = f"{ck}.self_attn.out_proj.bias"
        for norm in ("self_attn_layer_norm", "final_layer_norm"):
            for p in ("weight", "bias"):
                mappings[f"{our}.{norm}.{p}"] = f"{ck}.{norm}.{p}"
        mappings[f"{our}.mlp.fc1.weight"] = f"{ck}.fc1.weight"
        mappings[f"{our}.mlp.fc1.bias"] = f"{ck}.fc1.bias"
        mappings[f"{our}.mlp.fc2.rpl.weight"] = f"{ck}.fc2.weight"
        mappings[f"{our}.mlp.fc2.bias"] = f"{ck}.fc2.bias"
    for lin in ("linear_1", "linear_2"):
        mappings[f"{prefix}.projector.{lin}.weight"] = (
            f"{HF_PROJECTOR_PREFIX}.{lin}.weight"
        )
    return mappings
