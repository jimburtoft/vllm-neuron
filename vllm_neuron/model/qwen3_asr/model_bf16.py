# SPDX-License-Identifier: Apache-2.0
"""Qwen3-ASR composed model (BF16).

Top-level ``Qwen3ASRForConditionalGeneration``: audio encoder + Qwen3 dense text
decoder + (audio-placeholder) fusion.

ASR's decoder is standard dense Qwen3 (GQA 16Q/8KV, head_dim=128, QK-norm, SiLU,
standard 1D RoPE).

ANNOTATION GUIDE:
  # >>> PARALLELISM: ... <<<   Reusable parallelism code. Keep when porting.
  # <-- MODEL-SPECIFIC: ...    Qwen3-ASR-specific. Change when porting.
"""

from __future__ import annotations

import logging
import os
import time as _time

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group
from vllm.model_executor.models.interfaces import SupportsEagle3

import vllm_neuron.functional as NF
import vllm_neuron.nn as neuron_nn
from nkilib.core.utils.common_types import NormType
from vllm_neuron.model.interfaces import SupportsEncoderWarmup
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import NeuronConfig, EncoderNeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.functional.attention.attention_decode import (
    _swizzle_packed_k,
    _unswizzle_packed_k,
    packed_fp8_viable_for_bucket,
)
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.dtype_utils import (
    FP8_CLAMP_MAX,
    validate_fp8_segmented_supported,
)
from vllm_neuron.utils.weight_loader import (
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    sharding_weight_loader_with_padding,
)

from ..kv_cache import build_per_head_slot_mapping, paged_slot_indices
from ..qwen3_vl.utils.decode_kv import build_per_head_block_table
from .audio_encoder_bf16 import Qwen3ASREncoder
from .config import Qwen3ASRConfig, Qwen3ASRTextConfig
from .utils.audio_preprocessing import plan_audio_blocks
from .utils.merge_audio_embeds import merge_audio_embeddings
from vllm_neuron.functional.lmhead_argmax import lmhead_argmax
from vllm_neuron.vllm.spec_decode.decorator import async_speculative_decoding

logger = logging.getLogger(__name__)

# HF checkpoint prefixes. The thinker text decoder lives under `thinker.model.*`
# and its head under `thinker.lm_head.*`
HF_TEXT_PREFIX = "thinker.model"
HF_LM_HEAD_KEY = "thinker.lm_head.weight"


_FP8_KV_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)

# lm_head + greedy sampling backend. "stock" (default): lm_head matmul -> [B, V] logits -> Sampler
# (argmax). "fused": one NKI kernel streams the lm_head weight once and returns the argmax token ids
# without writing the logits. Fused is used only where it is exactly the stock math: TP1, on-device
# all-greedy sampling, no logits gather (logprobs / debug dump), no logit_mask; otherwise stock runs.
_LMHEAD_BACKENDS = ("stock", "fused")


def get_lmhead_backend() -> str:
    v = os.environ.get("VLLM_NEURON_QWEN3_ASR_LMHEAD", "stock").strip().lower()
    if v not in _LMHEAD_BACKENDS:
        raise ValueError(
            f"VLLM_NEURON_QWEN3_ASR_LMHEAD={v!r}; use one of {_LMHEAD_BACKENDS}."
        )
    return v


# Prefill graph options (comma list). Default "kvblock"; "none" (or an empty value) runs the
# stock prefill. Read once per module at __init__.
# - "mlpfuse": at TP1, the MLP kernel adds the attention residual and applies the
#   post-attention RMSNorm itself (fused_add_tensor + RMS_NORM, as decode does), instead of
#   a torch add + a torch RMSNorm before it. TP>1 keeps the stock path (SP shards the residual).
# - "gqa": attention_cte reads the 8 KV heads directly (native GQA) instead of a
#   repeat_interleave copy of K and V to 16 heads. Same math, same kernel.
# - "kvblock": the full-prefill KV cache write stores whole cache blocks (one row per
#   block_size tokens) instead of one scatter row per token, and writes the packed FP8 K
#   pairs directly (no read of the stored pairs). See _write_kv_blocks. Default on:
#   PRE-416 35.0 -> 31.2 ms in serving, +3.3 % RTFx, WER unchanged (Task 036).
_PREFILL_OPTS = ("mlpfuse", "gqa", "kvblock")
_PREFILL_OPTS_DEFAULT = "kvblock"


def get_prefill_opts() -> frozenset:
    raw = os.environ.get("VLLM_NEURON_QWEN3_ASR_PREFILL_OPT", _PREFILL_OPTS_DEFAULT)
    raw = raw.strip().lower()
    opts = frozenset(o.strip() for o in raw.split(",") if o.strip()) - {"none"}
    bad = opts - set(_PREFILL_OPTS)
    if bad:
        raise ValueError(
            f"VLLM_NEURON_QWEN3_ASR_PREFILL_OPT={raw!r}: unknown {sorted(bad)}; "
            f"use a comma list of {_PREFILL_OPTS}."
        )
    return opts


def _write_packed_k_pairs(
    k_cache: torch.Tensor,
    k_new: torch.Tensor,
    block_indices: torch.Tensor,
    position_indices: torch.Tensor,
) -> None:
    """Write new K rows into the packed FP8 K cache, one token pair per row.

    The packed K cache is ``[num_blocks, kv_heads, block_size // 2, d, 2]``.
    Lane ``p % 2`` of packed row ``p // 2`` holds the token at in-block
    position ``p``. A per-token scatter into one lane does not lower on Neuron,
    so each new token writes its whole ``[d, 2]`` pair instead:

    * its own lane holds the new token;
    * the other lane holds the partner token (position ``p ^ 1``) when that
      token is written in the same call, else the stored value.

    Both tokens of a pair then write identical bytes, so the duplicate indices
    in the ``index_put_`` are harmless. vLLM gives the tokens of one sequence
    consecutive rows and consecutive slots, so the partner of a row, if
    present, is the row just before or after it. This needs no pair-aligned
    row count, unlike ``scatter_packed_k``, and touches only the new tokens'
    pairs, unlike the whole-cache un-swizzle/re-swizzle round trip.

    Args:
        k_cache: packed K cache, fp8 ``[nb, nkh, block_size // 2, d, 2]``.
        k_new: new K ``[nkh, T, d]`` in the compute dtype, already rounded
            to the cache dtype (quantized, then cast back).
        block_indices: ``[T]`` block of each token (null block for padding).
        position_indices: ``[T]`` in-block position of each token.
    """
    nkh, T, d = k_new.shape
    slots = block_indices * (2 * k_cache.shape[2]) + position_indices
    lane = position_indices % 2  # [T]

    # Partner of row t: row t+1 when t is lane 0 and slot+1 follows, row t-1
    # when t is lane 1 and slot-1 precedes. The shifted copies repeat the edge
    # row, which never matches slot +/- 1. Pad rows all map to the same null
    # slot, so they never pair either.
    nxt = torch.cat([slots[1:], slots[-1:]])
    prv = torch.cat([slots[:1], slots[:-1]])
    has_next = (lane == 0) & (nxt == slots + 1)
    has_prev = (lane == 1) & (prv == slots - 1)

    k_next = torch.cat([k_new[:, 1:], k_new[:, -1:]], dim=1)
    k_prev = torch.cat([k_new[:, :1], k_new[:, :-1]], dim=1)

    head_idx = torch.arange(nkh, dtype=torch.long, device=slots.device)
    head_idx = head_idx.repeat_interleave(T)
    blk = block_indices.repeat(nkh)
    outer = (position_indices // 2).repeat(nkh)
    index = (blk, head_idx, outer)

    # Only the gather and the scatter touch fp8 (the scatter_packed_k pattern).
    # The merge runs in the compute dtype; fp8 -> bf16 -> fp8 is exact.
    stored = k_cache[index].to(k_new.dtype).view(nkh, T, d, 2)  # [nkh, T, d, 2]
    lane_b = lane.view(1, T, 1)
    stored_other = torch.where(lane_b == 0, stored[..., 1], stored[..., 0])
    other = torch.where(
        has_next.view(1, T, 1),
        k_next,
        torch.where(has_prev.view(1, T, 1), k_prev, stored_other),
    )
    lane0 = torch.where(lane_b == 0, k_new, other)
    lane1 = torch.where(lane_b == 0, other, k_new)
    pairs = torch.stack([lane0, lane1], dim=-1).reshape(nkh * T, d, 2)
    k_cache.index_put_(index, pairs.to(k_cache.dtype).contiguous())


def _write_kv_blocks(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    block_indices: torch.Tensor,
    fp8_packed: bool,
) -> None:
    """Write a full prefill's K/V into the paged cache as whole blocks.

    The full-prefill path (no ``kv_segment_size``) attends only the local K/V, causal
    from position 0, so the prompt starts at in-block position 0 and token ``t`` sits
    at in-block position ``t % block_size`` of the block that holds token
    ``t - t % block_size``. Each ``block_size`` chunk of the prompt is then one cache
    block, so one ``index_put_`` row per block replaces one row per token, and the
    packed FP8 K needs no read of the stored lane: both tokens of every pair are new.

    Pad tokens follow the real ones. A chunk that holds only pads takes the block of
    its first slot, which the runner sets to the null block. The pad tail of the last
    real chunk lands in that request's own block at positions past the prompt; decode
    writes each of those positions before its mask can reach it (it writes position
    ``p``, then attends positions ``<= p``), and the stock path leaves stale values there
    too.

    Args:
        k_cache: ``[nb, nkh, bs, d]`` or packed fp8 ``[nb, nkh, bs // 2, d, 2]``.
        v_cache: ``[nb, nkh, bs, d]``.
        k_new, v_new: ``[nkh, T, d]`` in the compute dtype, already rounded to the
            cache dtype (the relayout runs in the compute dtype, the scatter casts;
            fp8 -> bf16 -> fp8 is exact), ``T % bs == 0``.
        block_indices: ``[T]`` block of each token (null block for padding).
        fp8_packed: whether ``k_cache`` is the packed FP8 layout.
    """
    nkh, T, d = v_new.shape
    bs = v_cache.shape[-2]
    nblk = T // bs
    blk = block_indices.view(nblk, bs)[:, 0].contiguous()
    v_rows = v_new.view(nkh, nblk, bs, d).permute(1, 0, 2, 3).contiguous()
    if fp8_packed:
        # Lane p % 2 of packed row p // 2 holds in-block position p.
        k_rows = (
            k_new.view(nkh, nblk, bs // 2, 2, d).permute(1, 0, 2, 4, 3).contiguous()
        )
    else:
        k_rows = k_new.view(nkh, nblk, bs, d).permute(1, 0, 2, 3).contiguous()
    k_cache.index_put_((blk,), k_rows.to(k_cache.dtype))
    v_cache.index_put_((blk,), v_rows.to(v_cache.dtype))


# =============================================================================
# Text decoder
# =============================================================================


class Qwen3ASRTextRMSNorm(nn.Module):
    """RMS Normalization — standard, no padding."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)


class Qwen3ASRTextRotaryEmbedding(nn.Module):
    """Standard RoPE for the Qwen3-ASR decoder (no Llama3-style scaling).

    <-- MODEL-SPECIFIC: rope_theta=1_000_000, no rope_scaling.
    """

    def __init__(self, config: Qwen3ASRTextConfig):
        super().__init__()
        self.rope_theta = config.rope_theta
        self.head_dim = config.head_dim

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        return 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float, device=device)
                / self.head_dim
            )
        )

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self._compute_inv_freq(device)  # [Hd/2]
        inv_freq_expanded = inv_freq[:, None].float()  # [Hd/2, 1]
        positions_expanded = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq_expanded @ positions_expanded).transpose(0, 1)  # [T, Hd/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Hd]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


class Qwen3ASRTextAttention(nn.Module):
    """Multi-head attention with TP head sharding and per-head QK-norm.

    >>> PARALLELISM: TP + SP <<<
    - Q/K/V heads sharded across TP ranks
    - KV heads replicated when fewer than TP size (GQA)
    - Prefill: all-gather from SP → QKV (with fused input norm) → QK-norm →
      RoPE → attn → O proj → reduce-scatter to SP
    - Decode: fused megakernel (with fused input norm) → all-reduce (no SP)

    <-- MODEL-SPECIFIC:
    - GQA: 16 Q heads / 8 KV heads (Qwen3-ASR-1.7B)
    - Per-head QK-norm (head_dim RMSNorm) applied BEFORE RoPE
    - No attention bias, no sinks, no sliding window
    - Standard RoPE (rotate_half)
    """

    def __init__(self, config: Qwen3ASRTextConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = config.head_dim**-0.5

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Head sharding <<<
        self.num_attention_heads_per_rank = self.num_attention_heads // self.world_size
        if self.world_size >= self.num_key_value_heads:
            self.num_key_value_heads_per_rank = 1
            self.num_kv_replicas = self.world_size // self.num_key_value_heads
        else:
            self.num_key_value_heads_per_rank = (
                self.num_key_value_heads // self.world_size
            )
            self.num_kv_replicas = 1

        self.num_key_value_groups = (
            self.num_attention_heads_per_rank // self.num_key_value_heads_per_rank
        )

        # >>> PARALLELISM: QKV weight shapes <<<
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = self.num_attention_heads * self.head_dim // self.world_size

        self.qkv_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
        )
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # Pre-attention input RMSNorm
        self.input_layernorm = Qwen3ASRTextRMSNorm(
            self.hidden_size, config.rms_norm_eps, self.dtype
        )

        # <-- MODEL-SPECIFIC: Per-head QK-norm (on head_dim, not hidden_size)
        self.q_norm = Qwen3ASRTextRMSNorm(
            self.head_dim, config.rms_norm_eps, self.dtype
        )
        self.k_norm = Qwen3ASRTextRMSNorm(
            self.head_dim, config.rms_norm_eps, self.dtype
        )

        # KV caches bound externally
        self.k_cache = None
        self.v_cache = None
        # 3D views of the caches, for the nkh == 1 decode kernel. bind_kv_cache
        # makes them, because the decode graph must not make the view itself.
        self.k_cache_3d = None
        self.v_cache_3d = None

        # Packed FP8 K cache layout. bind_kv_cache sets it from the cache rank
        # (packed K is one dim larger than V). Off for a bf16 cache.
        self.fp8_packed = False

        # FP8 KV quantization scales (quantize as tensor * scale). The
        # checkpoint has none, so they stay 1.0: bf16 -> fp8 directly, clamped
        # to +/-FP8_CLAMP_MAX. The tensors are created in bind_kv_cache, on the
        # cache device, only for an FP8 cache. The floats fold the dequant into
        # the softmax scale and W_out at trace time.
        self.register_buffer("k_scale", None, persistent=False)
        self.register_buffer("v_scale", None, persistent=False)
        self.k_scale_float = 1.0
        self.v_scale_float = 1.0

        # Prefill attention reads the KV heads natively (attention_cte GQA), no K/V copy.
        self.prefill_native_gqa = "gqa" in get_prefill_opts()
        # Full-prefill KV write in whole cache blocks (_write_kv_blocks).
        self.prefill_kv_block = "kvblock" in get_prefill_opts()

        self._setup_weight_loaders()

    @property
    def kv_is_fp8(self) -> bool:
        return self.k_cache is not None and self.k_cache.dtype in _FP8_KV_DTYPES

    def _quantize_kv(self, x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """bf16 -> fp8 cache dtype: (x * scale), clamped to the fp8 range."""
        return (x * scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX).to(self.k_cache.dtype)

    def _packed_viable(self, B: int, S_decode: int, S_ctx: int) -> bool:
        """Whether the packed FP8 decode kernel can run at this bucket.

        The kernel folds the KV heads into the batch, so check the resize at
        both the folded and the unfolded batch: the mask helper sees the
        unfolded one. Both must keep block_len >= 2.
        """
        nkh = self.num_key_value_heads_per_rank
        block_len = self.v_cache.shape[-2] if self.v_cache is not None else 0
        return packed_fp8_viable_for_bucket(
            block_len=block_len,
            bs=B,
            q_head=self.num_attention_heads_per_rank,
            s_active=S_decode,
            s_prior=S_ctx,
        ) and packed_fp8_viable_for_bucket(
            block_len=block_len,
            bs=B * nkh,
            q_head=self.num_key_value_groups,
            s_active=S_decode,
            s_prior=S_ctx,
        )

    def _setup_weight_loaders(self):
        """>>> PARALLELISM: TP sharding of QKV and O-proj weights. <<<
        <-- MODEL-SPECIFIC: Separate Q, K, V (no bias). HF stores transposed.
        """
        set_weight_loader(
            self.qkv_proj_weight,
            fused_qkv_weight_loader(
                q_size=self.q_size,
                kv_size=self.kv_size,
                shard_dim=1,
                num_shards=self.world_size,
                is_storage_transposed=True,
                num_kv_replicas=self.num_kv_replicas,
            ),
        )
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.num_attention_heads * self.head_dim // self.world_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    # ── Forward dispatch ──────────────────────────────────────────────────

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ):
        """>>> PARALLELISM: Dispatch to prefill or decode. <<<

        This module owns ``input_layernorm`` and folds it into the QKV kernel on
        each path, so the caller must not normalize ``hidden_states`` first.
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states, positions, position_embeddings, attn_metadata
            )
        else:
            # >>> PARALLELISM: All-gather from SP <<<
            # The gather precedes the fused norm, so each rank normalizes every
            # token instead of its own shard. RMSNorm is per token, so the
            # result is the same.
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            return self.forward_prefill(
                hidden_states, positions, position_embeddings, attn_metadata
            )

    # ── Prefill path ──────────────────────────────────────────────────────

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, hidden = hidden_states.shape

        # Step 1: Fused input RMSNorm + QKV projection + pre-RoPE QK-norm + RoPE
        cos, sin = position_embeddings
        cos_cache = cos.unsqueeze(0)  # [1, T, Dh]
        sin_cache = sin.unsqueeze(0)  # [1, T, Dh]

        qkv = NF.qkv_proj(
            hidden=hidden_states.unsqueeze(0),
            qkv_weights=self.qkv_proj_weight,
            bias=None,
            d_head=self.head_dim,
            cos_cache=cos_cache,
            sin_cache=sin_cache,
            num_q_heads=self.num_attention_heads_per_rank,
            num_kv_heads=self.num_key_value_heads_per_rank,
            norm_type=NormType.RMS_NORM,
            norm_weights=self.input_layernorm.weight.view(1, -1),
            eps=self.input_layernorm.variance_epsilon,
            qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
            qk_norm_pre_rope_eps=self.q_norm.variance_epsilon,
            qk_norm_pre_rope_q_gamma=self.q_norm.weight.view(1, -1),
            qk_norm_pre_rope_k_gamma=self.k_norm.weight.view(1, -1),
        ).squeeze(0)

        # TODO: check profile for transpose, QKV kernel can output NBSD directly
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

        # Reshape to per-head layout: [T, Nh, Dh] → [Nh, T, Dh]
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        v = v.view(tokens, self.num_key_value_heads_per_rank, self.head_dim).transpose(
            0, 1
        )

        # Step 3: Update KV cache
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        block_indices, position_indices = paged_slot_indices(
            slot_mapping, block_size, self.k_cache.shape[0]
        )

        kv_is_fp8 = self.kv_is_fp8
        if kv_segment_size:
            # attention_segmented_cte reads an FP8 K cache only in the packed
            # layout; fail fast on a standard-layout FP8 cache.
            validate_fp8_segmented_supported(kv_is_fp8, self.fp8_packed)

        if kv_is_fp8:
            k_flat = self._quantize_kv(k.reshape(-1, self.head_dim), self.k_scale)
            v_flat = self._quantize_kv(v.reshape(-1, self.head_dim), self.v_scale)
        else:
            k_flat = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
            v_flat = v.reshape(-1, self.head_dim).to(self.v_cache.dtype)

        head_indices_for_put = torch.arange(
            self.num_key_value_heads_per_rank,
            dtype=torch.long,
            device=hidden_states.device,
        ).repeat_interleave(slot_mapping.shape[0])
        block_indices_for_put = block_indices.repeat(self.num_key_value_heads_per_rank)
        position_indices_for_put = position_indices.repeat(
            self.num_key_value_heads_per_rank
        )

        # Static per graph: full prefill and a token count that is whole blocks.
        # A packed prefill step (packed_bound_min set) holds several prompts back to
        # back; a later prompt starts mid-block, so the whole-block write would put its
        # tokens into the previous prompt's blocks. Packed steps keep the per-slot write.
        packed_step = attn_metadata[layer_name].get("packed_bound_min") is not None
        kv_block_write = (
            self.prefill_kv_block
            and not kv_segment_size
            and not packed_step
            and tokens % block_size == 0
            and self.v_cache.shape[-2] == block_size
        )
        if kv_block_write:
            nkh = self.num_key_value_heads_per_rank
            _write_kv_blocks(
                self.k_cache,
                self.v_cache,
                k_flat.to(self.dtype).view(nkh, tokens, self.head_dim),
                v_flat.to(self.dtype).view(nkh, tokens, self.head_dim),
                block_indices,
                self.fp8_packed,
            )
        elif self.fp8_packed:
            # Packed K [nb, nkh, block_size // 2, Dh, 2]: write whole token pairs.
            # The helper merges in the compute dtype; k_flat is already
            # fp8-rounded, so the round trip through bf16 is exact.
            _write_packed_k_pairs(
                self.k_cache,
                k_flat.to(self.dtype).view(
                    self.num_key_value_heads_per_rank, -1, self.head_dim
                ),
                block_indices,
                position_indices,
            )
        else:
            self.k_cache.index_put_(
                (block_indices_for_put, head_indices_for_put, position_indices_for_put),
                k_flat,
            )
        if not kv_block_write:
            self.v_cache.index_put_(
                (block_indices_for_put, head_indices_for_put, position_indices_for_put),
                v_flat,
            )

        # Step 4: Attention — no sinks, no sliding window
        if kv_segment_size:
            # Reads the FP8 cache; the K dequant folds into the softmax scale and
            # the V dequant is undone after attention (no-ops at scale 1.0).
            attn_output = NF.segmented_attention(
                q,
                k_cache=self.k_cache,
                v_cache=self.v_cache,
                block_tables=block_table,
                prior_tokens=cached_seq_len,
                block_size=block_size,
                kv_segment_size=kv_segment_size,
                scale=self.scaling / self.k_scale_float,
                tp_q=True,
                tp_out=True,
                fp8_packed=self.fp8_packed,
            )
            if self.v_scale_float != 1.0:
                attn_output = attn_output / self.v_scale_float
        else:
            # Full prefill attends the local bf16 K/V, not the cache. The kernel maps Q head h
            # to KV head h // groups itself (native GQA), the same pairing as repeat_interleave.
            if not self.prefill_native_gqa:
                k = k.repeat_interleave(self.num_key_value_groups, dim=0)
                v = v.repeat_interleave(self.num_key_value_groups, dim=0)

            q_flash = q.transpose(1, 2)
            k_flash = k.transpose(1, 2)
            v_flash = v

            # Packed prefill (several prompts back to back, see
            # vllm_neuron/vllm/core/packed_prefill.py): per-token [start, end)
            # bounds make the causal attention block-diagonal. Same pattern as
            # the qwen3 opt-in (7ca0060).
            bounds = {}
            bmin = attn_metadata[layer_name].get("packed_bound_min")
            if bmin is not None:
                bmax = attn_metadata[layer_name]["packed_bound_max"]
                nh = q_flash.shape[0]
                bounds = dict(
                    bound_min=bmin.view(1, tokens, 1).expand(nh, tokens, 1).contiguous(),
                    bound_max=bmax.view(1, tokens, 1).expand(nh, tokens, 1).contiguous(),
                )

            attn_output = NF.flash_attention(
                q_flash,
                k_flash,
                v_flash,
                scale=self.scaling,
                tp_q=False,
                tp_out=True,
                **bounds,
            )

        # Step 5: Output projection
        attn_output = attn_output.unsqueeze(0)
        attn_output = NF.o_proj(attn_output, self.o_proj_weight, None)
        attn_output = attn_output.squeeze(0)

        # >>> PARALLELISM: Reduce-scatter to SP layout <<<
        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output.contiguous()

    # ── Decode path ───────────────────────────────────────────────────────

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object,
        attention_mask: torch.Tensor | None = None,
    ):
        """>>> PARALLELISM: Fused megakernel with TP. <<<
        <-- MODEL-SPECIFIC: QK-norm via rmsnorm_QK_pre_rope_enabled=True.
        No sinks, no sliding window.

        Callers may supply a precomputed mask to reuse this path with custom
        attention semantics (e.g. DFlash bidirectional attention).
        """
        layer_name = f"layers.{self.layer_idx}.self_attn"
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode, (
            f"decode token count ({tokens}) must be a multiple of batch size "
            f"({B}); got S_decode={S_decode}"
        )

        hidden_states = hidden_states.to(self.dtype)
        S_ctx = max_blocks_per_seq * block_size
        nkh = self.num_key_value_heads_per_rank

        X = hidden_states.view(B, S_decode, hidden)

        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_kernel = (
            cos[:, :half_d]
            .view(B, S_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )
        sin_kernel = (
            sin[:, :half_d]
            .view(B, S_decode, half_d)
            .permute(2, 0, 1)
            .contiguous()
            .to(self.dtype)
        )

        if attention_mask is None:
            # Positions are required to construct the causal attention mask.
            assert positions is not None
            pos_ids = positions.view(1, B * S_decode)
            attention_mask = NF.gen_attention_decode_mask(
                pos_ids=pos_ids.to(torch.float32),
                bs=B,
                q_head=self.num_attention_heads_per_rank,
                s_active=S_decode,
                s_prior=S_ctx,
                start_pos=None,
                block_len=block_size,
            )

        # Fold the pre-attention RMSNorm into the megakernel. The kernel reads
        # gamma as [1, H]. Both call sites below share these 3 arguments.
        rmsnorm_X_gamma = self.input_layernorm.weight.view(1, -1)
        rmsnorm_X_eps = self.input_layernorm.variance_epsilon

        # GQA (nkh > 1, e.g. TP=4 on the 8-KV-head model) reaches the fused
        # decode megakernel only via a per-head 3D block table + the 4D cache
        # kept as-is; a 2D table routes GQA to the slow torch fallback.
        # In-kernel KV cache update (update_cache=True): the kernel writes the new
        # K/V into the paged cache, so no scatter runs after it and K/V never go to
        # HBM and back. The kernel then returns the attention output only.
        # The slots index the flat num_blocks * kv_heads pool, the same pool that
        # the per-head block table targets. The kernel reads uint32.
        kv_cache_update_idx = build_per_head_slot_mapping(
            slot_mapping, block_size, nkh, B
        ).to(torch.uint32)

        # FP8 KV: the kernel quantizes the new K/V (x * scale, clamped) when it
        # gets both scales, and writes K in the packed layout when fp8_packed.
        # The dequant folds into the softmax scale (K) and W_out (V); at the
        # unit scales both stay the bf16 graph's values. All Python-level, so
        # a bf16 cache traces the same graph as before.
        kv_is_fp8 = self.kv_is_fp8
        k_scale = self.k_scale if kv_is_fp8 else None
        v_scale = self.v_scale if kv_is_fp8 else None
        softmax_scale = self.scaling
        W_out = self.o_proj_weight
        if kv_is_fp8 and self.k_scale_float != 1.0:
            softmax_scale = self.scaling / self.k_scale_float
        if kv_is_fp8 and self.v_scale_float != 1.0:
            W_out = self.o_proj_weight / self.v_scale_float

        # Packed K needs the kernel's resized block_len >= 2. Every bucket of
        # the shipped configs passes (block 32, decode context >= 256). A
        # bucket that fails un-swizzles the cache for the unpacked kernel and
        # re-swizzles its returned K, as gpt_oss does. Static per decode NEFF.
        use_packed_kernel = self.fp8_packed and self._packed_viable(B, S_decode, S_ctx)
        needs_k_back = self.fp8_packed and not use_packed_kernel

        if nkh > 1:
            active_blocks_table = build_per_head_block_table(block_table, nkh).to(
                torch.int32
            )

            output = NF.attention_decode(
                X=X,
                X_hidden_dim_actual=self.hidden_size,
                rmsnorm_X_enabled=True,
                rmsnorm_X_eps=rmsnorm_X_eps,
                rmsnorm_X_gamma=rmsnorm_X_gamma,
                W_qkv=self.qkv_proj_weight,
                bias_qkv=None,
                rmsnorm_QK_pre_rope_enabled=True,
                rmsnorm_QK_pre_rope_eps=self.q_norm.variance_epsilon,
                rmsnorm_QK_pre_rope_W_Q=self.q_norm.weight.view(1, -1),
                rmsnorm_QK_pre_rope_W_K=self.k_norm.weight.view(1, -1),
                rmsnorm_QK_post_rope_enabled=False,
                cos=cos_kernel,
                sin=sin_kernel,
                rope_contiguous_layout=True,
                K_cache_transposed=False,
                active_blocks_table=active_blocks_table,
                K_cache=self.k_cache
                if not needs_k_back
                else _unswizzle_packed_k(self.k_cache),
                V_cache=self.v_cache,
                attention_mask=attention_mask,
                softmax_scale=softmax_scale,
                sink=None,
                update_cache=True,
                kv_cache_update_idx=kv_cache_update_idx,
                k_scale=k_scale,
                v_scale=v_scale,
                fp8_packed=use_packed_kernel,
                W_out=W_out,
                bias_out=None,
                transposed_out=False,
                out_in_sb=False,
                attention_dp=1,
                attention_dp_group=None,
                attention_dp_rank=0,
                kv_needs_a2a=False,
                return_updated_kv=needs_k_back,
            )
            if needs_k_back:
                output, k_updated, _ = output
                self.k_cache.copy_(_swizzle_packed_k(k_updated))

            if self.world_size > 1:
                self.tp_group.all_reduce(output)

            return output

        # nkh == 1 (TP >= num_kv_heads): the kernel takes a 3D
        # [num_blocks, block_len, d_head] cache + a 2D [B, num_blocks] table.
        # A packed K view is [num_blocks, block_len // 2, d_head, 2].
        k_cache = self.k_cache_3d if self.k_cache_3d is not None else self.k_cache
        v_cache = self.v_cache_3d if self.v_cache_3d is not None else self.v_cache
        k_cache_arg = k_cache if not needs_k_back else _unswizzle_packed_k(k_cache)

        active_blocks_table = block_table.to(torch.int32)

        # <-- MODEL-SPECIFIC: rmsnorm_QK_pre_rope_enabled=True for QK-norm;
        # must pass learned gamma weights so decode matches prefill.
        output = NF.attention_decode(
            X=X,
            X_hidden_dim_actual=self.hidden_size,
            rmsnorm_X_enabled=True,
            rmsnorm_X_eps=rmsnorm_X_eps,
            rmsnorm_X_gamma=rmsnorm_X_gamma,
            W_qkv=self.qkv_proj_weight,
            bias_qkv=None,
            rmsnorm_QK_pre_rope_enabled=True,
            rmsnorm_QK_pre_rope_eps=self.q_norm.variance_epsilon,
            rmsnorm_QK_pre_rope_W_Q=self.q_norm.weight.view(1, -1),
            rmsnorm_QK_pre_rope_W_K=self.k_norm.weight.view(1, -1),
            rmsnorm_QK_post_rope_enabled=False,
            cos=cos_kernel,
            sin=sin_kernel,
            rope_contiguous_layout=True,
            K_cache_transposed=False,
            active_blocks_table=active_blocks_table,
            K_cache=k_cache_arg,
            V_cache=v_cache,
            attention_mask=attention_mask,
            softmax_scale=softmax_scale,
            sink=None,
            update_cache=True,
            kv_cache_update_idx=kv_cache_update_idx,
            k_scale=k_scale,
            v_scale=v_scale,
            fp8_packed=use_packed_kernel,
            W_out=W_out,
            bias_out=None,
            transposed_out=False,
            out_in_sb=False,
            attention_dp=1,
            attention_dp_group=None,
            attention_dp_rank=0,
            kv_needs_a2a=False,
            return_updated_kv=needs_k_back,
        )
        if needs_k_back:
            output, k_updated, _ = output
            k_cache.copy_(_swizzle_packed_k(k_updated))

        # >>> PARALLELISM: TP all-reduce <<<
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


class Qwen3ASRTextMLP(nn.Module):
    """Dense MLP with TP intermediate sharding.

    >>> PARALLELISM: TP + SP <<<
    - gate_proj, up_proj: hidden → intermediate/TP per rank
    - down_proj: intermediate/TP → hidden per rank
    - Prefill: all-gather from SP → compute → reduce-scatter to SP
    - Decode: compute → all-reduce

    <-- MODEL-SPECIFIC: SiLU activation (gate * silu(up)), no bias.
    """

    def __init__(self, config: Qwen3ASRTextConfig):
        super().__init__()

        # >>> PARALLELISM: TP group setup <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        self.hidden_size = config.hidden_size
        # >>> PARALLELISM: Intermediate dim sharded across TP <<<
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

        # The post-attention RMSNorm
        self.post_attention_layernorm = Qwen3ASRTextRMSNorm(
            self.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

        self.gate_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size,
                self.intermediate_size_per_rank,
                dtype=config.torch_dtype,
            )
        )
        self.up_proj_weight = nn.Parameter(
            torch.empty(
                config.hidden_size,
                self.intermediate_size_per_rank,
                dtype=config.torch_dtype,
            )
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(
                self.intermediate_size_per_rank,
                config.hidden_size,
                dtype=config.torch_dtype,
            )
        )

        self._setup_weight_loaders(config)

        # Prefill residual-add + RMSNorm folded into the MLP kernel (TP1 only).
        self.prefill_fuse_ok = self.world_size == 1 and "mlpfuse" in get_prefill_opts()

    def _setup_weight_loaders(self, config: Qwen3ASRTextConfig):
        """>>> PARALLELISM: TP sharding of MLP weights. <<<"""
        gate_up_loader = sharding_weight_loader(
            shard_dim=1,
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        down_loader = sharding_weight_loader(
            shard_dim=0,
            shard_size=self.intermediate_size_per_rank,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )
        set_weight_loader(self.gate_proj_weight, gate_up_loader)
        set_weight_loader(self.up_proj_weight, gate_up_loader)
        set_weight_loader(self.down_proj_weight, down_loader)

    def forward(
        self,
        hidden_states: torch.Tensor,
        is_prefill: bool,
        *,
        fused_add_tensor: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """>>> PARALLELISM: SP all-gather/reduce-scatter for prefill, all-reduce for decode. <<<

        This module owns ``post_attention_layernorm``. The caller must not normalize first.
        Decode folds that norm into the kernel. ``fused_add_tensor`` also folds the
        attention residual in. The return is then ``(output, sum)``. The layer uses the
        sum as its next residual. Prefill norms before the gather, which keeps the norm on the
        local shard, and it takes no fused add, because the residual is on the
        shard while the kernel input is gathered.

        TODO: fuse both on prefill after the removal of sequence parallelism.
        """
        # TP1 has no SP, so the prefill MLP kernel may fold the residual add and the norm
        # (VLLM_NEURON_QWEN3_ASR_PREFILL_OPT=mlpfuse); the layer then passes fused_add_tensor.
        prefill_fused = is_prefill and fused_add_tensor is not None
        if prefill_fused and not self.prefill_fuse_ok:
            raise ValueError(
                "The prefill path must not fuse the residual add. Give "
                "fused_add_tensor on decode only, and add the residual after "
                "this call."
            )

        if is_prefill and not prefill_fused:
            # Normalize on the SP shard, before the gather, then tell the kernel
            # that the activation is already normalized.
            hidden_states = self.post_attention_layernorm(hidden_states)
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            norm_type = NormType.NO_NORM
            ln_w = None
        else:
            norm_type = NormType.RMS_NORM
            ln_w = self.post_attention_layernorm.weight.view(1, -1)

        # <-- MODEL-SPECIFIC: SiLU gated MLP
        result = NF.mlp(
            hidden_states,
            self.gate_proj_weight,
            self.up_proj_weight,
            self.down_proj_weight,
            # Turn the column tiling off which introduces gate-up product transpose
            # before the down projection
            column_tiling=False,
            eps=self.post_attention_layernorm.variance_epsilon,
            ln_w=ln_w,
            norm_type=norm_type,
            fused_add_tensor=fused_add_tensor,
            store_fused_add_result=fused_add_tensor is not None,
        )
        if fused_add_tensor is not None:
            output, fused_add_result = result
        else:
            output, fused_add_result = result, None

        if self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        if fused_add_result is not None:
            return output, fused_add_result
        return output


class Qwen3ASRTextDecoderLayer(nn.Module):
    """Single Qwen3-ASR decoder layer.

    Architecture: hidden → RMSNorm → Attention → residual → RMSNorm → MLP → residual

    ``self_attn`` owns the pre-attention norm and ``mlp`` owns the
    post-attention norm, so this layer calls neither one. Decode folds each norm
    into the kernel that follows it, and folds the attention residual add into
    the MLP kernel. Prefill folds the pre-attention norm only.
    """

    def __init__(self, config: Qwen3ASRTextConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Qwen3ASRTextAttention(config, layer_idx=layer_idx)
        self.mlp = Qwen3ASRTextMLP(config)
        self.layer_idx = layer_idx

    def _is_decode(self, attn_metadata) -> bool:
        layer_name = f"layers.{self.layer_idx}.self_attn"
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]
        return max_query_len <= decode_token_threshold

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: object | None = None,
    ) -> torch.Tensor:
        is_decode = self._is_decode(attn_metadata)

        residual = hidden_states
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
        )
        # Decode gives the attention residual to the MLP kernel, which adds it
        # before the norm and returns the sum. That removes 1 add operator and
        # the gap between the 2 kernels. The second add stays here.
        if is_decode:
            hidden_states, residual = self.mlp(
                hidden_states, is_prefill=False, fused_add_tensor=residual
            )
        elif self.mlp.prefill_fuse_ok:
            hidden_states, residual = self.mlp(
                hidden_states, is_prefill=True, fused_add_tensor=residual
            )
        else:
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.mlp(hidden_states, is_prefill=True)
        hidden_states = residual + hidden_states

        return hidden_states


class Qwen3ASRTextModel(nn.Module):
    """Qwen3-ASR text decoder backbone.

    >>> PARALLELISM: TP + sequence parallelism (SP) on the prefill residual. <<<
    Prefill shards the residual on dim 0. Decode is TP-only. This matches
    ``qwen3/model.py``. SP needs ``T % world_size == 0`` and ``T > world_size``
    on the prompt length.
    """

    def __init__(self, config: Qwen3ASRTextConfig):
        super().__init__()
        self.config = config

        # >>> PARALLELISM: TP group <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size

        # >>> PARALLELISM: Vocab-sharded embedding <<<
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )

        # Speculative decoding target: the runner sets the layers whose input
        # (pre-layer residual stream) is captured, via set_aux_hidden_state_layers.
        self.aux_hidden_state_layers: list[int] = []

        # <-- MODEL-SPECIFIC: 28 decoder layers (Qwen3-ASR-1.7B)
        self.layers = nn.ModuleList(
            [
                Qwen3ASRTextDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        # <-- MODEL-SPECIFIC: Final RMSNorm
        self.norm = Qwen3ASRTextRMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.rotary_emb = Qwen3ASRTextRotaryEmbedding(config)

        set_weight_loader(
            self.embed_tokens.weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=self.embed_tokens.vocab_size_per_rank,
                num_shards=self.world_size,
                is_storage_transposed=False,
                pad_shard=True,
            ),
        )

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        # <-- On-device audio encoder cache inputs (prefill-only).
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_block_ids: torch.Tensor | None = None,
        encoder_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run the text decoder.

        Returns ``(hidden_states, aux_hidden_states)``. ``aux_hidden_states`` holds
        the input of each layer in ``aux_hidden_state_layers`` (empty unless a
        speculative draft is configured). The audio rows are merged into the
        residual before layer 0, so the captured states carry the audio context.
        """
        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        # >>> PARALLELISM: VocabDimShardedEmbedding handles SP internally <<<
        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        # Audio embedding merge (prefill only; decode has no audio inputs). Scatter
        # the encoder outputs from the on-device cache blocks into the audio
        # placeholder positions. The merge does the SP coordinate remap internally,
        # so it runs on the already-SP-sharded hidden_states.
        if (
            is_prefill
            and encoder_embedding_buffer is not None
            and encoder_block_ids is not None
            and encoder_positions is not None
        ):
            hidden_states = merge_audio_embeddings(
                hidden_states,
                encoder_embedding_buffer,
                encoder_block_ids,
                encoder_positions,
                rank=self.tp_group.rank_in_group_tensor,
            )

        if (
            is_prefill
            and self.world_size > 1
            and inputs_embeds is not None
            and is_token_ids is not None
        ):
            inputs_embeds = shard_select(inputs_embeds, 0, self.tp_group)
            is_token_ids = shard_select(is_token_ids, 0, self.tp_group)

        hidden_states = NF.merge_prompt_embeds(
            hidden_states, inputs_embeds, is_token_ids
        )

        position_embeddings = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )

        aux_hidden_states = []
        for idx, decoder_layer in enumerate(self.layers):
            if idx in self.aux_hidden_state_layers:
                aux_hidden_states.append(hidden_states)
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                position_embeddings=position_embeddings,
                attn_metadata=attn_metadata,
            )

        hidden_states = self.norm(hidden_states)

        # >>> PARALLELISM: SP — all-gather to reconstruct full sequence <<<
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            aux_hidden_states = [
                self.tp_group.all_gather(aux, dim=0) for aux in aux_hidden_states
            ]

        return hidden_states, aux_hidden_states


# =============================================================================
# Composed model — audio encoder + text decoder + fusion + sampler.
# =============================================================================


@async_speculative_decoding
class Qwen3ASRForConditionalGeneration(nn.Module, SupportsEagle3, SupportsEncoderWarmup):
    """Composed Qwen3-ASR model: audio encoder + Qwen3 text decoder.

    Speculative decoding target (DFlash): ``SupportsEagle3`` lets the runner set
    the aux hidden-state layers. ``forward`` then returns the captured layer
    inputs concatenated on the hidden dim, and on a verify step (``S = 1 + K``
    tokens per request) runs the greedy rejection sampler on device. The
    drafter aliases ``language_model.embed_tokens`` and ``lm_head`` through the
    ``model`` alias below. The hidden dim is not padded (tail layout).

    ``SupportsEncoderWarmup`` lets the shared encoder warmup compile and load the
    audio tower for each block bucket before the first request.
    """

    # Bare flag, not the SupportsTranscription protocol: the upstream Qwen3-ASR
    # class owns the prompt methods, so this class only advertises the task.
    supports_transcription: bool = True
    supports_transcription_only: bool = False
    # The forward assembles the decode input_ids on the device, so the runner may send the
    # in-graph reorder arguments. The second flag lifts the runner's multimodal exclusion: the
    # audio enters only through the prefill graph (encoder cache gather by request), the decode
    # graph has no encoder inputs and the positions are plain 1-D, so the decode reorder does not
    # touch multimodal bookkeeping. VLLM_NEURON_MM_ASYNC_REORDER=0 turns it off (default on).
    supports_async_reorder = True
    supports_async_reorder_multimodal = True
    # The decode reorder may also read the previous prefill step's future (one row) through
    # async_reorder_future_ext, so the first decode after an admission needs no host read of the
    # prefill token. Default on; VLLM_NEURON_ASYNC_PREFILL_REORDER=0 turns it off.
    supports_async_reorder_prefill = True

    def __init__(self, config: Qwen3ASRConfig):
        super().__init__()

        # >>> PARALLELISM: EPD role flags (audio-encoder-only vs LM-only pools) <<<
        # Read the EPD role flags off the audio encoder's neuron config.
        # Both default False for a single-pool model.
        audio_neuron_config = (
            config.audio_config.neuron_config if config.audio_config else None
        )
        self.mm_encoder_only = bool(
            audio_neuron_config and audio_neuron_config.mm_encoder_only
        )
        self.mm_language_model_only = bool(
            audio_neuron_config and audio_neuron_config.mm_language_model_only
        )

        self.config = config
        self.text_config = config.text_config

        # <-- MODEL-SPECIFIC: audio tower. Built unless this is the LM-only EPD
        #     pool. dtype is governed by config.audio_config.torch_dtype (bf16).
        if config.audio_config is not None and not self.mm_language_model_only:
            self.audio_tower = Qwen3ASREncoder(config.audio_config)
        else:
            self.audio_tower = None

        if not self.mm_encoder_only:
            self.language_model = Qwen3ASRTextModel(config.text_config)
            logger.info(
                "qwen3_asr prefill opts: %s (requested %s, tp=%d)",
                ",".join(
                    o
                    for o, on in (
                        ("mlpfuse", self.language_model.layers[0].mlp.prefill_fuse_ok),
                        ("gqa", self.language_model.layers[0].self_attn.prefill_native_gqa),
                        ("kvblock", self.language_model.layers[0].self_attn.prefill_kv_block),
                    )
                    if on
                )
                or "stock",
                ",".join(sorted(get_prefill_opts())) or "none",
                self.language_model.world_size,
            )
        else:
            self.language_model = None

        # >>> PARALLELISM: text TP group (lm_head + logits gather) <<<
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        nc = config.text_config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        debug_logits_enabled = nc is not None and nc.debug_logits_dir is not None
        self._gather_logits = (
            nc is not None and nc.max_logprobs != 0
        ) or debug_logits_enabled

        if not self.mm_encoder_only:
            # >>> PARALLELISM: vocab-dim sharded lm_head (column parallel) <<<
            self.lm_head = neuron_nn.ColumnParallelLinear(
                config.text_config.hidden_size,
                config.text_config.vocab_size,
                bias=False,
                dtype=config.text_config.torch_dtype,
                gather_output=not self.on_device_sampling_config,
                tp_group=self.tp_group.device_group,
                weight_layout="in_out",
            )
            transposed = self.lm_head.weight_layout == "in_out"
            set_weight_loader(
                self.lm_head.weight,
                sharding_weight_loader_with_padding(
                    shard_dim=1 if transposed else 0,
                    shard_size=self.text_config.vocab_size // self.world_size,
                    num_shards=self.world_size,
                    is_storage_transposed=transposed,
                    pad_dim=0 if transposed else 1,
                    padded_size=self.text_config.hidden_size,
                    unpadded_size=self.text_config.hidden_size,
                ),
            )

            # >>> fused lm_head + greedy argmax (TP1 all-greedy only, see get_lmhead_backend) <<<
            self._fused_lmhead = (
                get_lmhead_backend() == "fused"
                and self.world_size == 1
                and self.on_device_sampling_config is not None
                and bool(self.on_device_sampling_config.all_greedy)
                and not self._gather_logits
                and self.lm_head.weight_layout == "in_out"
                and self.lm_head.bias is None
            )
            logger.info(
                "qwen3_asr lm_head backend: %s (requested %s, tp=%d, all_greedy=%s, gather_logits=%s)",
                "fused" if self._fused_lmhead else "stock",
                get_lmhead_backend(),
                self.world_size,
                bool(self.on_device_sampling_config is not None
                     and self.on_device_sampling_config.all_greedy),
                self._gather_logits,
            )

            if self.on_device_sampling_config is not None:
                self.sampler = Sampler(
                    self.on_device_sampling_config,
                    process_group=self.tp_group.device_group,
                )
            else:
                self.sampler = None
        else:
            self.lm_head = None
            self.sampler = None
            self._fused_lmhead = False

    # ------------------------------------------------------------------
    # Compiler arguments (per-graph neuronx-cc policy)
    # ------------------------------------------------------------------

    def compiler_args_for(self, graph_type, example_inputs, base):
        """Give each graph its own neuronx-cc arguments.

        This is the model's per-graph policy. The runner resolves it one time
        per graph, before the cache hash. It passes the graph type, the example
        inputs, and the base argument list. Return the full argument list for
        that graph.

        ``base`` holds the arguments at the caller level. Derive the per-graph
        arguments from it. These arguments are a default, not an override. An
        explicit ``--optimization-level`` from the caller wins, so the runner
        does not call this policy.

        Qwen3-ASR compiles the decode graph and the audio-encoder graph at
        ``-O3``. ``-O3`` disables neuronx-cc modular flow. The ``-O1`` default
        enables it, which adds a wrapper on each collective. ``-O3`` improves
        the latency of these two graphs. Prefill keeps the base level. The
        runner tags the audio-encoder graph ``"encoder"``: one tag serves each
        modality, because every encoder shares one graph path.

        Example:
            >>> model.compiler_args_for("decode", None, ["-O1"])
            ['-O3']
            >>> model.compiler_args_for("prefill", None, ["-O1"])
            ['-O1']
        """
        from vllm_neuron.utils.compiler_args_ctx import with_optimization_level

        base = list(base or [])
        if graph_type in ("decode", "encoder"):
            return with_optimization_level(base, 3)
        return base

    def _scoped_compiler_args(self, graph_type):
        """Scope this graph's resolved arguments for an in-process compile.

        Read the base arguments that the runner set on the model. Delegate to
        :meth:`compiler_args_for`. Open a libtorch scope with the result. Open a
        null scope when the runner did not enable per-graph tuning, so the base
        arguments apply.

        Example:
            >>> with model._scoped_compiler_args("encoder"):
            ...     model.audio_tower(...)  # doctest: +SKIP
        """
        from libtorch_neuronx_lite.compile.compiler_args import scoped_compiler_args

        base = getattr(self, "_neuron_base_compiler_args", None)
        args = None if base is None else self.compiler_args_for(graph_type, None, base)
        return scoped_compiler_args(args)

    # ------------------------------------------------------------------
    # Encoder warmup (SupportsEncoderWarmup)
    # ------------------------------------------------------------------

    def get_encoder(self) -> torch.nn.Module | None:
        """Return the audio tower. None on a language-only PD pool."""
        return self.audio_tower

    def build_encoder_synthetic_inputs(
        self,
        bucket: int,
        encoder_neuron_config: EncoderNeuronConfig,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Build shape-only audio tower inputs for one block-count bucket.

        Uses the planner that ``embed_multimodal`` uses, so the graph shapes match
        serving. Without this the first request of each bucket compiles and loads
        the encoder graph while serving. At DP > 1 that stalls every replica
        (16-26 s per new bucket on trn2.3xlarge at DP8).
        """
        audio_config = self.config.audio_config
        plan = plan_audio_blocks(
            [2 * audio_config.n_window],
            block_size=encoder_neuron_config.encoder_attention_block_size,
            window_tokens=audio_config.window_tokens,
            n_window=audio_config.n_window,
            n_window_infer=audio_config.n_window_infer,
            num_blocks=bucket,
            one_item_per_block=True,
            dp_size=encoder_neuron_config.dp_size,
        )
        bound_min, bound_max = plan.block_bounds()
        num_frames = plan.num_slots * plan.num_mel_frames_per_chunk
        return {
            "input_features": torch.zeros(
                1,
                audio_config.num_mel_bins,
                num_frames,
                dtype=audio_config.torch_dtype,
                device=device,
            ),
            "bound_min": bound_min.to(device),
            "bound_max": bound_max.to(device),
            "chunk_slots": plan.chunk_slots().to(device),
            "write_block_ids": torch.zeros(
                plan.num_blocks, dtype=torch.int64, device=device
            ),
        }

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def from_configs(
        cls,
        hf_config: PretrainedConfig,
        text_neuron_config: NeuronConfig = None,
        encoder_neuron_config: EncoderNeuronConfig = None,
    ):
        """Build the composed model from a raw HF config + NeuronConfig(s).

        The keyword ``encoder_neuron_config`` is the runner seam
        (``neuron_model_runner.py`` calls
        ``from_configs(hf_config=, text_neuron_config=, encoder_neuron_config=)``),
        so we accept that literal name and forward it internally into the audio
        slot.
        """
        config = Qwen3ASRConfig.from_configs(
            hf_config,
            text_neuron_config=text_neuron_config,
            audio_neuron_config=encoder_neuron_config,
        )
        return cls(config)

    # ------------------------------------------------------------------
    # Forward (decode-only: text backbone -> sampling)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        # <-- On-device audio encoder cache inputs (prefill-only), injected by
        #     the runner as mm_kwargs.
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_block_ids: torch.Tensor | None = None,
        encoder_positions: torch.Tensor | None = None,
        spec_decode_metadata=None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Audio-prefill / text-decode / speculative-verify step.

        Returns, with on-device sampling:
          * no draft configured: ``(sampled_tokens, gathered_logits)``
          * draft configured, no verify: ``(sampled_tokens, aux, gathered_logits)``
          * verify step: ``(rejection_sampled_tokens, aux, gathered_logits)``; the
            ``@async_speculative_decoding`` wrapper appends the last accepted token.
        ``aux`` is the concatenation of the captured layer inputs, ``[T, n * H]``.
        """
        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        # Prefill-future slot: the runner appends the previous prefill step's sampled ids after
        # the decode future, and the permutation indexes past the decode rows to read them.
        async_reorder_future_ext = kwargs.pop("async_reorder_future_ext", None)
        if async_reorder_future_ext is not None and "async_reorder_future" in kwargs:
            kwargs["async_reorder_future"] = torch.cat(
                [kwargs["async_reorder_future"], async_reorder_future_ext]
            )

        # Assemble the decode input_ids on the device.
        #
        # The runner gives the device future of the previous step, plus a permutation and a
        # mask that it builds on the host from the request ids. A request that continues takes
        # the reordered future. A new request, a resumed request, a row that still prefills,
        # and a padded slot take the host input_ids. The host therefore does not read the
        # sampled tokens of the previous step back.
        #
        # The arguments are absent on a step that does not use the reorder, and this block is
        # then a no-op. Remove all three arguments in every case, so a later consumer of
        # ``**kwargs`` never sees a partial set.
        #
        # Keep this block identical in every model that declares supports_async_reorder.
        # test_async_reorder.py compares them and fails on a divergence.
        async_reorder_perm = kwargs.pop("async_reorder_perm", None)
        async_reorder_future = kwargs.pop("async_reorder_future", None)
        async_reorder_mask = kwargs.pop("async_reorder_mask", None)
        if async_reorder_perm is not None:
            input_ids = torch.where(
                async_reorder_mask,
                input_ids,
                torch.index_select(async_reorder_future, 0, async_reorder_perm),
            )

        T = input_ids.shape[0]

        # >>> PARALLELISM: SP length validation <<<
        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt length {T} is too short for sequence parallelism (world_size={self.world_size}). "
                f"Use a prompt with length > {self.world_size} and divisible by {self.world_size}."
            )

        hidden_states, aux_hidden_states = self.language_model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
            encoder_embedding_buffer=encoder_embedding_buffer,
            encoder_block_ids=encoder_block_ids,
            encoder_positions=encoder_positions,
        )

        # One tensor out of the NEFF, not a list (the drafter reads [T, n * H]).
        aux = torch.cat(aux_hidden_states, dim=-1) if aux_hidden_states else None

        hidden_states_for_logits = torch.index_select(
            hidden_states, dim=0, index=sampling_positions
        )
        gathered_logits = None
        if self._fused_lmhead and logit_mask is None:
            # greedy token ids straight from the hidden states; the [B, V] logits never exist
            sampled_tokens = lmhead_argmax(hidden_states_for_logits, self.lm_head.weight)
        else:
            logits = self.lm_head(hidden_states_for_logits)

            if self._gather_logits:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)

            if self.on_device_sampling_config is None:
                return logits if aux is None else (logits, aux)

            sampled_tokens = self.sampler(
                logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
            )

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            sampled_tokens = rejection_sampler(spec_decode_metadata, sampled_tokens)
        if aux is not None:
            return sampled_tokens, aux, gathered_logits
        return sampled_tokens, gathered_logits

    # ------------------------------------------------------------------
    # Speculative decoding target interface (Eagle3 / DFlash)
    # ------------------------------------------------------------------

    @property
    def model(self) -> nn.Module:
        """The text decoder, under the name the drafters alias from (``embed_tokens``)."""
        return self.language_model

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        """Capture the input of each layer in ``layers`` (pre-layer convention)."""
        if layers is not None and self.language_model is not None:
            n = len(self.language_model.layers)
            bad = [i for i in layers if not 0 <= i < n]
            if bad:
                raise ValueError(f"aux hidden-state layers {bad} out of range [0, {n})")
            self.language_model.aux_hidden_state_layers = list(layers)

    def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:
        if self.language_model.aux_hidden_state_layers:
            return tuple(self.language_model.aux_hidden_state_layers)
        n = len(self.language_model.layers)
        return (2, n // 2, n - 3)

    # ------------------------------------------------------------------
    # KV cache wiring (text layers)
    # ------------------------------------------------------------------

    def get_kv_spec(self) -> KVSpec:
        if self.language_model is None:
            return KVSpec(layers=[])
        layers = []
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            layers.append(
                LayerSpec(
                    name=layer_name,
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        if self.language_model is None:
            return
        for i, layer in enumerate(self.language_model.layers):
            layer_name = f"layers.{i}.self_attn"
            if layer_name not in kv_caches:
                raise KeyError(
                    f"KV cache for layer {layer_name} is not initialized. "
                    "Call bind_kv_cache() before the first forward pass."
                )
            k_cache = kv_caches[layer_name][0]
            v_cache = kv_caches[layer_name][1]
            attn = layer.self_attn
            attn.k_cache = k_cache
            attn.v_cache = v_cache
            # Packed FP8 K (neuron_config.fp8_packed_kv + --kv-cache-dtype
            # fp8_e4m3) is [nb, nkh, block // 2, d, 2], one dim above V.
            attn.fp8_packed = k_cache.dim() == v_cache.dim() + 1
            if attn.fp8_packed and k_cache.dtype != torch.float8_e4m3fn:
                raise ValueError(
                    f"{layer_name}: packed K cache must be float8_e4m3fn, "
                    f"got {k_cache.dtype}"
                )
            if attn.kv_is_fp8:
                # Unit scales: the checkpoint has no KV scales.
                attn.k_scale = torch.ones(1, 1, dtype=attn.dtype, device=k_cache.device)
                attn.v_scale = torch.ones(1, 1, dtype=attn.dtype, device=k_cache.device)
                attn.k_scale_float = 1.0
                attn.v_scale_float = 1.0
            else:
                attn.k_scale = None
                attn.v_scale = None
            # Prefill keeps the 4D cache, because its index_put_ gives a head
            # index. Decode at nkh == 1 needs a 3D cache. Make that view here,
            # one time, so the decode graph gets a plain input and the in-place
            # cache update needs no copy of the pool. A packed K squeezes to the
            # kernel's 4D packed base [nb, block // 2, d, 2].
            if v_cache.dim() == 4 and v_cache.shape[1] == 1:
                attn.k_cache_3d = k_cache.squeeze(1)
                attn.v_cache_3d = v_cache.squeeze(1)
            else:
                attn.k_cache_3d = None
                attn.v_cache_3d = None

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    @classmethod
    def build_text_weight_mappings(
        cls, num_hidden_layers: int, tie_word_embeddings: bool
    ) -> dict[str, str | list[str]]:
        """Composed-model param name -> HF checkpoint key(s) for the text decoder."""
        mappings: dict[str, str | list[str]] = {
            "language_model.embed_tokens.weight": f"{HF_TEXT_PREFIX}.embed_tokens.weight",
            "language_model.norm.weight": f"{HF_TEXT_PREFIX}.norm.weight",
        }

        # tie_word_embeddings=True for Qwen3-ASR-1.7B: lm_head reads the shared
        # embedding weight; otherwise a dedicated thinker.lm_head.weight.
        if tie_word_embeddings:
            mappings["lm_head.weight"] = f"{HF_TEXT_PREFIX}.embed_tokens.weight"
        else:
            mappings["lm_head.weight"] = HF_LM_HEAD_KEY

        for layer_id in range(num_hidden_layers):
            our = f"language_model.layers.{layer_id}"
            hf = f"{HF_TEXT_PREFIX}.layers.{layer_id}"

            # Fused QKV: list value triggers fused_qkv_weight_loader on the param.
            mappings[f"{our}.self_attn.qkv_proj_weight"] = [
                f"{hf}.self_attn.q_proj.weight",
                f"{hf}.self_attn.k_proj.weight",
                f"{hf}.self_attn.v_proj.weight",
            ]
            mappings[f"{our}.self_attn.o_proj_weight"] = f"{hf}.self_attn.o_proj.weight"

            # Per-head QK-norm (identity name; no TP shard).
            mappings[f"{our}.self_attn.q_norm.weight"] = f"{hf}.self_attn.q_norm.weight"
            mappings[f"{our}.self_attn.k_norm.weight"] = f"{hf}.self_attn.k_norm.weight"

            # The 2 layer norms live in the modules that fold them in, so our
            # names carry the ``self_attn`` and ``mlp`` prefix. The HF names stay
            # at the layer level.
            mappings[f"{our}.self_attn.input_layernorm.weight"] = (
                f"{hf}.input_layernorm.weight"
            )
            mappings[f"{our}.mlp.post_attention_layernorm.weight"] = (
                f"{hf}.post_attention_layernorm.weight"
            )

            mappings[f"{our}.mlp.gate_proj_weight"] = f"{hf}.mlp.gate_proj.weight"
            mappings[f"{our}.mlp.up_proj_weight"] = f"{hf}.mlp.up_proj.weight"
            mappings[f"{our}.mlp.down_proj_weight"] = f"{hf}.mlp.down_proj.weight"

        return mappings

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load text-decoder weights (this class) + delegate audio-tower weights.

        Text: strip ``thinker.model.`` -> ``language_model.``, fuse q/k/v, tie
        lm_head to the shared embedding. Audio: delegate to the encoder's own
        loader (uses the encoder TP group, CPU-side).
        """
        if not self.mm_encoder_only:
            mappings = self.build_text_weight_mappings(
                len(self.language_model.layers),
                self.text_config.tie_word_embeddings,
            )

            checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
            rank_sharded = checkpoint.load_sharded_pipelined(
                self.rank,
                self.world_size,
                self,
                mappings,
                device,
                strict=False,
            ).state_dict

            # Cast any tensor not already the text dtype (matches VL / qwen3).
            for name, tensor in rank_sharded.items():
                if tensor.dtype != self.text_config.torch_dtype:
                    rank_sharded[name] = tensor.to(self.text_config.torch_dtype)

            self.load_state_dict(rank_sharded, strict=False, assign=True)

        # Audio tower loads its own thinker.audio_tower.* weights (encoder TP
        # group, CPU-side), independent of the text TP shard.
        if self.audio_tower is not None:
            self.audio_tower.load_weights(checkpoint_path, device="cpu", cpu_mode=True)

    # ------------------------------------------------------------------
    # Audio-fusion path
    # ------------------------------------------------------------------
    def embed_multimodal(
        self,
        input_audio_features: torch.Tensor | None = None,
        audio_feature_lengths: torch.Tensor | None = None,
        feature_attention_mask: torch.Tensor | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode audio clips into the on-device cache, in groups that fit one encoder bucket.

        With multimodal packed prefill (VLLM_NEURON_PACK_MULTIMODAL) one step can carry the
        clips of several requests. Their blocks together can exceed the largest
        ``num_encoder_input_buckets`` entry, so the clips are split, in order, into groups
        whose blocks fit the largest bucket, and each group runs one encoder call. With one
        clip per call (no packing) this is the same single call as before.
        """
        if input_audio_features is None or mm_hashes is None or len(mm_hashes) <= 1:
            return self._embed_multimodal_group(
                input_audio_features, audio_feature_lengths, feature_attention_mask,
                encoder_cache, mm_hashes, **kwargs,
            )
        if audio_feature_lengths is not None:
            lens = [int(v) for v in audio_feature_lengths.flatten().tolist()]
        elif feature_attention_mask is not None:
            lens = [int(v) for v in feature_attention_mask.sum(-1).tolist()]
        else:
            return self._embed_multimodal_group(
                input_audio_features, audio_feature_lengths, feature_attention_mask,
                encoder_cache, mm_hashes, **kwargs,
            )
        ac = self.config.audio_config
        anc = ac.neuron_config
        max_blocks = max(anc.num_encoder_input_buckets)

        def clip_blocks(mel_len: int) -> int:
            return plan_audio_blocks(
                [mel_len], block_size=anc.encoder_attention_block_size,
                window_tokens=ac.window_tokens, n_window=ac.n_window,
                n_window_infer=ac.n_window_infer, one_item_per_block=True, dp_size=1,
            ).min_blocks

        groups: list[list[int]] = []
        used = 0
        for i, n in enumerate(lens):
            b = clip_blocks(n)
            if groups and used + b <= max_blocks:
                groups[-1].append(i)
                used += b
            else:
                groups.append([i])
                used = b
        if len(groups) == 1:
            return self._embed_multimodal_group(
                input_audio_features, audio_feature_lengths, feature_attention_mask,
                encoder_cache, mm_hashes, **kwargs,
            )
        offsets = [0]
        for n in lens:
            offsets.append(offsets[-1] + n)
        for g in groups:
            lo, hi = offsets[g[0]], offsets[g[-1] + 1]
            self._embed_multimodal_group(
                input_audio_features[:, lo:hi],
                torch.tensor([lens[i] for i in g], dtype=torch.long),
                None,
                encoder_cache,
                [mm_hashes[i] for i in g],
                **kwargs,
            )

    def _embed_multimodal_group(
        self,
        input_audio_features: torch.Tensor | None = None,
        audio_feature_lengths: torch.Tensor | None = None,
        feature_attention_mask: torch.Tensor | None = None,
        encoder_cache=None,
        mm_hashes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Encode audio clips and allocate+write into the on-device cache.

        The runner groups mm_kwargs by modality, so one call carries only audio items.
        It plans the block-packed chunk layout, reserves cache blocks per clip, packs
        the mel into one whole-chunk stream, and runs the encoder in cache-write mode.
        The encoder scatter-writes into cache.buffer.

        Args:
            input_audio_features: [num_mel_bins, sum_F] flat mel, concatenated over
                clips along the frame axis (upstream flat_from_sizes, dim=1),
                unpadded and not chunk-aligned.
            audio_feature_lengths: [num_clips] valid mel frames per clip.
            feature_attention_mask: [num_clips, max_F] mel mask; the fallback source
                for the per-clip length (matches upstream _parse_and_validate_audio).
            encoder_cache: EncoderCacheBlocks (buffer, allocate, scratch_block_id).
            mm_hashes: one identifier per clip, in clip order.
        """
        from vllm_neuron.vllm.worker.encoder_cache_blocks import EncoderCacheBlocks

        if input_audio_features is None:
            raise ValueError(
                "embed_multimodal requires input_audio_features for the audio modality."
            )
        cache: EncoderCacheBlocks = encoder_cache
        ac = self.config.audio_config
        audio_neuron_config = ac.neuron_config
        t_start = _time.perf_counter()

        # 1. Per-clip valid mel lengths. Prefer explicit lengths; else the mask.
        if audio_feature_lengths is not None:
            feature_lens = [int(v) for v in audio_feature_lengths.flatten().tolist()]
        elif feature_attention_mask is not None:
            feature_lens = [int(v) for v in feature_attention_mask.sum(-1).tolist()]
        else:
            raise ValueError(
                "embed_multimodal needs audio_feature_lengths or "
                "feature_attention_mask to derive the per-clip mel length."
            )
        num_clips = len(feature_lens)
        if mm_hashes is None or len(mm_hashes) != num_clips:
            raise ValueError(
                f"embed_multimodal expects one mm_hash per clip: got "
                f"{0 if mm_hashes is None else len(mm_hashes)} hashes for "
                f"{num_clips} clips."
            )

        block_size = audio_neuron_config.encoder_attention_block_size
        dp_size = audio_neuron_config.dp_size

        # 2. Plan the block-packed layout and 1D-bucket it in one pass. The slot
        #    unit is one base chunk. plan packs segments (full windows and clip
        #    tails) into blocks, then picks the smallest bucket that fits. Buckets
        #    hold block counts. one_item_per_block is required by the cache (one
        #    mm_item per block run).
        buckets = audio_neuron_config.num_encoder_input_buckets
        if not buckets:
            raise ValueError(
                "num_encoder_input_buckets must be configured (non-empty) for audio."
            )
        plan = plan_audio_blocks(
            feature_lens,
            block_size=block_size,
            window_tokens=ac.window_tokens,
            n_window=ac.n_window,
            n_window_infer=ac.n_window_infer,
            buckets=buckets,
            one_item_per_block=True,
            dp_size=dp_size,
        )
        num_blocks = plan.num_blocks
        needed_blocks = plan.min_blocks
        slots_per_block = plan.slots_per_block

        # 3. Allocate cache blocks per clip. The block count follows the plan (one
        #    clip per block run), NOT dense output tokens, so the cache reserves
        #    the same blocks the encoder writes. Real tokens per block sum the
        #    clip's chunk lengths in that block and skip the pad tail.
        cache_block_map: list[list[int]] = []
        for i in range(num_clips):
            slots = plan.clip_slots[i]
            tokens_per_block = [
                sum(plan.chunk_lens[s] for s in slots[b : b + slots_per_block])
                for b in range(0, len(slots), slots_per_block)
            ]
            cache_block_map.append(cache.allocate(mm_hashes[i], tokens_per_block))

        # 4. CPU preprocessing off the plan.
        chunk_slots = plan.chunk_slots()
        bound_min, bound_max = plan.block_bounds()

        # 5. Pack the mel into a whole-chunk stream, then 1D-bucket it. Split the
        #    flat mel by valid lengths, pad each clip up to whole base chunks (1s
        #    granularity), and concat -> the compact real-chunk stream. Then pad
        #    up to num_slots chunks so F = num_slots * num_mel_frames_per_chunk: num_chunks ==
        #    num_slots is pinned by the bucketed num_blocks, so the conv and
        #    index_select shapes are static. The conv stays block-bucketed (no
        #    chunk-count compile dimension), so it also runs on the pad chunks; the
        #    bounds mask them and chunk_slots never references them.
        num_mel_frames_per_chunk = 2 * ac.n_window  # mel frames in one base chunk
        num_mel_bins = input_audio_features.shape[0]
        clip_mels = torch.split(input_audio_features, feature_lens, dim=1)
        parts = []
        for clip_mel, valid in zip(clip_mels, feature_lens):
            padded = -(-valid // num_mel_frames_per_chunk) * num_mel_frames_per_chunk
            buf = input_audio_features.new_zeros(num_mel_bins, padded)
            buf[:, :valid] = clip_mel
            parts.append(buf)
        input_features = torch.cat(parts, dim=1).unsqueeze(0)  # [1, num_mel_bins, F]
        target_F = (
            plan.num_slots * num_mel_frames_per_chunk
        )  # num_blocks * slots_per_block * 100
        if input_features.shape[-1] < target_F:
            input_features = torch.nn.functional.pad(
                input_features, (0, target_F - input_features.shape[-1])
            )

        # 6. write_block_ids: flatten the per-clip cache blocks in clip order; pad
        #    the trailing (bucket) blocks with the scratch block id.
        flat_cache_blocks = [b for blocks in cache_block_map for b in blocks]
        write_block_ids = torch.tensor(
            flat_cache_blocks
            + [cache.scratch_block_id] * (num_blocks - len(flat_cache_blocks)),
            dtype=torch.int64,
        )

        # 7. Move to device, dispatch the encoder in cache-write mode (input-output
        #    alias on cache.buffer). The last dim is output_dim (post-projector).
        #    Scope the "encoder" graph arguments, so the compiled audio-encoder
        #    graph hashes to the same arguments (-O3) as the capture and the warmup.
        device = next(self.audio_tower.parameters()).device
        with self._scoped_compiler_args("encoder"):
            self.audio_tower(
                input_features.to(dtype=ac.torch_dtype, device=device),
                bound_min.to(device),
                bound_max.to(device),
                chunk_slots.to(device),
                cache.buffer,
                write_block_ids.to(device),
            )
        logger.debug(
            "[embed_multimodal] %d clips, %d blocks (needed %d): %.1fms",
            num_clips,
            num_blocks,
            needed_blocks,
            (_time.perf_counter() - t_start) * 1000,
        )
