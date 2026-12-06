# SPDX-License-Identifier: Apache-2.0
"""
Gemma4 BF16 Text Decoder (31B and E-variants)
=============================================

Ported from the Gemma2 implementation for the Neuron backend.

Key differences from Gemma2:
  - Heterogeneous layers: SWA (head_dim=256, 16 KV heads) and Global
    (head_dim=512, 4 KV heads) with different RoPE configs per layer
  - attention_k_eq_v on global layers (V = K, no v_proj in checkpoint)
  - QK normalization (RMSNorm) after projection
  - V normalization (RMSNorm without learnable scale)
  - layer_scalar per layer (learned multiplicative factor)
  - Partial RoPE for global layers (only 25% of dims get rotation)
  - scaling=1.0 (no 1/sqrt(head_dim) query scaling)
  - GeGLU activation (gelu_pytorch_tanh)
  - Scaled embeddings (multiply by sqrt(hidden_size))
  - 4 norms per layer (input, post_attn, pre_ffn, post_ffn)
  - final_logit_softcapping = 30.0
  - tie_word_embeddings = True

E-variants (E2B/E4B) add two features, both off for 31B:
  - Per-layer input embeddings (PLE): a second, vocab-sharded embedding table
    plus a context projection give a [T, L, P] input. Each decoder layer adds a
    gated PLE residual after its MLP (see Gemma4Model._per_layer_inputs and
    Gemma4DecoderLayer.forward).
  - KV sharing: the last num_kv_shared_layers layers project Q only. Each one
    reads the K/V of the last non-shared layer of its type: the current
    chunk's K/V from the shared_kv dict of the forward, the prior from the
    source layer's cache. These layers have no KV-cache spec of their own.

Supported parallelism: TP, SP, DP.


KERNEL MAP -- which kernel actually runs
----------------------------------------
Read this before adding a kernel path. Every entry below was traced from the
call site, not from a docstring. All NKI kernels are reached via
``libtorch_neuronx_lite.nki.nki_hop.wrap_nki``.

| stage                  | call site                | kernel                                        | gate (default)                |
|------------------------|--------------------------|-----------------------------------------------|-------------------------------|
| Prefill attn, SWA      | ``NF.flash_attention`` (+ last-window prior on chunked prefill) | ``nkilib.core.attention.attention_cte`` | ``VLLM_NEURON_GEMMA4_SWA_PREFILL_KERNEL=1`` |
| Prefill attn, GLOBAL   | ``NF.flash_attention``   | ``nkilib.core.attention.attention_cte``       | ``VLLM_NEURON_GEMMA4_GLOBAL_PREFILL_KERNEL=1`` |
| Decode attn, GLOBAL    | ``attention_tkg_raw``    | ``nkilib.core.attention.attention_tkg``       | ``VLLM_NEURON_GEMMA4_DECODE_BACKEND=tkg``      |
| Decode attn + o_proj, SWA | ``attention_tkg_raw_oproj_partitioned`` | ``nkilib.models.gemma4.attention.attention_tkg`` (``partitioned_kv_load``) + ``nkilib output_projection_tkg`` | ``VLLM_NEURON_GEMMA4_TKG_FUSE_OPROJ=1`` (sliding layers only) |
| Decode mask            | in-kernel (``attention_tkg`` builds it from the position ids) | -- | -- |
| MLP                    | ``NF.mlp``               | ``nkilib.core.mlp.mlp`` (pre-FFN RMSNorm fused in-kernel) | -- |
| QKV + QK-norm + RoPE   | ``NF.qkv_proj`` (prefill, 1 KV head per rank only) | ``nkilib.core.qkv.qkv`` | -- |
| O projection           | ``torch.matmul`` (fused into the SWA decode kernel) | **none** on the unfused paths | -- |
| Backbone RMSNorm       | ``Gemma4RMSNorm`` / ``_fused_norm_residual`` | **none** -- plain torch, fp32 accumulate | -- |
| Sampler top-k          | ``vllm_neuron/nn/sampler.py`` | vendored ``rotational_topk``             | ``VLLM_NEURON_GEMMA4_SHARDED_SAMPLER=1``       |
| KV-cache write         | ``index_put_`` (torch)   | **none** -- plain torch scatter               | --                            |
| Embedding              | ``VocabDimShardedEmbedding`` | **none** -- plain torch                   | --                            |

The nkilib fused decode megakernel (``attention_block_tkg``) is NOT used: it has
no V-norm hook (Gemma4 needs ``Gemma4VNorm``) and its in-kernel cache update and
output projection need d_head <= 128. QKV / QK-norm / V-norm / RoPE therefore run
in torch on the decode path and only attention-only kernels are called.

SILENT-FALLBACK TRAP: ``_can_use_flash_attention_kernel`` / ``can_run_kernel``
return False -> a **silent** torch fallback. Setting the env gate to 1 does NOT
prove the kernel ran. Verify from the compiled artifact (or a NEFF/profile),
never from the flag or the log alone.
"""

import logging
import os

import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed.parallel_state import get_tp_group
from vllm.model_executor.models.interfaces import SupportsEagle3

from vllm_neuron import envs
import vllm_neuron.functional as NF
from vllm_neuron.functional.mlp import gelu_tanh
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.functional.recurrent_state import read_cache_rows, write_cache_rows
from vllm_neuron.model.gemma4.kv_pair_read import kv_pair_read, packed_k_rmw, prewarm_packed_k_rmw
from vllm_neuron.model.gemma4.attention_tkg_raw import attention_tkg_raw
from vllm_neuron.model.gemma4.attention_tkg_raw_oproj_partitioned import (
    attention_tkg_raw_oproj_partitioned,
)

from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.functional.moe import router_top8_kernel as _RT8
from vllm_neuron.functional.moe import router_prefill_kernel as _RPK
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.vllm.spec_decode.decorator import async_speculative_decoding
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    fused_qkv_weight_loader,
    set_weight_loader,
    sharding_weight_loader,
    with_rank_override,
)

import nki.language as nl
from nkilib.core.moe.moe_cte.moe_cte import MoECTEImplementation
from nkilib.core.utils.common_types import (
    ActFnType,
    ExpertAffinityScaleMode,
    NormType,
)

from transformers import PretrainedConfig
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.functional.argmax import sharded_greedy_argmax
from vllm_neuron.functional.attention.attention_decode_mask import maybe_transpose_mask_for_qk_swap

import vllm_neuron.nn as nxdi_nn
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding

from .config import Gemma4Config

# The sliding-window decode read frame. The runner pads the SWA block table so
# the kernel's derived DMA block length is at least SWA_MIN_KERNEL_BLOCK_LEN
# blocks (8 -> a 2048-token frame at P_MAX*LNC), and the partitioned decode kernel
# batch-shards priors up to SWA_BATCH_SHARD_SPRIOR_MAX tokens. The two describe
# the SAME frame and must move together, as (8, 2048) or (1, 1280); the shipped
# pair is the equivalence-validated one.
SWA_MIN_KERNEL_BLOCK_LEN = 8
SWA_BATCH_SHARD_SPRIOR_MAX = 2048

# The fused output-projection decode kernel accumulates its result on the
# partition axis and supports at most this many decode rows (bs * s_active)
# per launch; the model falls back to the unfused kernel above it.
FUSED_OPROJ_MAX_ROWS = 128

# Fused decode epilogue of the MoE layers (VLLM_NEURON_GEMMA4_MOE_EPILOGUE_KERNEL=1).
MOE_EPILOGUE_KERNEL = os.environ.get("VLLM_NEURON_GEMMA4_MOE_EPILOGUE_KERNEL", "0") == "1"
_MOE_EPI_WRAPPED = None
if MOE_EPILOGUE_KERNEL:
    # Built at import: a lazily set module global becomes a Dynamo guard and
    # forces a recompile when it changes after the first trace.
    import nki as _nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki as _wrap_nki

    from .moe_epilogue_kernel import gemma4_moe_epilogue_kernel as _epi_k

    _MOE_EPI_WRAPPED = _wrap_nki(_nki.jit()(_epi_k))
ATTN_EPILOGUE_KERNEL = os.environ.get("VLLM_NEURON_GEMMA4_ATTN_EPILOGUE_KERNEL", "0") == "1"
_ATTN_EPI_WRAPPED = None
if ATTN_EPILOGUE_KERNEL:
    import nki as _nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki as _wrap_nki

    from .moe_epilogue_kernel import gemma4_norm_residual_kernel as _nr_k

    _ATTN_EPI_WRAPPED = _wrap_nki(_nki.jit()(_nr_k))
DECODE_NORM_KERNEL = os.environ.get("VLLM_NEURON_GEMMA4_DECODE_NORM_KERNEL", "0") == "1"
_NORM_WRAPPED = None
if DECODE_NORM_KERNEL:
    import nki as _nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki as _wrap_nki

    from .moe_epilogue_kernel import gemma4_rmsnorm_kernel as _rn_k

    _NORM_WRAPPED = _wrap_nki(_nki.jit()(_rn_k))


def _decode_rmsnorm(norm, x, out_cols=0):
    """Decode RMSNorm on the NKI kernel; torch Gemma4RMSNorm otherwise."""
    if not (DECODE_NORM_KERNEL and x.dim() == 2 and can_run_kernel(x)):
        y = norm(x)
        if out_cols and out_cols > y.shape[-1]:
            y = F.pad(y, (0, out_cols - y.shape[-1]))
        return y
    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    return _NORM_WRAPPED[get_logical_nc_config()](
        x.contiguous(), norm.weight.contiguous(), eps=float(norm.variance_epsilon), out_cols=int(out_cols)
    )


def _moe_epilogue(both, residual, w1, w2, w, layer_scalar, eps):
    from vllm_neuron.utils.hardware_config import get_logical_nc_config

    return _MOE_EPI_WRAPPED[get_logical_nc_config()](
        both.contiguous(),
        residual.contiguous(),
        w1.contiguous(),
        w2.contiguous(),
        w.contiguous(),
        layer_scalar.reshape(1).contiguous(),
        eps=float(eps),
    )

logger = logging.getLogger(__name__)


# =============================================================================
# Section 1: RMS Normalization
# Gemma4 uses standard RMSNorm (weight * normed) not (1+weight) * normed.
# =============================================================================


class Gemma4RMSNorm(nn.Module):
    """Standard RMSNorm with weight scaling."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        # Multiply by the weight in float32 and round once, as HF does. A bf16
        # round before the multiply adds a second rounding error.
        return (hidden_states * self.weight.float()).to(input_dtype)


class Gemma4VNorm(nn.Module):
    """RMSNorm WITHOUT learnable scale (applied to V states in attention)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x.to(input_dtype)


# =============================================================================
# Section 2: Rotary Position Embedding
# Gemma4 has per-layer RoPE: SWA uses standard theta=10000, full rotation.
# Global uses theta=1000000, partial_rotary_factor=0.25.
# =============================================================================


def _apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Interleaved RoPE (rotate_half style)."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos + rotated * sin


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to query and key tensors.

    For proportional RoPE (global layers), cos/sin span the full head_dim.
    Non-rotary positions have cos=1, sin=0, so they pass through unchanged.

    Args:
        q: [Nh, T, Dh], k: [Nkv, T, Dh]
        cos: [1, T, head_dim], sin: [1, T, head_dim]
            (already broadcast-ready; Gemma4RotaryEmbedding.forward emits the
            leading singleton dim so the unsqueeze is not repeated per layer)

    Returns:
        Rotated (q, k) tensors
    """
    return _apply_rotary_emb(q, cos, sin), _apply_rotary_emb(k, cos, sin)


class Gemma4RotaryEmbedding(nn.Module):
    """Per-layer Rotary Position Embedding (proportional RoPE).

    Each layer has its own rope_theta and head_dim. For global layers with
    partial_rotary_factor=0.25, only 25% of the head dimensions are rotated,
    but the cos/sin tensors span the full head_dim (with cos=1, sin=0 for
    non-rotary positions).

    This matches the HuggingFace "proportional" RoPE implementation:
      - inv_freq denominator is always head_dim (not rotary_dim)
      - Non-rotary dimensions get zero-frequency entries (cos=1, sin=0)
      - rotate_half is applied to the full head_dim vector
    """

    def __init__(self, head_dim: int, rope_theta: float, partial_rotary_factor: float):
        super().__init__()
        self.rope_theta = rope_theta
        self.head_dim = head_dim
        self.partial_rotary_factor = partial_rotary_factor
        self.rope_angles = int(partial_rotary_factor * head_dim // 2)
        self.nope_angles = head_dim // 2 - self.rope_angles

    # NOTE: do NOT memoize inv_freq in a plain dict keyed by device. Dynamo
    # guards on the dict's contents (`___dict_contains(device(...), _inv_freq_cache)`),
    # so the first traced call populates it and the next call fails the guard ->
    # recompile -> RuntimeError under the runner's 'fail_on_recompile' stance.
    # A cache here is redundant anyway: the backbone's shared per-layer-type
    # tables already cut this chain from 60 emissions per step down to 2.
    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        inv_freq_rotated = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(
                    0, 2 * self.rope_angles, 2, dtype=torch.float, device=device
                )
                / self.head_dim
            )
        )
        if self.nope_angles > 0:
            inv_freq = torch.cat(
                [
                    inv_freq_rotated,
                    torch.zeros(self.nope_angles, dtype=torch.float, device=device),
                ]
            )
        else:
            inv_freq = inv_freq_rotated
        return inv_freq

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute cos/sin embeddings for given positions.

        Returns:
            cos, sin: both of shape [1, T, head_dim], already broadcast-ready
            against q [Nh, T, Dh] / k [Nkv, T, Dh] (the leading singleton is
            emitted here so apply_rotary_pos_emb need not unsqueeze per layer).
            Non-rotary positions have cos=1, sin=0 (pass-through).
        """
        inv_freq = self._compute_inv_freq(device)  # [head_dim//2]
        inv_freq_expanded = inv_freq[:, None]  # [head_dim//2, 1]
        positions_expanded = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq_expanded @ positions_expanded).transpose(
            0, 1
        )  # [T, head_dim//2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, head_dim]
        # unsqueeze(0) here instead of in apply_rotary_pos_emb: with the
        # per-(layer-type) table cache below, this reshape is traced twice per
        # step total rather than twice per layer (120x -> 4x at 60 layers).
        return (
            emb.cos().to(dtype=dtype).unsqueeze(0),
            emb.sin().to(dtype=dtype).unsqueeze(0),
        )


# =============================================================================
# Section 3: Attention
# Heterogeneous: each layer has its own head_dim, KV heads, RoPE config.
# QK norm + V norm applied after projection.
# Scaling = 1.0 (no 1/sqrt(head_dim) applied in attention).
# =============================================================================


class Gemma4Attention(nn.Module):
    """Multi-head attention with per-layer heterogeneous dimensions.

    Key features:
      - head_dim varies per layer (256 for SWA, 512 for global)
      - KV head count varies per layer (16 for SWA, 4 for global)
      - QK normalization via RMSNorm after projection
      - V normalization (RMSNorm without learnable scale)
      - Partial RoPE for global layers (factor=0.25)
      - scaling=1.0 (passed to attention kernels)
    """

    # The runner binds this layer's own [num_blocks, kv_heads, block_size,
    # head_dim] cache, or, with use_canonical_kv_layout on the native route, the
    # canonical layout of the pooled buffer (the sliding layout, which a global
    # layer shares). Reads reshape the canonical tensor to this layer's layout
    # inside the traced forward. Writes go through _write_kv, which scatters into
    # the bound tensor itself: neuronx-cc rejects a scatter through a reshape of
    # a cache input.
    kv_block_size: int | None = None

    def _own_kv_layout(self, cache: torch.Tensor) -> bool:
        return self.kv_block_size is None or tuple(cache.shape[1:]) == (
            self.num_key_value_heads_per_rank,
            self.kv_block_size,
            self.head_dim,
        )

    def _cache_view(self, cache: torch.Tensor | None) -> torch.Tensor | None:
        if cache is None or self._own_kv_layout(cache):
            return cache
        return cache.view(
            -1, self.num_key_value_heads_per_rank, self.kv_block_size, self.head_dim
        )

    def _write_kv(
        self,
        block_indices: torch.Tensor,
        head_indices: torch.Tensor,
        position_indices: torch.Tensor,
        k_rows: torch.Tensor,
        v_rows: torch.Tensor,
        pair_aligned: bool = False,
        run_len: int = 0,
    ) -> None:
        """Write [n, head_dim] K/V rows at (block, head, position) of this layer.

        On a canonical cache with a narrower head_dim, each row covers
        head_dim // canonical_head_dim consecutive canonical rows of its block,
        so the scatter targets the bound tensor with no reshape.
        """
        k_cache, v_cache = self._k_cache_buf, self._v_cache_buf
        if self._packed_k:
            self._write_k_packed(
                block_indices, head_indices, position_indices, k_rows, pair_aligned, run_len
            )
            self._write_rows(v_cache, block_indices, head_indices, position_indices, v_rows)
            return
        if self._own_kv_layout(k_cache):
            indices = (block_indices, head_indices, position_indices)
            k_cache.index_put_(indices, k_rows)
            v_cache.index_put_(indices, v_rows)
            return
        _, _, canon_block, canon_dim = k_cache.shape
        split = self.head_dim // canon_dim
        row = (head_indices * self.kv_block_size + position_indices) * split
        row = row.repeat_interleave(split) + torch.arange(
            split, dtype=row.dtype, device=row.device
        ).repeat(row.shape[0])
        indices = (
            block_indices.repeat_interleave(split),
            row // canon_block,
            row % canon_block,
        )
        k_cache.index_put_(indices, k_rows.reshape(-1, canon_dim))
        v_cache.index_put_(indices, v_rows.reshape(-1, canon_dim))

    def _write_rows(self, cache, block_indices, head_indices, position_indices, rows):
        """index_put_ of [n, head_dim] rows into one bound cache (own or canonical layout)."""
        if self._own_kv_layout(cache):
            cache.index_put_((block_indices, head_indices, position_indices), rows)
            return
        _, _, canon_block, canon_dim = cache.shape
        split = self.head_dim // canon_dim
        row = (head_indices * self.kv_block_size + position_indices) * split
        row = row.repeat_interleave(split) + torch.arange(
            split, dtype=row.dtype, device=row.device
        ).repeat(row.shape[0])
        cache.index_put_(
            (block_indices.repeat_interleave(split), row // canon_block, row % canon_block),
            rows.reshape(-1, canon_dim),
        )

    # Packed FP8 K cache (VLLM_NEURON_GEMMA4_FP8_PACKED_K=1). Each
    # (block, head) slab of block_len x head_dim fp8 bytes is stored as
    # [block_len // 2, head_dim, 2]: positions 2p and 2p+1 interleaved per channel,
    # the layout nkilib attention_tkg reads with fp8_packed=True (one DMA transpose
    # per 128-wide d-tile, no PE transposes). Same bytes per slab, so the runner's
    # allocation, block ids and the pooled canonical buffer are unchanged. V is
    # not packed.
    # "1": all layers; "global": the full-attention layers only (d_head 512 at
    # full context, where the kernel resizes to block_len >= 32 and the DMA
    # transpose wins; at the SWA frame's block_len 8-16 the PE path is as fast).
    @property
    def _packed_k(self) -> bool:
        mode = os.environ.get("VLLM_NEURON_GEMMA4_FP8_PACKED_K", "0")
        return (
            (mode == "1" or (mode == "global" and self.is_global))
            and self._k_cache_buf is not None
            and self._k_cache_buf.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
        )

    def _unpack_k(self, k: torch.Tensor) -> torch.Tensor:
        """[..., block_len, head_dim] packed K slabs -> position-major."""
        if not self._packed_k:
            return k
        *lead, bl, d = k.shape
        return k.reshape(*lead, bl // 2, d, 2).transpose(-1, -2).reshape(*lead, bl, d)

    def _pair_row_indices(self, cache, block_indices, head_indices, pair_indices):
        """Indices of the [2 * head_dim] packed pair row (pair p of a slab) in ``cache``."""
        _, d1, d2, cdim = cache.shape
        kbs = self.kv_block_size if self.kv_block_size is not None else d2
        width = 2 * self.head_dim
        m = width // cdim
        q = (head_indices * kbs * self.head_dim + pair_indices * width) // cdim
        q = q.repeat_interleave(m) + torch.arange(m, dtype=q.dtype, device=q.device).repeat(
            q.shape[0]
        )
        return (block_indices.repeat_interleave(m), q // d2, q % d2), m, cdim

    def _write_k_packed(
        self,
        block_indices,
        head_indices,
        position_indices,
        k_rows,
        pair_aligned=False,
        run_len=0,
    ):
        """Write [n, head_dim] fp8 K rows into the packed K cache.

        ``pair_aligned`` (prefill): every request's run of rows starts at an even
        position and is contiguous, so a pair is always rows (2q, 2q + 1) of this
        write and no cache read is needed. A run ending on an even position fills
        the odd slot with the next row's bytes; that slot is not yet written and
        is masked until its own token is written (by the read-merge-write path).

        A row fills one parity slot of its pair; the pair is read, merged and
        written back whole (2 * head_dim contiguous bytes). The other slot comes
        from the neighbouring row of this write when it holds the partner
        position (consecutive tokens of one request), else from the cache.
        Rows that share a pair write identical bytes, so scatter order is moot.
        """
        cache = self._k_cache_buf
        n = k_rows.shape[0]
        d = self.head_dim
        if not pair_aligned and os.environ.get("VLLM_NEURON_GEMMA4_PACKED_K_DECODE", "rmw") == "kernel":
            # One aliased NKI call per parity pass: the kernel reads each pair
            # row, keeps the other slot and writes this row's bytes into its
            # slot (chunk = (pair_row & keep) | new). Nothing outside the NKI
            # call reads or scatters the pooled buffer, which is what made
            # neuronx-cc copy the whole pool per global layer. Even rows go
            # first, then odd rows, so two rows of one pair compose.
            par = position_indices % 2
            idx, m, cdim = self._pair_row_indices(
                cache, block_indices, head_indices, position_indices // 2
            )
            _, d1, d2, _ = cache.shape
            flat = ((idx[0] * d1 + idx[1]) * d2 + idx[2]).view(n, m)
            u8 = torch.uint8
            rows_b = k_rows.view(u8)
            zero = torch.zeros_like(rows_b)
            ff = torch.full_like(rows_b, 255)
            garbage = cache.shape[0] * d1 * d2 + 1  # out of range: the kernel skips it
            for p_ in (0, 1):
                sel = (par == p_).view(n, 1)
                if p_ == 0:
                    new = torch.stack([rows_b, zero], dim=-1)
                    keep = torch.stack([zero, ff], dim=-1)
                else:
                    new = torch.stack([zero, rows_b], dim=-1)
                    keep = torch.stack([ff, zero], dim=-1)
                rows_idx = torch.where(sel, flat, torch.full_like(flat, garbage))
                packed_k_rmw(
                    cache.reshape(-1, d2, cdim),
                    rows_idx.reshape(-1),
                    new.reshape(n * m, cdim),
                    keep.reshape(n * m, cdim),
                    width=cdim,
                )
            return
        if run_len and os.environ.get("VLLM_NEURON_GEMMA4_PACKED_K_DECODE", "kernel") == "runs":
            # Decode / verify: rows are runs of ``run_len`` consecutive positions
            # (one run per request and KV head). A pair is complete inside the
            # run except at the run's first row when its position is odd: that
            # row's partner is in the cache. Write whole pairs from neighbouring
            # rows (no cache read), skip the first-odd rows (redirected to the
            # garbage block), and write every run's first row as single bytes into
            # its own parity slot. A run ending on an even position fills the odd
            # slot with another row's bytes; it is masked until written.
            # No cache read keeps neuronx-cc from copying the pooled buffer to
            # keep a pre-write version alive (measured: 126 MB per global layer).
            par = position_indices % 2
            i = torch.arange(n, dtype=position_indices.dtype, device=k_rows.device)
            first = (i % run_len) == 0
            lo_i = (i - par).clamp(0, n - 1)
            hi_i = (i - par + 1).clamp(0, n - 1)
            garbage = cache.shape[0] - 1
            skip = first & (par == 1)
            blk = torch.where(skip, torch.full_like(block_indices, garbage), block_indices)
            idx, m, cdim = self._pair_row_indices(cache, blk, head_indices, position_indices // 2)
            pairs = torch.stack(
                [k_rows.index_select(0, lo_i), k_rows.index_select(0, hi_i)], dim=-1
            )
            cache.index_put_(idx, pairs.reshape(n * m, cdim))
            # Single-byte writes of the first rows into their parity slot.
            fi = torch.arange(0, n, run_len, dtype=position_indices.dtype, device=k_rows.device)
            nf = fi.shape[0]
            fidx, _, _ = self._pair_row_indices(
                cache,
                block_indices.index_select(0, fi),
                head_indices.index_select(0, fi),
                position_indices.index_select(0, fi) // 2,
            )
            _, d1, d2, _ = cache.shape
            prow = ((fidx[0] * d1 + fidx[1]) * d2 + fidx[2]).view(nf, m)
            c = torch.arange(d, dtype=prow.dtype, device=prow.device)
            byte = (
                prow[:, (2 * c) // cdim] * cdim
                + ((2 * c) % cdim).view(1, d)
                + position_indices.index_select(0, fi).view(nf, 1) % 2
            )
            cache.view(-1).index_put_(
                (byte.reshape(-1),), k_rows.index_select(0, fi).reshape(-1)
            )
            return
        if pair_aligned:
            par = position_indices % 2
            i = torch.arange(n, dtype=position_indices.dtype, device=k_rows.device)
            lo_i = (i - par).clamp(0, n - 1)
            hi_i = (i - par + 1).clamp(0, n - 1)
            idx, m, cdim = self._pair_row_indices(
                cache, block_indices, head_indices, position_indices // 2
            )
            pairs = torch.stack(
                [k_rows.index_select(0, lo_i), k_rows.index_select(0, hi_i)], dim=-1
            )
            cache.index_put_(idx, pairs.reshape(n * m, cdim))
            return
        par = position_indices % 2
        pair = position_indices // 2
        step = 1 - 2 * par
        j = (torch.arange(n, dtype=position_indices.dtype, device=k_rows.device) + step).clamp(
            0, n - 1
        )
        has_new = (
            (block_indices[j] == block_indices)
            & (head_indices[j] == head_indices)
            & (position_indices[j] == position_indices + step)
        ).view(n, 1)
        idx, m, cdim = self._pair_row_indices(cache, block_indices, head_indices, pair)
        # Merge on the raw bytes: neuronx-cc rejects a select on fp8 tensors
        # (NCC_IBVF027). Arithmetic masks keep it to multiplies and adds.
        u8 = torch.uint8
        rows_b = k_rows.view(u8).to(torch.int16)
        # Pair read through the NKI row kernel: a torch gather from the cache
        # input lowers to ~20 ms of serialized DMAs per layer (measured).
        _, d1, d2, _ = cache.shape
        flat = (idx[0] * d1 + idx[1]) * d2 + idx[2]
        # Pass the bound cache itself: a dtype view of a pooled buffer as an
        # NKI operand makes neuronx-cc copy the whole buffer.
        _rd = (
            kv_pair_read
            if os.environ.get("VLLM_NEURON_GEMMA4_PACKED_K_READ", "own") == "own"
            else (lambda c, f, width: read_cache_rows(c, f, width=width))
        )
        old = (
            # Same operand shape as the attention call ([rows, block, dim]):
            # differently shaped operands of one pooled buffer make neuronx-cc
            # copy the whole buffer per call.
            _rd(cache.reshape(-1, d2, cdim), flat, width=cdim)
            .view(u8)
            .reshape(n, d, 2)
            .to(torch.int16)
        )
        e = (par == 0).view(n, 1).to(torch.int16)
        hn = has_new.to(torch.int16)
        old_partner = e * old[:, :, 1] + (1 - e) * old[:, :, 0]
        partner = hn * rows_b[j] + (1 - hn) * old_partner
        lo = e * rows_b + (1 - e) * partner
        hi = e * partner + (1 - e) * rows_b
        merged = torch.stack([lo, hi], dim=-1).to(u8).view(cache.dtype)
        if (
            os.environ.get("VLLM_NEURON_GEMMA4_PACKED_K_WRITE", "scatter") == "kernel"
            and merged.device.type != "cpu"
        ):
            # Aliased NKI row write on the attention operand shape: an
            # index_put_ scatter next to the NKI calls made neuronx-cc copy
            # the whole pooled buffer once per global layer.
            write_cache_rows(
                cache.reshape(-1, d2, cdim), flat, merged.reshape(n * m, cdim), width=cdim
            )
            return
        cache.index_put_(idx, merged.reshape(n * m, cdim))

    @property
    def k_cache(self) -> torch.Tensor | None:
        return self._cache_view(self._k_cache_buf)

    @k_cache.setter
    def k_cache(self, cache: torch.Tensor | None) -> None:
        self._k_cache_buf = cache

    @property
    def v_cache(self) -> torch.Tensor | None:
        return self._cache_view(self._v_cache_buf)

    @v_cache.setter
    def v_cache(self, cache: torch.Tensor | None) -> None:
        self._v_cache_buf = cache

    def __init__(self, config: Gemma4Config, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads

        # Per-layer dimensions
        self.head_dim = config.get_layer_head_dim(layer_idx)
        self.num_key_value_heads = config.get_layer_num_kv_heads(layer_idx)
        self.is_global = config.is_global_layer(layer_idx)
        self.k_eq_v = self.is_global and config.attention_k_eq_v
        self.layer_type = config.layer_types[layer_idx]

        # E-variant KV sharing. A KV-shared layer projects Q only and reads the
        # K/V of ``kv_layer_idx`` (the last non-shared layer of its type): the
        # current chunk's K/V from the ``shared_kv`` dict the source layer fills
        # in the same forward, the prior from the source layer's cache. It has
        # no cache, attention metadata or KV-cache spec of its own, so every
        # metadata lookup goes through ``attn_layer_name``.
        self.is_kv_shared = config.is_kv_shared_layer(layer_idx)
        self.kv_layer_idx = config.kv_source_layer(layer_idx)
        self.stores_shared_kv = config.stores_shared_kv(layer_idx)
        self.attn_layer_name = f"layers.{self.kv_layer_idx}.self_attn"

        # Gemma4 uses scaling=1.0 (no 1/sqrt(head_dim))
        self.scaling = 1.0

        # TP group.
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        # Head sharding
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

        # QKV weight shapes for TP
        q_size = self.num_attention_heads_per_rank * self.head_dim
        kv_size = self.num_key_value_heads_per_rank * self.head_dim
        qkv_size = q_size + 2 * kv_size
        o_proj_in_features = (
            self.num_attention_heads * self.head_dim
        ) // self.world_size

        if self.is_kv_shared:
            # Q only: the checkpoint still ships k/v projections and k_norm for
            # these layers, and HF ignores them (_keys_to_ignore_on_load_unexpected).
            self.q_proj_weight = nn.Parameter(
                torch.empty(self.hidden_size, q_size, dtype=self.dtype)
            )
        else:
            self.qkv_proj_weight = nn.Parameter(
                torch.empty(self.hidden_size, qkv_size, dtype=self.dtype)
            )
        self.o_proj_weight = nn.Parameter(
            torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
        )

        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_split_indices = [q_size, q_size + kv_size]

        # QK norms (with learnable weight)
        self.q_norm = Gemma4RMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)
        if not self.is_kv_shared:
            self.k_norm = Gemma4RMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)

            # V norm (without learnable weight)
            self.v_norm = Gemma4VNorm(self.head_dim, config.rms_norm_eps)

        # Sliding window: only for SWA layers, global layers use full context
        self.sliding_window = config.sliding_window if not self.is_global else None

        # Per-layer RoPE
        rope_theta = config.get_layer_rope_theta(layer_idx)
        partial_rotary_factor = config.get_layer_partial_rotary_factor(layer_idx)
        self.rotary_emb = Gemma4RotaryEmbedding(
            self.head_dim, rope_theta, partial_rotary_factor
        )

        # KV caches bound externally
        self.k_cache = None
        self.v_cache = None

        # FP8 KV cache quantization scales (set during weight loading if enabled)
        self.register_buffer("k_scale", None, persistent=False)
        self.register_buffer("v_scale", None, persistent=False)
        self.k_scale_float = 1.0
        self.v_scale_float = 1.0

        self._setup_weight_loaders()

    def _setup_weight_loaders(self):
        # The checkpoint loader passes the global TP rank to every weight loader.
        # with_rank_override binds the loader to self.rank, as llama3 does.
        if self.is_kv_shared:
            set_weight_loader(
                self.q_proj_weight,
                with_rank_override(
                    sharding_weight_loader(
                        shard_dim=1,
                        shard_size=self.q_size,
                        num_shards=self.world_size,
                        is_storage_transposed=True,
                    ),
                    rank=self.rank,
                ),
            )
        else:
            set_weight_loader(
                self.qkv_proj_weight,
                with_rank_override(
                    fused_qkv_weight_loader(
                        q_size=self.q_size,
                        kv_size=self.kv_size,
                        shard_dim=1,
                        num_shards=self.world_size,
                        is_storage_transposed=True,
                        num_kv_replicas=self.num_kv_replicas,
                    ),
                    rank=self.rank,
                ),
            )
        set_weight_loader(
            self.o_proj_weight,
            with_rank_override(
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=(self.num_attention_heads * self.head_dim)
                    // self.world_size,
                    num_shards=self.world_size,
                    is_storage_transposed=True,
                ),
                rank=self.rank,
            ),
        )

    def _apply_qk_norm(self, q, k):
        """Apply per-head QK normalization.

        q: [Nh, T, Dh], k: [Nkv, T, Dh]
        Norm is applied independently per head on the head_dim axis.
        RMSNorm operates on dim=-1 (Dh), so 3D input works directly.
        """
        q = self.q_norm(q)
        k = self.k_norm(k)
        return q, k

    def _apply_partial_rotary(self, q, k, cos, sin):
        """Apply rotary embedding (proportional RoPE).

        For both SWA and global layers, cos/sin now span the full head_dim.
        For global layers with partial_rotary_factor < 1.0, non-rotary
        positions in cos/sin are 1/0 respectively, so those dimensions
        pass through unchanged when rotate_half is applied to the full vector.
        """
        return apply_rotary_pos_emb(q, k, cos, sin)

    def _segmented_prefill_attention(
        self,
        q,
        k,
        v,
        block_table,
        block_size,
        cached_seq_len,
        kv_segment_size,
        device,
        tokens,
    ):
        """Segmented prefill dispatcher.

        Sliding-window layers take :meth:`_segmented_prefill_attention_swa`,
        which reads only the last ``sliding_window`` prior tokens from the paged
        cache (the rest can never be attended); global layers take
        :meth:`_segmented_prefill_attention_global`, which reads the whole prior.
        """
        if self.sliding_window is not None:
            return self._segmented_prefill_attention_swa(
                q,
                k,
                v,
                block_table,
                block_size,
                cached_seq_len,
                device,
                tokens,
            )
        return self._segmented_prefill_attention_global(
            q,
            k,
            v,
            block_table,
            block_size,
            cached_seq_len,
            device,
            tokens,
        )

    def _gather_prior_window(self, block_table, block_size, cached_seq_len, device):
        """Gather the last ``sliding_window`` prior tokens of the sequence.

        Returns ``(k_prior, v_prior, prior_used_len)`` with a STATIC prior length
        of ``sliding_window`` tokens: ``k_prior``/``v_prior`` are
        ``[nkh, sliding_window, D]`` in compute dtype, ``prior_used_len`` is the
        dynamic count of valid tokens in them (``min(cached_seq_len,
        sliding_window)``). The valid tokens are the last ones before the current
        chunk, so ``prior_used_len - 1`` is adjacent to chunk position 0, which is
        the adjacency the attention kernel and the torch fallback both assume.

        Block-aligned by construction: every prefill bucket is a multiple of
        ``block_size``, so ``cached_seq_len`` is too, and the window is
        ``sliding_window // block_size`` whole blocks. With fewer cached tokens
        than the window the gather starts at block 0 and ``prior_used_len``
        masks the rest; on the first chunk ``prior_used_len`` is 0 and the
        whole prior is masked, so one graph serves every chunk.
        """
        nkh = self.num_key_value_heads_per_rank
        window = self.sliding_window
        n_blocks = -(-window // block_size)
        cached = cached_seq_len.reshape([]).to(torch.int64)
        start_block = torch.clamp(cached - window, min=0) // block_size
        rel = torch.arange(n_blocks, device=device, dtype=torch.int64)
        table_idx = (start_block + rel).clamp(0, block_table.shape[1] - 1)
        prior_block_indices = torch.index_select(block_table[0], 0, table_idx).clamp(
            0, self.k_cache.shape[0] - 1
        )
        k_prior = self._unpack_k(torch.index_select(self.k_cache, 0, prior_block_indices))
        v_prior = torch.index_select(self.v_cache, 0, prior_block_indices)
        prior_tokens = n_blocks * block_size
        k_prior = k_prior.permute(1, 0, 2, 3).reshape(nkh, prior_tokens, self.head_dim)
        v_prior = v_prior.permute(1, 0, 2, 3).reshape(nkh, prior_tokens, self.head_dim)
        if self.k_cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            k_prior = k_prior.to(self.dtype) / self.k_scale_float
            v_prior = v_prior.to(self.dtype) / self.v_scale_float
        prior_used_len = torch.clamp(cached, max=window).reshape(1).to(torch.int32)
        return k_prior, v_prior, prior_used_len

    def _segmented_prefill_attention_swa(
        self,
        q,
        k,
        v,
        block_table,
        block_size,
        cached_seq_len,
        device,
        tokens,
    ):
        """SWA prefill of one chunk: current chunk + the last ``sliding_window``
        prior tokens.

        A query at chunk position ``i`` attends absolute positions
        ``[pos - sliding_window + 1, pos]``. For the first ``sliding_window - 1``
        queries of every chunk after the first, part of that range lives in the
        paged cache, so the chunk alone is NOT enough (a chunk-only attention
        silently dropped those keys on 50/60 layers and shifted the logits of
        every multi-chunk prompt). Only the last ``sliding_window`` prior tokens
        can ever be in range, so that is all this path gathers: a static
        ``[nkh, sliding_window, D]`` prior with a dynamic ``prior_used_len``.

        Default: the NKI CTE kernel with native GQA, sliding window and prefix
        caching (the window's lower bound in the prior is offset by
        ``prior_used_len`` in-kernel). ``VLLM_NEURON_GEMMA4_SWA_PREFILL_KERNEL=0``
        selects the torch SDPA reference below.
        """
        k_prior, v_prior, prior_used_len = self._gather_prior_window(
            block_table, block_size, cached_seq_len, device
        )

        use_nki = envs.VLLM_NEURON_GEMMA4_SWA_PREFILL_KERNEL == "1"
        if use_nki:
            # CTE expects: q=[B_q, S, D] tp_q=True, k=[B_kv, D, S] tp_k=False, v=[B_kv, S, D]
            attn_output = NF.flash_attention(
                q=q,
                k=k.transpose(1, 2),
                v=v,
                scale=self.scaling,
                causal_mask=True,
                sliding_window=self.sliding_window,
                k_prior=k_prior.transpose(1, 2),
                v_prior=v_prior,
                prior_used_len=prior_used_len,
                tp_q=True,
                tp_k=False,
                tp_out=False,
            )
            return attn_output

        # Fallback: torch SDPA over [prior window | chunk] with an explicit mask.
        nkh = self.num_key_value_heads_per_rank
        window = self.sliding_window
        prior_tokens = k_prior.shape[1]
        k_all = torch.cat([k_prior, k], dim=1)
        v_all = torch.cat([v_prior, v], dim=1)
        k_full = (
            k_all.unsqueeze(1)
            .expand(
                nkh, self.num_key_value_groups, prior_tokens + tokens, self.head_dim
            )
            .reshape(
                self.num_attention_heads_per_rank, prior_tokens + tokens, self.head_dim
            )
        )
        v_full = (
            v_all.unsqueeze(1)
            .expand(
                nkh, self.num_key_value_groups, prior_tokens + tokens, self.head_dim
            )
            .reshape(
                self.num_attention_heads_per_rank, prior_tokens + tokens, self.head_dim
            )
        )

        # Key j of the concatenation sits at relative position j - prior_tokens
        # (prior keys negative, chunk keys 0..tokens-1). Valid prior keys are the
        # last prior_used_len of the prior block; a query at chunk position i sees
        # relative positions [i - window + 1, i].
        prior_used = prior_used_len.reshape([]).to(torch.int64)
        q_rel = torch.arange(tokens, device=device)
        k_rel = torch.arange(prior_tokens + tokens, device=device) - prior_tokens
        causal = k_rel.unsqueeze(0) <= q_rel.unsqueeze(1)
        in_window = k_rel.unsqueeze(0) >= (q_rel - window + 1).unsqueeze(1)
        valid_prior = k_rel.unsqueeze(0) >= -prior_used
        combined_mask = causal & in_window & valid_prior

        attn_mask = torch.where(
            combined_mask,
            torch.zeros(1, dtype=self.dtype, device=device),
            torch.full((1,), float("-inf"), dtype=self.dtype, device=device),
        )
        attn_output = F.scaled_dot_product_attention(
            q,
            k_full,
            v_full,
            attn_mask=attn_mask,
            is_causal=False,
            scale=self.scaling,
        )
        return attn_output

    def _segmented_prefill_attention_global(
        self,
        q,
        k,
        v,
        block_table,
        block_size,
        cached_seq_len,
        device,
        tokens,
    ):
        """Global prefill: gather prior KV from cache + current chunk.

        For global (full-attention, head_dim=512) layers that need the entire
        prior context.

        Default path uses the NKI CTE flash-attention kernel with native GQA +
        prefix caching (prior KV fed as k_prior/v_prior, masked dynamically by
        prior_used_len). This avoids the repeat_interleave GQA expansion, the
        torch.cat of prior+current KV into one dense [heads, S_kv, D] buffer,
        and the explicit [S_q, S_kv] mask that the torch SDPA path builds.

        Set VLLM_NEURON_GEMMA4_GLOBAL_PREFILL_KERNEL=0 to fall back to the torch SDPA
        reference implementation (kept for equivalence verification).
        """
        use_nki = envs.VLLM_NEURON_GEMMA4_GLOBAL_PREFILL_KERNEL == "1"
        if not use_nki:
            return self._segmented_prefill_attention_global_torch_ref(
                q,
                k,
                v,
                block_table,
                block_size,
                cached_seq_len,
                device,
                tokens,
            )

        nkh = self.num_key_value_heads_per_rank

        # Gather prior KV from the paged block cache (same as the torch ref).
        # Static shape: [nkh, max_prior_tokens, D]. Positions beyond the valid
        # cached_seq_len are garbage; they are masked by prior_used_len in the
        # kernel (dynamic prefix mask), so we never materialize a dense mask.
        max_prior_blocks = block_table.shape[1]
        prior_block_indices = block_table[0].clamp(0, self.k_cache.shape[0] - 1)
        k_prior = self._unpack_k(torch.index_select(self.k_cache, 0, prior_block_indices))
        v_prior = torch.index_select(self.v_cache, 0, prior_block_indices)

        max_prior_tokens = max_prior_blocks * block_size
        k_prior = k_prior.permute(1, 0, 2, 3).reshape(
            nkh, max_prior_tokens, self.head_dim
        )
        v_prior = v_prior.permute(1, 0, 2, 3).reshape(
            nkh, max_prior_tokens, self.head_dim
        )

        # Dequantize FP8 cache to compute dtype before feeding the kernel
        # (flash_attention has no in-kernel dequant for HBM prior tensors).
        if self.k_cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            k_prior = k_prior.to(self.dtype) / self.k_scale_float
            v_prior = v_prior.to(self.dtype) / self.v_scale_float

        # prior_used_len: dynamic count of valid prior tokens, shape (1,).
        # Equals cached_seq_len; the kernel masks prior positions >= this value,
        # exactly matching the torch ref's `valid_prior = pos < cached_seq_len`.
        prior_used_len = cached_seq_len.reshape(1).to(torch.int32)

        # CTE layout: q=[B_q, S, D] tp_q=True, active/prior k=[B_kv, D, S]
        # tp_k=False, active/prior v=[B_kv, S, D]. Native GQA (B_q % B_kv == 0)
        # is handled by the kernel; no repeat_interleave needed.
        attn_output = NF.flash_attention(
            q=q,
            k=k.transpose(1, 2),
            v=v,
            scale=self.scaling,
            causal_mask=True,
            k_prior=k_prior.transpose(1, 2),
            v_prior=v_prior,
            prior_used_len=prior_used_len,
            tp_q=True,
            tp_k=False,
            tp_out=False,
        )
        return attn_output

    def _segmented_prefill_attention_global_torch_ref(
        self,
        q,
        k,
        v,
        block_table,
        block_size,
        cached_seq_len,
        device,
        tokens,
    ):
        """Torch SDPA reference for global segmented prefill (EQUIV REFERENCE).

        Preserved verbatim from the original implementation so the
        equivalence verifier has a golden reference for the NKI path in
        `_segmented_prefill_attention_global`. Not on the hot path unless
        VLLM_NEURON_GEMMA4_GLOBAL_PREFILL_KERNEL=0.
        """
        nkh = self.num_key_value_heads_per_rank

        cached_seq_len_scalar = cached_seq_len.reshape([]).to(torch.int64)
        max_prior_blocks = block_table.shape[1]
        prior_block_indices = block_table[0].clamp(0, self.k_cache.shape[0] - 1)
        k_prior = self._unpack_k(torch.index_select(self.k_cache, 0, prior_block_indices))
        v_prior = torch.index_select(self.v_cache, 0, prior_block_indices)

        max_prior_tokens = max_prior_blocks * block_size
        k_prior = k_prior.permute(1, 0, 2, 3).reshape(
            nkh, max_prior_tokens, self.head_dim
        )
        v_prior = v_prior.permute(1, 0, 2, 3).reshape(
            nkh, max_prior_tokens, self.head_dim
        )

        if self.k_cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            k_prior = k_prior.to(self.dtype) / self.k_scale_float
            v_prior = v_prior.to(self.dtype) / self.v_scale_float

        k_full = torch.cat([k_prior, k], dim=1)
        v_full = torch.cat([v_prior, v], dim=1)

        S_kv = max_prior_tokens + tokens
        k_full = (
            k_full.unsqueeze(1)
            .expand(nkh, self.num_key_value_groups, S_kv, self.head_dim)
            .reshape(self.num_attention_heads_per_rank, S_kv, self.head_dim)
        )
        v_full = (
            v_full.unsqueeze(1)
            .expand(nkh, self.num_key_value_groups, S_kv, self.head_dim)
            .reshape(self.num_attention_heads_per_rank, S_kv, self.head_dim)
        )

        q_abs_pos = torch.arange(tokens, device=device) + cached_seq_len_scalar
        prior_abs_pos = torch.arange(max_prior_tokens, device=device)
        current_abs_pos = torch.arange(tokens, device=device) + cached_seq_len_scalar
        kv_abs_pos = torch.cat([prior_abs_pos, current_abs_pos])

        causal_mask = kv_abs_pos.unsqueeze(0) <= q_abs_pos.unsqueeze(1)
        valid_prior = prior_abs_pos < cached_seq_len_scalar
        valid_current = torch.ones(tokens, dtype=torch.bool, device=device)
        valid_mask = torch.cat([valid_prior, valid_current]).unsqueeze(0)
        combined_mask = causal_mask & valid_mask

        attn_mask = torch.where(
            combined_mask,
            torch.zeros(1, dtype=self.dtype, device=device),
            torch.full((1,), float("-inf"), dtype=self.dtype, device=device),
        )
        attn_output = F.scaled_dot_product_attention(
            q,
            k_full,
            v_full,
            attn_mask=attn_mask,
            is_causal=False,
            scale=self.scaling,
        )
        return attn_output

    # -- Forward dispatch --

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor | None,
        attn_metadata: object | None = None,
        shared_kv: dict | None = None,
    ):
        layer_name = self.attn_layer_name
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]

        if max_query_len <= decode_token_threshold:
            return self.forward_decode(
                hidden_states,
                positions,
                attn_metadata,
                shared_kv=shared_kv,
            )
        else:
            if self.world_size > 1:
                hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

            return self.forward_prefill(
                hidden_states,
                positions,
                attn_metadata,
                shared_kv=shared_kv,
            )

    def _project_q_only(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> torch.Tensor:
        """Q projection, Q-norm and RoPE of a KV-shared layer: [T, H] -> [Nh, T, Dh]."""
        tokens = hidden_states.shape[0]
        q = torch.matmul(hidden_states, self.q_proj_weight)
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        q = self.q_norm(q)
        cos, sin = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )
        return _apply_rotary_emb(q, cos, sin)

    def _shared_kv_entry(self, shared_kv: dict | None) -> tuple:
        if shared_kv is None or self.layer_type not in shared_kv:
            raise RuntimeError(
                f"KV-shared layer {self.layer_idx} found no K/V from source layer "
                f"{self.kv_layer_idx} ({self.layer_type}) in this forward"
            )
        return shared_kv[self.layer_type]

    # -- Prefill path --

    def forward_prefill(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        attn_metadata: object | None = None,
        shared_kv: dict | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return torch.zeros_like(hidden_states)

        hidden_states = hidden_states.to(self.dtype)
        tokens, hidden = hidden_states.shape

        if self.is_kv_shared:
            # Q only. The current chunk's K/V are the source layer's, already
            # normed and rotated; the source also wrote them to the cache.
            q = self._project_q_only(hidden_states, positions)
            k, v = self._shared_kv_entry(shared_kv)
        else:
            q, k, v = self._prefill_qkv(hidden_states, positions)
            if self.stores_shared_kv and shared_kv is not None:
                shared_kv[self.layer_type] = (k, v)

        return self._prefill_attention(
            q, k, v, hidden_states, positions, attn_metadata, tokens
        )

    def _prefill_qkv(
        self, hidden_states: torch.Tensor, positions: torch.LongTensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prefill QKV projection, QK-norm, V-norm and RoPE -> ([Nh|Nkv], T, Dh) each."""
        tokens = hidden_states.shape[0]
        # Steps 1-4: QKV projection, QK-norm, and RoPE.
        #
        # Two paths, selected by the KV heads this rank holds: the fused kernel
        # when there is exactly ONE KV head per rank, the torch path otherwise.
        #
        # *** THE FUSED PATH CORRUPTS PREFILL WHEN num_key_value_heads_per_rank > 1. ***
        # Gemma4 has 32 attention / 16 KV heads: TP16 gets 1 KV head per rank
        # (kernel healthy), TP8 gets 2 (the kernel silently corrupts K/V; the
        # speculative-decode acceptance collapses to 1.0 while the engine keeps streaming fluent
        # tokens at full rate). Measured at ISL 8192 / OSL 1024, k=3, conc 8, fp8 KV:
        #   TP8  kv/rank=2  kernel=1 : acc_len 1.00  144.7 tok/s
        #   TP8  kv/rank=2  kernel=0 : acc_len 3.49  298.8 tok/s
        #   TP16 kv/rank=1  kernel=1 : acc_len 3.55  441.6 tok/s
        # qkv.py's own KV reshape comment states the layout only holds for
        # num_kv_heads == 1, so the gate is on KV heads per rank. Any TP that
        # yields more than one KV head per rank stays OFF; there is no override,
        # because forcing it on needs an acceptance-length A/B (generated text
        # looks fine either way).
        #
        #  * FUSED (kernel): nkilib's qkv_cte does projection + per-head Q/K
        #    RMSNorm + RoPE in ONE pass, keeping intermediates in SBUF. Both
        #    Gemma4 geometries pass its checks (the BSD layout has no head-dim
        #    cap; sliding d_head=256, global d_head=512, hidden_size 5376 is
        #    128-divisible). Partial rotary needs no special support:
        #    Gemma4RotaryEmbedding returns FULL-width cos/sin with cos=1, sin=0
        #    in the non-rotary positions, so rotating the whole vector is a
        #    no-op on those dims.
        #  * UNFUSED: the original torch ops, kept as a correctness reference
        #    and fallback.
        #
        # *** V-NORM IS NOT FUSED AND MUST STAY ON BOTH PATHS. ***
        # The kernel fuses Q/K norm only (V heads are evict-only in qkv_cte).
        # Dropping self.v_norm(v) is a SILENT accuracy bug -- no error, wrong
        # numbers. It is applied after the split on both paths below.
        # VLLM_NEURON_GEMMA4_FUSED_QKV_KV2=1: also take the fused path at 2 KV heads per
        # rank (sliding layers at TP4). Device-checked exact at T=512 bf16 (q/k cos
        # 0.999995, as at kv=1); needs an e2e acceptance gate (see above).
        if self.num_key_value_heads_per_rank == 1 or (_FUSED_QKV_KV2 and self.num_key_value_heads_per_rank == 2):
            cos, sin = self.rotary_emb(
                positions, device=hidden_states.device, dtype=hidden_states.dtype
            )
            # [T, Dh] -> [1, T, Dh]; kernel wants cos/sin as [B, S, d_head].
            qkv = NF.qkv_proj(
                hidden=hidden_states.unsqueeze(0),
                qkv_weights=self.qkv_proj_weight,
                num_q_heads=self.num_attention_heads_per_rank,
                num_kv_heads=self.num_key_value_heads_per_rank,
                cos_cache=cos,
                sin_cache=sin,
                qk_norm_pre_rope_q_norm=NormType.RMS_NORM,
                qk_norm_pre_rope_k_norm=NormType.RMS_NORM,
                qk_norm_pre_rope_eps=self.q_norm.variance_epsilon,
                qk_norm_pre_rope_q_gamma=self.q_norm.weight.unsqueeze(0),
                qk_norm_pre_rope_k_gamma=self.k_norm.weight.unsqueeze(0),
            ).squeeze(0)

            q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

            q = q.view(
                tokens, self.num_attention_heads_per_rank, self.head_dim
            ).transpose(0, 1)
            k = k.view(
                tokens, self.num_key_value_heads_per_rank, self.head_dim
            ).transpose(0, 1)
            v = v.view(
                tokens, self.num_key_value_heads_per_rank, self.head_dim
            ).transpose(0, 1)

            # V-norm only: Q/K were already normed inside the kernel.
            v = self.v_norm(v)
        else:
            qkv = torch.matmul(hidden_states, self.qkv_proj_weight)

            q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)

            if _PREFILL_NORM_TOKEN_MAJOR and (_PREFILL_NORM_MAX_TOKENS <= 0 or tokens <= _PREFILL_NORM_MAX_TOKENS):
                # Norms on [T, heads, Dh] (tokens on the partition axis), then the
                # head transpose. On [heads, T, Dh] the compiler puts the heads
                # (4 per rank) on partitions and the fp32 norm runs on 4 of 128
                # lanes (~0.24 ms per layer at 512 tokens). Same math per row.
                nq, nkv, dh = self.num_attention_heads_per_rank, self.num_key_value_heads_per_rank, self.head_dim
                if _PREFILL_NORM_KERNEL:
                    # nkilib rmsnorm_residual_prefill on [T*heads, Dh]: fp32 sum of
                    # squares, x * rsqrt * gamma in fp32, one round (same as
                    # Gemma4RMSNorm). V-norm has no weight, so gamma = 1.
                    eps = self.q_norm.variance_epsilon
                    q = NF.rmsnorm_residual_prefill(q.reshape(tokens * nq, dh), self.q_norm.weight, eps=eps)[0]
                    k = NF.rmsnorm_residual_prefill(k.reshape(tokens * nkv, dh), self.k_norm.weight, eps=eps)[0]
                    ones = torch.ones(dh, dtype=v.dtype, device=v.device)
                    v = NF.rmsnorm_residual_prefill(v.reshape(tokens * nkv, dh), ones, eps=self.v_norm.eps)[0]
                    q, k, v = q.view(tokens, nq, dh), k.view(tokens, nkv, dh), v.view(tokens, nkv, dh)
                else:
                    q = self.q_norm(q.reshape(tokens * nq, dh)).view(tokens, nq, dh)
                    k = self.k_norm(k.reshape(tokens * nkv, dh)).view(tokens, nkv, dh)
                    v = self.v_norm(v.reshape(tokens * nkv, dh)).view(tokens, nkv, dh)
                q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
            else:
                q = q.view(
                    tokens, self.num_attention_heads_per_rank, self.head_dim
                ).transpose(0, 1)
                k = k.view(
                    tokens, self.num_key_value_heads_per_rank, self.head_dim
                ).transpose(0, 1)
                v = v.view(
                    tokens, self.num_key_value_heads_per_rank, self.head_dim
                ).transpose(0, 1)

                # Step 2: QK Normalization (before RoPE)
                q, k = self._apply_qk_norm(q, k)

                # Step 3: V Normalization (operates on dim=-1, works directly on 3D)
                v = self.v_norm(v)

            # Step 4: Apply RoPE (per-layer, possibly partial)
            cos, sin = self.rotary_emb(
                positions, device=hidden_states.device, dtype=hidden_states.dtype
            )
            q, k = self._apply_partial_rotary(q, k, cos, sin)

        return q, k, v

    @staticmethod
    def _packed_bounds(meta: dict, num_heads: int, tokens: int) -> dict:
        """Packed prefill segment bounds for ``NF.flash_attention``, or ``{}``.

        A packed step holds several prompts back to back. ``packed_bound_min`` /
        ``packed_bound_max`` (int32 ``[T]``, see vllm_neuron/vllm/core/
        packed_prefill.py) give every token the ``[start, end)`` of its own
        prompt, so the causal (and sliding-window) attention is block-diagonal.
        """
        bmin = meta.get("packed_bound_min")
        if bmin is None:
            return {}
        bmax = meta["packed_bound_max"]
        return dict(
            bound_min=bmin.view(1, tokens, 1).expand(num_heads, tokens, 1).contiguous(),
            bound_max=bmax.view(1, tokens, 1).expand(num_heads, tokens, 1).contiguous(),
        )

    def _prefill_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        attn_metadata: object,
        tokens: int,
    ) -> torch.Tensor:
        """Prefill steps 5-7: cache write (own K/V only), attention, o_proj."""
        # Step 5: Update KV Cache
        layer_name = self.attn_layer_name
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        cached_seq_len = attn_metadata[layer_name].get("cached_seq_len")
        kv_segment_size = attn_metadata[layer_name].get("kv_segment_size")

        # A KV-shared layer reads the source layer's cache, which the source
        # already wrote for this chunk.
        if not self.is_kv_shared:
            # Prefill chunks start at even positions (request start or a
            # block-multiple chunk boundary), so packed K pairs need no read.
            self._write_own_kv(
                k, v, slot_mapping, block_size, hidden_states.device, pair_aligned=True
            )

        # Step 6: Attention
        if kv_segment_size:
            attn_output = self._segmented_prefill_attention(
                q,
                k,
                v,
                block_table,
                block_size,
                cached_seq_len,
                kv_segment_size,
                hidden_states.device,
                tokens,
            )
        elif self.is_global:
            # Global layers (head_dim=512): use NKI CTE kernel with native GQA
            # CTE expects: q=[B_q, S, D] tp_q=True, k=[B_kv, D, S] tp_k=False, v=[B_kv, S, D]
            attn_output = NF.flash_attention(
                q=q,
                k=k.transpose(1, 2),
                v=v,
                scale=self.scaling,
                causal_mask=True,
                tp_q=True,
                tp_k=False,
                tp_out=False,
                **self._packed_bounds(attn_metadata[layer_name], q.shape[0], tokens),
            )
        else:
            # SWA layers (head_dim=256): use NKI CTE kernel with native GQA + sliding window
            # CTE expects: q=[B_q, S, D] tp_q=True, k=[B_kv, D, S] tp_k=False, v=[B_kv, S, D]
            attn_output = NF.flash_attention(
                q=q,
                k=k.transpose(1, 2),
                v=v,
                scale=self.scaling,
                causal_mask=True,
                sliding_window=self.sliding_window
                if self.sliding_window is not None
                else 0,
                tp_q=True,
                tp_k=False,
                tp_out=False,
                **self._packed_bounds(attn_metadata[layer_name], q.shape[0], tokens),
            )
        # attn_output: [Nh, T, Dh]

        # Reshape to [T, H] for output projection
        attn_output = (
            attn_output.transpose(0, 1)
            .contiguous()
            .view(tokens, self.num_attention_heads_per_rank * self.head_dim)
        )

        # Step 7: Output Projection
        attn_output = torch.matmul(attn_output, self.o_proj_weight)

        if self.world_size > 1:
            attn_output = self.tp_group.reduce_scatter(attn_output, dim=0)

        return attn_output

    def _write_own_kv(
        self, k, v, slot_mapping, block_size, device, pair_aligned=False, run_len=0
    ):
        """Write this step's K/V ([Nkv, T, Dh]) into this layer's cache.

        Returns the flat ``[Nkv * T, Dh]`` rows as written (FP8-quantized on an
        FP8 cache), which the decode kernel takes as its active K/V.
        """
        # Redirect PAD_SLOT_ID (-1) to the last block to avoid negative indices
        garbage_slot = (self.k_cache.shape[0] - 1) * block_size
        slot_mapping = torch.where(slot_mapping >= 0, slot_mapping, garbage_slot)

        block_indices = slot_mapping // block_size
        position_indices = slot_mapping % block_size

        # Quantize K/V before writing to FP8 cache: fp8(clamp(tensor * scale))
        if self.k_cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            k_flat = (
                (k.reshape(-1, self.head_dim) * self.k_scale)
                .clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
                .to(self.k_cache.dtype)
            )
            v_flat = (
                (v.reshape(-1, self.head_dim) * self.v_scale)
                .clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX)
                .to(self.k_cache.dtype)
            )
        else:
            k_flat = k.reshape(-1, self.head_dim).to(self.k_cache.dtype)
            v_flat = v.reshape(-1, self.head_dim).to(self.k_cache.dtype)

        head_indices_for_put = torch.arange(
            self.num_key_value_heads_per_rank,
            dtype=torch.long,
            device=device,
        ).repeat_interleave(slot_mapping.shape[0])
        block_indices_for_put = block_indices.repeat(self.num_key_value_heads_per_rank)
        position_indices_for_put = position_indices.repeat(
            self.num_key_value_heads_per_rank
        )

        self._write_kv(
            block_indices_for_put,
            head_indices_for_put,
            position_indices_for_put,
            k_flat,
            v_flat,
            pair_aligned=pair_aligned,
            run_len=run_len,
        )
        return k_flat, v_flat

    def _decode_qkv(
        self, hidden_states: torch.Tensor, positions: torch.LongTensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode QKV projection, QK-norm, V-norm and RoPE -> ([Nh|Nkv], T, Dh) each."""
        tokens = hidden_states.shape[0]
        nkh = self.num_key_value_heads_per_rank
        qkv = torch.matmul(hidden_states, self.qkv_proj_weight)
        q, k, v = torch.tensor_split(qkv, self.qkv_split_indices, dim=-1)
        q = q.view(tokens, self.num_attention_heads_per_rank, self.head_dim).transpose(
            0, 1
        )
        k = k.view(tokens, nkh, self.head_dim).transpose(0, 1)
        v = v.view(tokens, nkh, self.head_dim).transpose(0, 1)
        q, k = self._apply_qk_norm(q, k)
        v = self.v_norm(v)
        cos, sin = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )
        q, k = self._apply_partial_rotary(q, k, cos, sin)
        return q, k, v

    # -- Decode path --

    def forward_decode(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        attn_metadata: object,
        shared_kv: dict | None = None,
    ):
        """Decode attention. See KERNEL MAP in the module docstring.

        ``tkg`` (default, both layer types) -> :meth:`_forward_decode_kernel` ->
        ``attention_tkg_raw`` -> ``nkilib.core.attention.attention_tkg``, with the
        output projection fused through ``attention_tkg_raw_oproj_partitioned`` on
        the sliding-window layers.

        ``sdpa`` selects the torch fallback :meth:`_forward_decode_sdpa` -- a
        debug/equivalence path, NOT for perf runs. Any other value raises.
        """
        backend = envs.VLLM_NEURON_GEMMA4_DECODE_BACKEND
        swa_backend = envs.VLLM_NEURON_GEMMA4_SWA_DECODE_BACKEND
        effective_backend = backend if self.is_global else swa_backend
        if effective_backend == "tkg":
            return self._forward_decode_kernel(
                hidden_states, positions, attn_metadata, shared_kv=shared_kv
            )
        # An UNRECOGNIZED backend must raise, not fall through to SDPA. The old code
        # returned _forward_decode_sdpa for any unknown string, so a stale
        # VLLM_NEURON_GEMMA4_SWA_DECODE_BACKEND=nki_decode in an operator's environment would now
        # silently select the decomposed-SDPA debug path -- correct output at a small
        # fraction of the throughput, with nothing in the log to say so. That is exactly
        # how 50/60 layers once ended up running with no kernel at all.
        if effective_backend != "sdpa":
            raise ValueError(
                f"Unknown decode backend {effective_backend!r} (from "
                "VLLM_NEURON_GEMMA4_DECODE_BACKEND / VLLM_NEURON_GEMMA4_SWA_DECODE_BACKEND). Valid: "
                "'tkg' (default, NKI) or 'sdpa' (torch fallback). The former "
                "'nki_decode' backend was removed -- see the module KERNEL MAP."
            )
        return self._forward_decode_sdpa(
            hidden_states, positions, attn_metadata, shared_kv=shared_kv
        )

    def _forward_decode_sdpa(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        attn_metadata: object,
        shared_kv: dict | None = None,
    ):
        """Decode fallback: decomposed attention with PyTorch SDPA for SWA layers."""
        layer_name = self.attn_layer_name
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        swa_kv_pos_offset = attn_metadata[layer_name].get("swa_kv_pos_offset")

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        nkh = self.num_key_value_heads_per_rank

        # Steps 1-5: Q(KV) projection, norms, RoPE, and the cache write. A
        # KV-shared layer projects Q only; the source layer already wrote this
        # step's K/V into the cache gathered below.
        if self.is_kv_shared:
            q = self._project_q_only(hidden_states, positions)
        else:
            q, k, v = self._decode_qkv(hidden_states, positions)
            self._write_own_kv(k, v, slot_mapping, block_size, hidden_states.device)

        # Step 6: Gather KV from block cache for attention
        S_ctx = max_blocks_per_seq * block_size
        flat_indices = block_table.reshape(-1)
        flat_indices = torch.clamp(flat_indices, min=0)
        k_blocks = self._unpack_k(torch.index_select(self.k_cache, 0, flat_indices))
        v_blocks = torch.index_select(self.v_cache, 0, flat_indices)
        k_gathered = (
            k_blocks.view(B, max_blocks_per_seq, nkh, block_size, self.head_dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(B, nkh, S_ctx, self.head_dim)
        )
        v_gathered = (
            v_blocks.view(B, max_blocks_per_seq, nkh, block_size, self.head_dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(B, nkh, S_ctx, self.head_dim)
        )

        if self.k_cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            k_gathered = k_gathered.to(self.dtype) / self.k_scale_float
            v_gathered = v_gathered.to(self.dtype) / self.v_scale_float

        # Step 7: Manual attention (Q @ K^T * scale + mask -> softmax -> @ V)
        q = q.view(self.num_attention_heads_per_rank, B, S_decode, self.head_dim)
        q = q.permute(1, 0, 2, 3)  # [B, Nh, S_decode, Dh]

        num_groups = self.num_key_value_groups
        k_expanded = (
            k_gathered.unsqueeze(2)
            .expand(B, nkh, num_groups, S_ctx, self.head_dim)
            .reshape(B, self.num_attention_heads_per_rank, S_ctx, self.head_dim)
        )
        v_expanded = (
            v_gathered.unsqueeze(2)
            .expand(B, nkh, num_groups, S_ctx, self.head_dim)
            .reshape(B, self.num_attention_heads_per_rank, S_ctx, self.head_dim)
        )

        # Compute attention scores: [B, Nh, S_decode, S_ctx]
        attn_weights = torch.matmul(q, k_expanded.transpose(-2, -1)) * self.scaling

        # Apply PER-QUERY causal mask. positions is [tokens] = [B*S_decode], the
        # absolute KV-context position of each active token. Each of the S_decode
        # active queries attends only KV slots <= its OWN position — a causal
        # staircase, not a single shared window. This is correct for any S_decode
        # (S_decode=1 normal decode; S_decode=K+1 spec-decode verify, where active
        # query j must NOT see later active tokens j+1..K). Mirrors upstream vLLM's
        # per-query causal verify semantics.
        # ``kv_pos`` indexes the GATHERED block layout. For SWA layers the runner
        # trims the block table to the window-relevant blocks and passes
        # ``swa_kv_pos_offset = start_block * block_size`` — so gathered slot i
        # holds the ABSOLUTE position (offset + i), not i. The mask compares
        # absolute KV position against the absolute ``query_pos``; without adding
        # the offset, a slid window (context > sliding_window) masks out every
        # valid key and softmax returns NaN. Global layers (no trim) have
        # offset == 0, so this is a no-op there.
        kv_pos = torch.arange(S_ctx, device=q.device).view(1, 1, 1, S_ctx)
        if swa_kv_pos_offset is not None:
            kv_pos = kv_pos + swa_kv_pos_offset.view(B, 1, 1, 1)
        query_pos = positions.view(B, 1, S_decode, 1)  # [B, 1, S_decode, 1]
        causal_mask = kv_pos <= query_pos
        if self.sliding_window is not None:
            window_start = torch.clamp(query_pos - self.sliding_window + 1, min=0)
            causal_mask = causal_mask & (kv_pos >= window_start)
        attn_weights = attn_weights.masked_fill(~causal_mask, float("-inf"))

        # Softmax
        attn_weights = torch.nn.functional.softmax(attn_weights.float(), dim=-1).to(
            q.dtype
        )

        # Weighted sum: [B, Nh, S_decode, Dh]
        attn_output = torch.matmul(attn_weights, v_expanded)

        attn_output = attn_output.permute(0, 2, 1, 3).reshape(
            tokens, self.num_attention_heads_per_rank * self.head_dim
        )

        # Step 8: Output projection
        output = torch.matmul(attn_output, self.o_proj_weight)

        # TP all-reduce
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output

    # -- Decode path: TKG kernel (both layer types) --

    def _forward_decode_kernel(
        self,
        hidden_states: torch.Tensor,
        positions: torch.LongTensor,
        attn_metadata: object,
        shared_kv: dict | None = None,
    ) -> torch.Tensor:
        """THE live decode path for BOTH layer types (SWA d_head=256, GLOBAL d_head=512).

        Kernel: ``attention_tkg_raw`` -> ``nkilib.core.attention.attention_tkg``.
        NOT ``NF.attention_decode`` and NOT ``nkilib.experimental...attention_block_tkg``
        -- neither is called anywhere in this model. (An earlier version of this
        docstring said "NF.attention_decode TKG kernel", which is wrong and has
        misled readers; the call site is ``attention_tkg_raw(...)`` below.)

        Pre-computes QKV projection + QK norm + V norm + RoPE manually, then passes
        the processed tensors to the kernel as pre-formed QKV (identity W_qkv trick).
        This ensures V-norm is applied before attention, matching the SDPA path exactly.
        """
        layer_name = self.attn_layer_name
        slot_mapping = attn_metadata[layer_name]["slot_mapping"]
        block_size = attn_metadata[layer_name]["block_size"]
        max_blocks_per_seq = attn_metadata[layer_name]["max_blocks_per_seq"]
        block_table = attn_metadata[layer_name]["block_table_tensor"]
        swa_kv_pos_offset = attn_metadata[layer_name].get("swa_kv_pos_offset")

        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S_decode = tokens // B
        assert tokens == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        nkh = self.num_key_value_heads_per_rank  # 1 for global layers
        S_ctx = max_blocks_per_seq * block_size

        # Steps 1-5: QKV projection, QK norm, V norm, RoPE and the cache write
        # (see _decode_qkv / _write_own_kv). The kernel takes this step's K/V
        # as its active tokens: the rows as written to the cache (FP8 on an FP8
        # cache) or the compute-dtype K/V. A KV-shared layer projects Q only and
        # takes the active K/V its source layer produced in this forward.
        if self.is_kv_shared:
            q = self._project_q_only(hidden_states, positions)
            k_active_all, v_active_all = self._shared_kv_entry(shared_kv)
        else:
            q, k, v = self._decode_qkv(hidden_states, positions)
            k_flat, v_flat = self._write_own_kv(
                k, v, slot_mapping, block_size, hidden_states.device, run_len=S_decode
            )
            if self.k_cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                k_active_all = k_flat.reshape(nkh, -1, self.head_dim)
                v_active_all = v_flat.reshape(nkh, -1, self.head_dim)
            else:
                k_active_all = k
                v_active_all = v
            if self.stores_shared_kv and shared_kv is not None:
                shared_kv[self.layer_type] = (k_active_all, v_active_all)

        # Step 6: Generate attention mask
        q_heads_per_kv = self.num_key_value_groups
        pos_ids = positions.view(1, B * S_decode)
        # SWA mask-offset fix. The runner trims the SWA decode block table to
        # the last `num_swa_blocks` blocks, so prior slot `i` in the kernel's frame is
        # ABSOLUTE position `i + swa_kv_pos_offset`. The kernel builds its prior mask as
        # `iota < rope_pos_ids` with `iota` frame-local and `pos_ids` absolute, so
        # `block_size - (ctx mod block_size)` trailing slots of the current block stay
        # wrongly unmasked once the offset goes nonzero (threshold ctx >= 1280 at
        # block_size=64). Subtracting the offset puts both sides in the frame-local
        # basis. Safe because `attention_tkg_raw` runs with fuse_rope=False and RoPE was
        # already applied at Step 4 on the ABSOLUTE positions, so `rope_pos_ids` feeds
        # masking only. Same fix as model/gpt_oss/model_bf16.py.
        swa_kv_pos_offset = attn_metadata[layer_name].get("swa_kv_pos_offset")
        mask_pos_ids = pos_ids
        if swa_kv_pos_offset is not None:
            mask_pos_ids = torch.clamp(
                pos_ids
                - swa_kv_pos_offset.view(B, 1)
                .expand(B, S_decode)
                .reshape(1, B * S_decode),
                min=0,
            )
        if self.sliding_window is not None:
            start_pos = torch.clamp(
                mask_pos_ids.to(torch.float32) - self.sliding_window + 1, min=0.0
            )
        else:
            start_pos = None
        # attention_tkg synthesizes the prior mask in-SBUF from rope_pos_ids +
        # start_pos_ids and only touches a trivial [s_active,B,H,s_active] active
        # mask, which the wrapper builds internally. No gen_mask_tkg_hbm launch
        # and no [s_prior,B,H,s_active] mask tensor in HBM.
        attention_mask = None
        pregen = os.environ.get("VLLM_NEURON_GEMMA4_PREGEN_MASK", "0") == "1"
        # The dynamic-FA early exit (max_context_len) needs the in-kernel
        # (append) mask, so it cannot share the pre-generated mask. FA_DYNAMIC=global
        # keeps pregen on the SWA layers and puts the full-attention layers on the
        # append path so they can take FA tiling + the early exit, which measured
        # -32..-58% on those calls standalone (NKILIB_ATTN_TKG_FA_TILE must also be set).
        _fa_dyn = os.environ.get("VLLM_NEURON_GEMMA4_FA_DYNAMIC", "0")
        _fa_dyn_here = _fa_dyn == "1" or (_fa_dyn == "global" and self.is_global)
        if _fa_dyn_here:
            pregen = False
        if pregen:
            # One pre-generated mask per (layer type, context, offset tensor) per
            # step, shared by every layer and KV head that uses it, instead of the
            # in-kernel gen_mask_tkg of each attention call (55 per step). Built for
            # the call's own geometry (per-KV-head call: kv_heads=1), with the
            # block_len resize and QK-swap layout the kernel will use.
            key = (
                "_g4_pregen_mask",
                self.sliding_window is not None,
                int(S_ctx),
                int(block_size),
                swa_kv_pos_offset is not None,
            )
            # Cache in the per-forward ``shared_kv`` dict, not in attn_metadata
            # (a graph input: writing it changes the kwargs and recompiles).
            mcache = shared_kv if shared_kv is not None else {}
            attention_mask = mcache.get(key)
            if attention_mask is None:
                attention_mask = NF.gen_attention_decode_mask(
                    pos_ids=mask_pos_ids.to(torch.float32),
                    bs=B,
                    q_head=q_heads_per_kv,
                    s_active=S_decode,
                    s_prior=S_ctx,
                    start_pos=start_pos,
                    block_len=block_size,
                    kv_heads=1,
                    is_causal=True,
                    out_dtype=torch.uint8,
                )
                attention_mask = maybe_transpose_mask_for_qk_swap(
                    attention_mask,
                    d_head=self.head_dim,
                    is_fp8_kv=self.k_cache.dtype
                    in (torch.float8_e4m3fn, torch.float8_e5m2),
                    kv_heads=1,
                )
                mcache[key] = attention_mask

        # Step 7: Call raw attention_tkg kernel per KV head group.
        # The kernel expects kv_heads=1 (3D cache). For multi-KV-head layers (SWA at TP=8),
        # we iterate over KV heads, each time passing the corresponding Q head slice.
        softmax_scale = self.scaling / self.k_scale_float
        # Frame-local positions for the fused-oproj path. This branch's default
        # (non-fused) call site above passes ``mask_pos_ids.view(-1)``; the
        # fused wrapper expects the same frame-local flat tensor.
        #
        # THIS IS THE ONLY ASSIGNMENT OF positions_local / start_pos_flat IN THIS
        # METHOD. A stale duplicate that read a nonexistent local once raised
        # NameError on the first call (Dynamo reports it as "failed to find name
        # ... in frame's builtins" inside a "Parallel trace fork failed"). Do not
        # reintroduce it on a rebase.
        positions_local = mask_pos_ids.view(-1).to(positions.dtype)
        # SWA start_pos flat: shape [B*s_active] float, or None on global.
        start_pos_flat = start_pos.view(-1) if start_pos is not None else None

        # Fused O-projection path — ON BY DEFAULT (opt-out via VLLM_NEURON_GEMMA4_TKG_FUSE_OPROJ=0).
        # Requires nkh_per_rank == 1. When on, the kernel folds W_out inside attention
        # and returns the projected hidden state directly, so the external
        # torch.matmul(o_proj_weight) below is skipped.
        #
        # The fused kernel is the SWA-partitioned K DMA variant that skips the
        # resize_cache_block_len GCD shatter at bucket_len=1280. SWA layers get
        # partitioned_kv_load=True with batch_shard_sprior_max; global layers get
        # partitioned_kv_load=False. Compile-time guards forbid partitioned_kv_load
        # with fp8_packed and require batch-sharding (sprior_n_prgs=1), so
        # partitioned_kv_load only applies to the SWA layer.
        # VLLM_NEURON_GEMMA4_TKG_FUSE_OPROJ is read by BOTH layer flavours, because this method serves
        # both. The fused output projection is applied to the SLIDING layers only:
        # the validated routing is 10 attention_tkg_raw calls (global layers) + 50
        # fused oproj calls (sliding layers). Fusing on the global layers too is a
        # routing no equivalence configuration covers.
        # The fused wrapper accumulates the projected output on the partition
        # axis, so it supports at most FUSED_OPROJ_MAX_ROWS = 128 decode rows
        # (bs * s_active) per launch and asserts at compile time above that.
        # The shipped recipe sits exactly at the limit (32 seqs * 4 tokens with
        # MTP K=3). Larger buckets fall back to the unfused kernel + matmul
        # below instead of failing the compile. bs and s_active are static per
        # bucket, so this is a Python condition, not a graph branch.
        _is_swa_layer = self.sliding_window is not None
        _fuse_oproj = (
            envs.VLLM_NEURON_GEMMA4_TKG_FUSE_OPROJ == "1"
            and nkh == 1
            and _is_swa_layer
            and tokens <= FUSED_OPROJ_MAX_ROWS
        )
        _fuse_oproj_fn = attention_tkg_raw_oproj_partitioned

        if _fuse_oproj and self._packed_k:
            raise ValueError(
                "VLLM_NEURON_GEMMA4_FP8_PACKED_K=1 needs the unfused decode attention "
                "(the partitioned fused-oproj kernel has no fp8_packed path); set "
                "VLLM_NEURON_GEMMA4_TKG_FUSE_OPROJ=0 or run with > 1 KV head per rank."
            )
        if _fuse_oproj:
            kv_idx = 0
            q_slice = q  # nkh == 1 → all q heads
            k_active = k_active_all[kv_idx : kv_idx + 1]
            v_active = v_active_all[kv_idx : kv_idx + 1]

            if self.k_cache.dim() == 4:
                k_cache = self.k_cache[:, kv_idx, :, :]
                v_cache = self.v_cache[:, kv_idx, :, :]
            else:
                k_cache = self.k_cache
                v_cache = self.v_cache

            # The partitioned wrapper takes two extra kwargs. SWA layers
            # (sliding_window set) get partitioned_kv_load=True; global layers get
            # partitioned_kv_load=False, with the raised batch-shard threshold
            # applied uniformly.
            _extra_kwargs = {
                # SWA_BATCH_SHARD_SPRIOR_MAX = the shipped SWA frame (block_len 8,
                # window 1024). Must be >= the actual s_prior: otherwise
                # is_batch_sharded() is False for every shipped bucket at TP16 (its
                # other disjunct, bs*q_head*s_active >= 128, needs bs >= 64) and the
                # wrapper silently runs the NON-partitioned DMA path while the
                # provenance still reports the partitioned kernel. Bucket 1 (odd
                # batch) can never be LNC2 batch-sharded, so s_prior sharding is
                # forced there.
                "batch_shard_sprior_max": SWA_BATCH_SHARD_SPRIOR_MAX,
                "partitioned_kv_load": self.sliding_window is not None,
            }
            output = _fuse_oproj_fn(
                q=q,
                k_active=k_active,
                v_active=v_active,
                k_cache=k_cache,
                v_cache=v_cache,
                attention_mask=attention_mask,
                active_blocks_table=block_table,
                o_proj_weight=self.o_proj_weight,
                bs=B,
                q_head=q_heads_per_kv,
                s_active=S_decode,
                s_prior=S_ctx,
                d_head=self.head_dim,
                block_len=block_size,
                softmax_scale=softmax_scale,
                positions=None if pregen else positions_local,
                start_pos=None if pregen else start_pos_flat,
                **_extra_kwargs,
            )
            output = output.reshape(tokens, -1)
            # V dequantization. The kernel reads the raw fp8 V cache, so its
            # output carries the V scale; attention is linear in V, so dividing
            # the projected output is exact. The prefill and SDPA paths
            # dequantize V explicitly before use, which is why the scale is not
            # folded into o_proj_weight at load time. Python constant: with the
            # bf16 checkpoint (scale 1.0) nothing is traced.
            if self.v_scale_float != 1.0:
                output = output / self.v_scale_float
        else:
            attn_outs = []
            for kv_idx in range(nkh):
                q_start = kv_idx * q_heads_per_kv
                q_end = q_start + q_heads_per_kv
                q_slice = q[q_start:q_end]  # [q_heads_per_kv, B*s_active, d_head]
                k_active = k_active_all[kv_idx : kv_idx + 1]  # [1, B*s_active, d_head]
                v_active = v_active_all[kv_idx : kv_idx + 1]  # [1, B*s_active, d_head]

                # KV cache: [num_blocks, nkh, block_len, d_head] → select this KV head
                kv_block_table = block_table
                # Pooled canonical cache: every layer on the buffer hands the
                # kernel the SAME operand shape, [rows, canon_block, canon_dim],
                # and the kernel reinterprets it as its own [blocks, block, dim]
                # (same bytes per row). Differently shaped views of one buffer as
                # NKI operands make neuronx-cc copy the whole buffer per call.
                same_shape = (
                    self.k_cache.dim() == 4
                    and not self._own_kv_layout(self._k_cache_buf)
                    and os.environ.get("VLLM_NEURON_GEMMA4_KV_SAME_SHAPE", "0") == "1"
                )
                if same_shape:
                    nb_, nkh_, _, _ = self.k_cache.shape
                    cb_, cd_ = self._k_cache_buf.shape[-2:]
                    k_cache = self._k_cache_buf.reshape(-1, cb_, cd_)
                    v_cache = self._v_cache_buf.reshape(-1, cb_, cd_)
                    if nkh_ > 1:
                        kv_block_table = torch.where(
                            block_table >= 0,
                            block_table * nkh_ + kv_idx,
                            torch.full_like(block_table, -1),
                        )
                elif (
                    self.k_cache.dim() == 4
                    and nkh > 1
                    and envs.VLLM_NEURON_GEMMA4_TKG_KV_HEADFOLD == "1"
                ):
                    # ``self.k_cache[:, kv_idx]`` is a strided slice that XLA
                    # materializes as a copy of the whole layer cache every step.
                    # Fold the heads into the block axis instead (a free view):
                    # block b of head h is row b * nkh + h. Inactive (-1) ids stay -1.
                    nb_, nkh_, bl_, d_ = self.k_cache.shape
                    k_cache = self.k_cache.reshape(nb_ * nkh_, bl_, d_)
                    v_cache = self.v_cache.reshape(nb_ * nkh_, bl_, d_)
                    kv_block_table = torch.where(
                        block_table >= 0,
                        block_table * nkh_ + kv_idx,
                        torch.full_like(block_table, -1),
                    )
                elif self.k_cache.dim() == 4:
                    k_cache = self.k_cache[:, kv_idx, :, :]
                    v_cache = self.v_cache[:, kv_idx, :, :]
                else:
                    k_cache = self.k_cache
                    v_cache = self.v_cache

                # max_context_len = max frame-local position + s_active across
                # the batch, as an int32 [1, 1] device tensor. The FA tile loop then runs
                # ceil(mcl / tile) tiles instead of every tile of the bucket.
                _mcl = None
                if _fa_dyn_here and positions_local is not None:
                    _mcl = (
                        positions_local.max().reshape(1, 1).to(torch.int32) + int(S_decode)
                    )
                out = attention_tkg_raw(
                    q=q_slice,
                    k_active=k_active,
                    v_active=v_active,
                    k_cache=k_cache,
                    v_cache=v_cache,
                    attention_mask=attention_mask,
                    active_blocks_table=kv_block_table,
                    bs=B,
                    q_head=q_heads_per_kv,
                    s_active=S_decode,
                    s_prior=S_ctx,
                    d_head=self.head_dim,
                    block_len=block_size,
                    softmax_scale=softmax_scale,
                    # SWA mask-offset fix: the kernel's internal prior mask is `iota < rope_pos_ids` with
                    # iota in the TRIMMED frame, so it must receive the frame-local
                    # positions. RoPE was already applied at Step 4 on the ABSOLUTE
                    # positions and the kernel runs with fuse_rope=False, so despite the
                    # `rope_pos_ids` name this value feeds masking only.
                    positions=None if pregen else positions_local,
                    # SWA lower bound: kernel synthesizes prior mask as
                    # ``iota < rope_pos_ids AND iota >= start_pos_ids`` on the
                    # use_pos_id path. Without threading start_pos, SWA layers
                    # silently attend the full causal prefix. On global
                    # layers start_pos_flat is None (self.sliding_window is None).
                    start_pos=None if pregen else start_pos_flat,
                    fp8_packed=self._packed_k,
                    max_context_len=_mcl,
                )
                attn_outs.append(out)  # each: [B, q_heads_per_kv, d_head, s_active]

            # Concatenate across KV head groups → [B, total_q_heads, d_head, s_active]
            attn_out = torch.cat(attn_outs, dim=1)

            # Step 8: Output projection
            # attn_out: [B, q_heads, d_head, s_active] -> [B*s_active, q_heads*d_head]
            attn_out = attn_out.permute(0, 3, 1, 2).reshape(tokens, -1)
            # V dequantization, see the fused branch above.
            if self.v_scale_float != 1.0:
                attn_out = attn_out / self.v_scale_float
            output = torch.matmul(attn_out, self.o_proj_weight)

        # TP all-reduce
        if self.world_size > 1:
            self.tp_group.all_reduce(output)

        return output


class Gemma4MLP(nn.Module):
    """Dense MLP with TP intermediate sharding.

    GeGLU: down_proj(gelu_tanh(gate_proj(x)) * up_proj(x)).
    No bias on any projection.
    """

    def __init__(self, config: Gemma4Config):
        super().__init__()

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.hidden_size = config.hidden_size
        self.intermediate_size_per_rank = config.intermediate_size // self.world_size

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

    def _setup_weight_loaders(self, config):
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
        norm_weight: torch.Tensor | None = None,
        norm_eps: float = 1e-6,
        collectives: bool = True,
    ) -> torch.Tensor:
        """With ``collectives=False`` the input is already token-gathered and the
        caller reduces the partial output across TP ranks."""
        if collectives and is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)

        # The pre-feedforward RMSNorm is fused into the nkilib MLP kernel on device.
        # The shared torch fallback of ``NF.mlp`` (CPU mode, or a hidden tensor on
        # the CPU) accumulates that norm in the input dtype, which at bf16 over
        # H=5376 does not match the fp32 semantics of HF and of ``Gemma4RMSNorm``.
        # So off the kernel path Gemma4 applies its own fp32 norm and calls the MLP
        # without the fused norm. The device path is unchanged.
        fuse_norm_in_kernel = (
            not envs.VLLM_NEURON_CPU_MODE and hidden_states.device.type != "cpu"
        )
        if norm_weight is not None and not fuse_norm_in_kernel:
            input_dtype = hidden_states.dtype
            x = hidden_states.float()
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm_eps)
            # Multiply by gamma in fp32 and round once, as HF does.
            hidden_states = (x * norm_weight.float()).to(input_dtype)
            norm_weight = None

        if norm_weight is not None:
            ln_w = norm_weight.unsqueeze(0)
            output = NF.mlp(
                hidden_states,
                self.gate_proj_weight,
                self.up_proj_weight,
                self.down_proj_weight,
                eps=norm_eps,
                ln_w=ln_w,
                act_fn=ActFnType.GELU_Tanh_Approx,
                norm_type=NormType.RMS_NORM,
            )
        else:
            output = NF.mlp(
                hidden_states,
                self.gate_proj_weight,
                self.up_proj_weight,
                self.down_proj_weight,
                act_fn=ActFnType.GELU_Tanh_Approx,
            )

        if collectives and self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                self.tp_group.all_reduce(output)

        return output


# =============================================================================
# Section 4b: MoE block (Gemma4-26B-A4B)
# 128 experts, top-8, GeGLU (gelu_tanh). Experts sit on every TP rank with the
# intermediate dimension sharded, as in the gpt-oss bf16 model.
# =============================================================================

# Decode loads only the selected experts while T * top_k < num_experts, which
# is the gpt-oss threshold. Above it every local expert runs on every token.
_FP32_ROUTER_PARAMS = (
    ".moe.router_proj_weight",
    ".moe.router_scale",
    ".moe.per_expert_scale",
    ".moe.gate_up_scale",
    ".moe.down_scale",
)
MOE_SELECTIVE_LOADING_THRESHOLD = 1.0
# Prefill experts: "cte" (default) runs the blockwise NF.moe_cte over the
# selected experts only, with nkilib_gelu_patch supplying the GELU path the
# public nkilib lacks; "tkg" runs every expert on every token with NF.moe_tkg.
# "once" runs the expert-once kernel (moe_expert_once_prefill: each expert's
# weights read once, dense over 128-token tiles) for a prefill of at most
# MOE_ONCE_MAX_TOKENS tokens, and "cte" above that. "gather" runs the gathered
# expert-once kernel (moe_gather_prefill: each expert's weights read once, its
# routed tokens gathered in 128-row tiles) for a prefill of at most
# MOE_GATHER_MAX_TOKENS tokens, and "cte" above that. "itemloop" runs the
# item-loop kernel (moe_itemloop_prefill: 128-slot items of one expert in one
# dynamic loop, weights loaded once per expert and role, scatter-add into the
# output) for a prefill of at most MOE_ITEMLOOP_MAX_TOKENS tokens, and "cte"
# above that.
MOE_PREFILL_IMPL = os.environ.get("VLLM_NEURON_GEMMA4_MOE_PREFILL", "cte")
_MOE_PREFILL_IMPLS = ("cte", "tkg", "once", "gather", "tkgdyn", "itemloop")
if MOE_PREFILL_IMPL not in _MOE_PREFILL_IMPLS:
    raise ValueError(
        f"VLLM_NEURON_GEMMA4_MOE_PREFILL must be one of {_MOE_PREFILL_IMPLS}, "
        f"got {MOE_PREFILL_IMPL!r}"
    )
# The largest prefill (tokens seen by the MoE of one rank) on the expert-once
# kernel. Its dense compute grows with T * E (16x the routed FLOPs at top-8
# of 128 experts), so it is expected to beat the blockwise kernel only for
# short prefills: up to 256 tokens by the estimate, about even at 512.
MOE_ONCE_MAX_TOKENS = int(
    os.environ.get("VLLM_NEURON_GEMMA4_MOE_ONCE_MAX_TOKENS", "256")
)
# The largest prefill (tokens seen by the MoE of one rank) on the gathered
# kernel. The kernel runs only the routed rows, padded to 128-row tiles per
# expert, so it is expected to beat the blockwise kernel at all prefill sizes
# up to 4096 by the estimate.
MOE_GATHER_MAX_TOKENS = int(
    os.environ.get("VLLM_NEURON_GEMMA4_MOE_GATHER_MAX_TOKENS", "4096")
)
# Prefills longer than MOE_GATHER_MAX_TOKENS run the gathered kernel on row
# chunks of that size (MoE is per token, so the result is unchanged; each chunk
# reads the expert weights again). Lets FP8 experts, whose only prefill path is
# the gathered kernel, run with max_num_batched_tokens = max_model_len.
MOE_GATHER_CHUNK = os.environ.get("VLLM_NEURON_GEMMA4_MOE_GATHER_CHUNK", "0") == "1"
# Unrolled 128-row tiles per expert of the gathered kernel (unset: the mean
# load plus 4 standard deviations). Tiles past it run in a loop bounded by
# the real count, so the result does not depend on it.
_GATHER_TILES_ENV = os.environ.get("VLLM_NEURON_GEMMA4_MOE_GATHER_TILES", "")
MOE_GATHER_STATIC_TILES = int(_GATHER_TILES_ENV) if _GATHER_TILES_ENV else None
# "1": the gathered kernel writes its [T * top_k, H] expanded output in bf16
# (half the bytes; each expert output is rounded before the sum over top_k).
MOE_GATHER_OUT_BF16 = os.environ.get("VLLM_NEURON_GEMMA4_MOE_GATHER_OUT_BF16", "0") == "1"
# Rotating expert-weight buffers of the gathered kernel (0: the kernel's SBUF
# plan, 2 at the Gemma4 rank shape). Each buffer is about 29 KB per partition.
MOE_GATHER_WEIGHT_BUFS = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_GATHER_WEIGHT_BUFS", "0"))
# "1": the gathered kernel loads the token lists of all unrolled tiles before
# its expert loop (two DMAs), not two DMAs per tile. The result is the same.
MOE_GATHER_PREFETCH = os.environ.get("VLLM_NEURON_GEMMA4_MOE_GATHER_PREFETCH", "0") == "1"
# The largest prefill (tokens seen by the MoE of one rank) on the item-loop
# kernel.
MOE_ITEMLOOP_MAX_TOKENS = int(
    os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_MAX_TOKENS", "4096")
)
# "1": the item-loop kernel keeps its partials and output in bf16 (half the
# read-modify-write bytes; the sum is rounded after each expert add).
MOE_ITEMLOOP_OUT_BF16 = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_OUT_BF16", "0") == "1"
# Token block of the blockwise prefill kernel.
# Tokens per block of the blockwise prefill MoE (moe_cte). Every routed expert
# pads its tokens to whole blocks, so a short prompt computes mostly padding
# rows. The kernel accepts any multiple of 128.
_MOE_CTE_BLOCK_ENV = os.environ.get("VLLM_NEURON_GEMMA4_MOE_CTE_BLOCK", "256")
# "auto" uses 128-token blocks for prefill steps of up to
# _MOE_CTE_SMALL_BLOCK_MAX_TOKENS tokens and 256 above. With 128 experts the
# E - 1 mostly empty blocks are most of the work of a short step.
_MOE_CTE_SMALL_BLOCK_MAX_TOKENS = 1024
_MOE_CTE_LARGE_BLOCK = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_CTE_LARGE_BLOCK", "0"))
_MOE_CTE_LARGE_BLOCK_MIN_TOKENS = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_CTE_LARGE_BLOCK_MIN_TOKENS", "4096"))
# moe_cte skip_weight: skip the weight DMA of a block whose expert equals the
# previous block's expert on the same core (the padding tail).
MOE_CTE_SKIP_WEIGHT = os.environ.get("VLLM_NEURON_GEMMA4_MOE_CTE_SKIP_WEIGHT", "0") == "1"
# "tkgdyn" prefill: moe_tkg all-expert mode with dynamic control flow. Each
# expert runs only the token blocks that route to it. Used up to this many
# tokens; larger prefills use moe_cte.
MOE_TKGDYN_MAX_TOKENS = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_TKGDYN_MAX_TOKENS", "1024"))
MOE_TKGDYN_BLOCK = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_TKGDYN_BLOCK", "128"))
MOE_CTE_BLOCK_SIZE = 0 if _MOE_CTE_BLOCK_ENV == "auto" else int(_MOE_CTE_BLOCK_ENV)


def _moe_cte_block_size(num_tokens: int) -> int:
    """Return the moe_cte block size for a prefill step of ``num_tokens`` tokens."""
    if MOE_CTE_BLOCK_SIZE:
        return MOE_CTE_BLOCK_SIZE
    if num_tokens <= _MOE_CTE_SMALL_BLOCK_MAX_TOKENS:
        return 128
    # Large prefills (mean routed tokens per expert = T * top_k / E,
    # 512 at T 8192) can use bigger blocks (fewer block iterations).
    if _MOE_CTE_LARGE_BLOCK and num_tokens >= _MOE_CTE_LARGE_BLOCK_MIN_TOKENS:
        return _MOE_CTE_LARGE_BLOCK
    return 256
# Decode experts: "tkg" (default) runs NF.moe_tkg (selective while
# T * top_k < E, else every expert). "dedup" runs the unique-expert kernel
# (NF moe_dedup_decode) for a step of MOE_DEDUP_MIN_TOKENS to
# MOE_DEDUP_MAX_TOKENS rows, for example a 16-row speculative verify step. It
# reads each routed expert once, not all E experts. A 1-row step stays on the
# selective NF.moe_tkg.
MOE_DECODE_IMPL = os.environ.get("VLLM_NEURON_GEMMA4_MOE_DECODE", "tkg")
_MOE_DECODE_IMPLS = ("tkg", "dedup")
if MOE_DECODE_IMPL not in _MOE_DECODE_IMPLS:
    raise ValueError(
        f"VLLM_NEURON_GEMMA4_MOE_DECODE must be one of {_MOE_DECODE_IMPLS}, "
        f"got {MOE_DECODE_IMPL!r}"
    )
# The smallest decode step that runs on the unique-expert kernel. 2 keeps the
# 1-row step on the selective moe_tkg; 1 also moves it to the dedup kernel.
MOE_DEDUP_MIN_TOKENS = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_DEDUP_MIN_TOKENS", "2"))
# 128 is the one-tile kernel. Up to 512 rows the row-tiled kernel runs
# (VLLM_NEURON_GEMMA4_MOE_DEDUP_MAX_TOKENS, e.g. 256 for batch 32 at K=7).
MOE_DEDUP_MAX_TOKENS = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_DEDUP_MAX_TOKENS", "128"))
# Skip the zero-padded hidden rows/columns (2816 of 3072) in the row-tiled dedup kernel.
MOE_DEDUP_SKIP_PAD = os.environ.get("VLLM_NEURON_GEMMA4_MOE_DEDUP_SKIP_PAD", "0") == "1"
# FP8 expert weights (float8_e4m3, Trn2 range 240) with per-output-channel scales:
# gate_up per (expert, output column), down per expert. Quantized from the bf16
# checkpoint at load (per rank). Decode runs the dedup kernels, prefill the
# gathered kernel (both read the FP8 copy); other paths dequantize in torch.
MOE_FP8 = os.environ.get("VLLM_NEURON_GEMMA4_MOE_FP8", "0") == "1"
# Routed-row decode MoE (moe_routed_decode): decode steps with at least this many
# rows compute only the rows routed to each expert (cost ~flat in rows). 0 = off.
MOE_ROUTED_MIN_ROWS = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_ROUTED_MIN_ROWS", "0"))
# Extra routed passes for experts with more routed rows than the first table holds.
MOE_ROUTED_OVERFLOW_PASSES = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_ROUTED_OVERFLOW_PASSES", "1"))
MOE_ROUTED_ZERO_PAD = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ROUTED_ZERO_PAD", "0") == "1"
# With OVERFLOW_PASSES=0, an expert with more routed rows than the table holds
# (NP, e.g. 128 at NP_MIN=128) would silently lose rows. The guard (default on)
# also runs the dedup kernel in the same graph and takes its output for the
# whole step when any expert overflows (static graph: the dedup call runs every
# step, so a guarded routed layer costs routed + dedup). It keeps the default
# exact; a throughput config that sets GUARD=0 accepts the drop
# risk for steps where one expert gets more than NP rows (duplicate real rows).
# The two other exact settings: OVERFLOW_PASSES >= 1 (second kernel call), or
# NP_MAX/NP_MIN >= the step's rows.
MOE_ROUTED_OVERFLOW_GUARD = os.environ.get("VLLM_NEURON_GEMMA4_MOE_ROUTED_OVERFLOW_GUARD", "1") == "1"
_FP8_MAX = 240.0
# Unrolled expert slots of the unique-expert kernel. Unset (default): all
# min(top_k * T, E) slots are unrolled, and a slot with no expert still runs
# its matmuls. An int S0: the first S0 slots are unrolled, and the kernel runs
# the rest in a loop bounded by the unique expert count of the step, so empty
# slots cost no matmul time. The result is the same. Set S0 near the smallest
# usual unique count (the loop has a fixed cost per iteration).
# VLLM_NEURON_GEMMA4_MOE_DEDUP_TAIL_UNROLL is the slots per core in one loop
# iteration (0: the number of weight buffers of the kernel).
_DEDUP_SLOTS_ENV = os.environ.get("VLLM_NEURON_GEMMA4_MOE_DEDUP_SLOTS", "")
MOE_DEDUP_STATIC_SLOTS = int(_DEDUP_SLOTS_ENV) if _DEDUP_SLOTS_ENV else None
# VLLM_NEURON_GEMMA4_MOE_DEDUP_SLOTS_WIDE=S1 with _WIDE_MIN_ROWS=N: steps of at least N rows use S1 static
# slots instead of DEDUP_SLOTS (e.g. 40 for the 16-row DFlash verify, 88 for the 6-8-row long-clip verify).
_DEDUP_SLOTS_WIDE_ENV = os.environ.get("VLLM_NEURON_GEMMA4_MOE_DEDUP_SLOTS_WIDE", "")
MOE_DEDUP_STATIC_SLOTS_WIDE = int(_DEDUP_SLOTS_WIDE_ENV) if _DEDUP_SLOTS_WIDE_ENV else None
MOE_DEDUP_WIDE_MIN_ROWS = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_DEDUP_SLOTS_WIDE_MIN_ROWS", "16"))
MOE_DEDUP_TAIL_UNROLL = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_DEDUP_TAIL_UNROLL", "0"))
# VLLM_NEURON_GEMMA4_MOE_DEDUP_KMAJOR=1 maps the hidden index to the K tiles of
# the unique-expert kernel so that each partition reads its gate_up rows of an
# expert in one contiguous DMA run (16.9 KB, not 24 runs of 704 bytes).
MOE_DEDUP_KMAJOR = os.environ.get("VLLM_NEURON_GEMMA4_MOE_DEDUP_KMAJOR", "0") == "1"
# Decode router top-k. "loop" (default) is K sequential rounds of max, compare
# and mask. "topk" uses torch.topk (one max8 pass on Neuron for K <= 8); it
# selects the same experts as "loop" unless a row has equal probabilities at
# the K-th place. "rank" gives the result of "loop" exactly, also for ties,
# from one pairwise rank over [T, E, E] with no sequential rounds; it is the
# fastest at T = 1 but grows with T * E * E. "topkx" also gives the result of
# "loop" exactly: it takes the values of torch.topk and resolves equal values
# in [T, K, E] work. "exact" uses "rank" for a 1-row step and "topkx" for
# more rows (the faster exact method of each on trn2). Prefill always uses
# "loop".
MOE_ROUTER_IMPL = os.environ.get("VLLM_NEURON_GEMMA4_ROUTER", "loop")
# VLLM_NEURON_GEMMA4_PREFILL_ROUTER: the prefill top-k ("loop" default; "topkx"
# gives the same experts and slots from one torch.topk, see _top_k_torch_exact).
MOE_PREFILL_ROUTER_IMPL = os.environ.get("VLLM_NEURON_GEMMA4_PREFILL_ROUTER", "loop")
# VLLM_NEURON_GEMMA4_MOE_EARLY_TABLES=1: issue the item-loop router and tables
# before the dense MLP of the same layer (see Gemma4DecoderLayer._dense_and_moe).
MOE_EARLY_TABLES = os.environ.get("VLLM_NEURON_GEMMA4_MOE_EARLY_TABLES", "0") == "1"
# VLLM_NEURON_GEMMA4_MOE_PREFILL_DROP_MAX=N (APPROXIMATION, default 0 = off):
# prefill MoE drops the routes of experts with <= N tokens (Gemma4MoE._drop_thin_experts).
MOE_PREFILL_DROP_MAX = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_PREFILL_DROP_MAX", "0"))
_MOE_ROUTER_IMPLS = ("loop", "topk", "rank", "topkx", "exact")
if MOE_ROUTER_IMPL not in _MOE_ROUTER_IMPLS:
    raise ValueError(
        f"VLLM_NEURON_GEMMA4_ROUTER must be one of {_MOE_ROUTER_IMPLS}, "
        f"got {MOE_ROUTER_IMPL!r}"
    )
# The NKI expert kernels need at least this many intermediate columns per rank
# and a hidden dimension in whole tiles of this size. The padded layout serves
# both prefill and decode, so one copy of the weights is kept.
# VLLM_NEURON_GEMMA4_MOE_MIN_INTERMEDIATE: pad the per-rank expert intermediate
# size up to this (nkilib moe_cte / moe_tkg need >= 128). The item-loop and dedup
# kernels take any size, so TP8 (I_r = 88) can set it to 0 when only they run.
MOE_MIN_INTERMEDIATE_PER_RANK = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_MIN_INTERMEDIATE", "128"))
# VLLM_NEURON_GEMMA4_MOE_HIDDEN_TILE: 512 (default) or 128. With 128 the hidden
# size 2816 is not padded (2816 = 22 x 128), so the expert kernels read no zero
# rows of gate_up and no zero columns of down (8 % fewer expert bytes).
# VLLM_NEURON_GEMMA4_PREFILL_NORM_TOKEN_MAJOR=1: the torch prefill QKV path
# applies the q/k/v norms with tokens on the partition axis (see _prefill_qkv).
_PREFILL_NORM_TOKEN_MAJOR = os.environ.get("VLLM_NEURON_GEMMA4_PREFILL_NORM_TOKEN_MAJOR", "0") == "1"
_FUSED_QKV_KV2 = os.environ.get("VLLM_NEURON_GEMMA4_FUSED_QKV_KV2", "0") == "1"
# VLLM_NEURON_GEMMA4_PREFILL_NORM_KERNEL=1 (with TOKEN_MAJOR): run those norms
# through the nkilib rmsnorm_residual_prefill kernel.
_PREFILL_NORM_KERNEL = os.environ.get("VLLM_NEURON_GEMMA4_PREFILL_NORM_KERNEL", "0") == "1"
# VLLM_NEURON_GEMMA4_PREFILL_NORM_MAX_TOKENS=N: apply the two flags above only to
# prefill buckets of at most N tokens (0 = all). 30-layer text prefill: -7 ms at
# 404 tokens, +1..+3 ms at 1000-2000.
_PREFILL_NORM_MAX_TOKENS = int(os.environ.get("VLLM_NEURON_GEMMA4_PREFILL_NORM_MAX_TOKENS", "0"))
MOE_HIDDEN_TILE = int(os.environ.get("VLLM_NEURON_GEMMA4_MOE_HIDDEN_TILE", "512"))
# nkilib moe_cte / moe_tkg read whole 512-column tiles, so with a hidden size off
# a multiple of 512 every prefill runs on the item-loop kernel and every decode
# step on the dedup kernel (set VLLM_NEURON_GEMMA4_MOE_DECODE=dedup and
# VLLM_NEURON_GEMMA4_MOE_DEDUP_MIN_TOKENS=1).


def _gu_scale_of(w: torch.Tensor) -> torch.Tensor:
    """[E, H, 2, I] -> [E, 2, I] fp32 per-output-column scale (amax / 240)."""
    return (w.abs().amax(dim=1) / _FP8_MAX).clamp(min=1e-12)


def _d_scale_of(w: torch.Tensor) -> torch.Tensor:
    """[E, I, H] -> [E] fp32 per-expert scale (amax / 240)."""
    return (w.abs().flatten(1).amax(dim=1) / _FP8_MAX).clamp(min=1e-12)


def _quant_fp8(w: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (w / scale).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)


def _expert_gate_up_loader(
    intermediate_size: int,
    shard_size: int,
    num_shards: int,
    padded_size: int,
    padded_hidden: int,
    quantize: bool = False,
    scale_only: bool = False,
):
    """``[E, 2*I, H]`` (gate rows, then up rows) -> this rank's
    ``[E, H_pad, 2, I_pad]``.

    Columns past ``shard_size`` are zero, so they add gelu(0) * 0 = 0. Rows past
    H are zero and meet the zero padding of the input.
    """

    def transform(slices, rank):
        start = (rank % num_shards) * shard_size
        gate = slices[0][:, start : start + shard_size, :]
        up = slices[0][
            :, intermediate_size + start : intermediate_size + start + shard_size, :
        ]
        out = torch.stack([gate, up], dim=1).permute(0, 3, 1, 2)
        out = F.pad(
            out,
            (0, padded_size - shard_size, 0, 0, 0, padded_hidden - out.shape[1]),
        )
        if scale_only:
            return _gu_scale_of(out.float()).reshape(out.shape[0], -1).contiguous()
        if quantize:
            out = _quant_fp8(out.float(), _gu_scale_of(out.float()).unsqueeze(1))
        return out.contiguous()

    return SafetensorsWeightLoader(transform=transform)


def _expert_down_loader(
    shard_size: int, num_shards: int, padded_size: int, padded_hidden: int,
    quantize: bool = False, scale_only: bool = False,
):
    """``[E, H, I]`` -> this rank's ``[E, I_pad, H_pad]``; the padding is zero."""

    def transform(slices, rank):
        start = (rank % num_shards) * shard_size
        out = slices[0][:, :, start : start + shard_size].transpose(1, 2)
        out = F.pad(
            out, (0, padded_hidden - out.shape[2], 0, padded_size - shard_size)
        )
        if scale_only:
            return _d_scale_of(out.float()).view(-1, 1).contiguous()
        if quantize:
            out = _quant_fp8(out.float(), _d_scale_of(out.float()).view(-1, 1, 1))
        return out.contiguous()

    return SafetensorsWeightLoader(transform=transform)


class Gemma4MoE(nn.Module):
    """Routed expert MLP of a Gemma4 MoE layer.

    Router (as in HF ``Gemma4TextRouter``): RMSNorm without weight, times
    ``router.scale * H**-0.5``, projection to E logits, softmax, top-k,
    renormalize over the top-k, times ``per_expert_scale``. It runs in torch in
    FP32 and is small next to the experts. The top-k is an iterated max by
    default; ``VLLM_NEURON_GEMMA4_ROUTER=rank`` gives the same selection in
    one step for decode (see ``MOE_ROUTER_IMPL``). The expert input is
    ``pre_feedforward_layernorm_2(residual)``.

    The experts run in ``NF.moe_tkg`` with the affinities in ``[T, E]``, zero
    for the experts a token did not select, scaling each expert output after
    its MLP (POST_SCALE). Decode loads only the selected experts while
    ``T * top_k < E`` and runs every expert above that. Prefill runs the
    blockwise ``NF.moe_cte`` over the selected experts only. The public nkilib
    moe_cte has no GELU gate activation, so ``nkilib_gelu_patch`` adds it first.
    ``VLLM_NEURON_GEMMA4_MOE_PREFILL=tkg`` runs every expert on every token with
    ``NF.moe_tkg`` instead (about 16x the prefill expert compute).
    ``VLLM_NEURON_GEMMA4_MOE_DECODE=dedup`` runs a decode step of 2 to 128 rows
    on the unique-expert kernel (``_experts_dedup``), which reads each routed
    expert once. ``VLLM_NEURON_GEMMA4_MOE_PREFILL=once`` runs a prefill of at
    most ``MOE_ONCE_MAX_TOKENS`` tokens on the expert-once kernel
    (``_experts_once``), and longer ones on ``moe_cte``.
    ``VLLM_NEURON_GEMMA4_MOE_PREFILL=gather`` runs a prefill of at most
    ``MOE_GATHER_MAX_TOKENS`` tokens on the gathered expert-once kernel
    (``_experts_gather``), and longer ones on ``moe_cte``.
    ``VLLM_NEURON_GEMMA4_MOE_PREFILL=itemloop`` runs a prefill of at most
    ``MOE_ITEMLOOP_MAX_TOKENS`` tokens on the item-loop kernel
    (``_experts_itemloop``), and longer ones on ``moe_cte``.
    """

    def __init__(self, config: Gemma4Config):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.top_k = config.top_k_experts
        self.eps = config.rms_norm_eps
        self.intermediate_size = config.moe_intermediate_size
        if self.intermediate_size % self.world_size != 0:
            raise ValueError(
                f"moe_intermediate_size={self.intermediate_size} must be divisible "
                f"by TP={self.world_size}"
            )
        self.intermediate_size_per_rank = self.intermediate_size // self.world_size
        self.padded_intermediate_size_per_rank = max(
            self.intermediate_size_per_rank, MOE_MIN_INTERMEDIATE_PER_RANK
        )
        self.padded_hidden_size = -(-self.hidden_size // MOE_HIDDEN_TILE) * (
            MOE_HIDDEN_TILE
        )
        dtype = config.torch_dtype
        H, E = self.hidden_size, self.num_experts
        I_r = self.padded_intermediate_size_per_rank
        H_p = self.padded_hidden_size

        self.norm = Gemma4RMSNorm(H, self.eps, dtype)  # pre_feedforward_layernorm_2
        # The router runs in FP32. Keep its parameters in FP32 too: a checkpoint
        # with router_dtype float32 stores them in FP32, and a BF16 copy would
        # round the routing logits before the top-k.
        self.router_proj_weight = nn.Parameter(torch.empty(E, H, dtype=torch.float32))
        self.router_scale = nn.Parameter(torch.ones(H, dtype=torch.float32))
        self.per_expert_scale = nn.Parameter(torch.ones(E, dtype=torch.float32))
        wdt = torch.float8_e4m3fn if MOE_FP8 else dtype
        self.gate_up_proj_weight = nn.Parameter(
            torch.empty(E, H_p, 2, I_r, dtype=wdt), requires_grad=False
        )
        self.down_proj_weight = nn.Parameter(
            torch.empty(E, I_r, H_p, dtype=wdt), requires_grad=False
        )
        if MOE_FP8:
            self.gate_up_scale = nn.Parameter(
                torch.ones(E, 2 * I_r, dtype=torch.float32), requires_grad=False
            )
            self.down_scale = nn.Parameter(
                torch.ones(E, 1, dtype=torch.float32), requires_grad=False
            )

        if MOE_PREFILL_IMPL in ("cte", "once", "gather", "tkgdyn", "itemloop"):
            from vllm_neuron.model.gemma4.nkilib_gelu_patch import (
                ensure_moe_cte_gelu,
            )

            ensure_moe_cte_gelu()

        shard = self.intermediate_size_per_rank
        set_weight_loader(
            self.gate_up_proj_weight,
            _expert_gate_up_loader(
                self.intermediate_size, shard, self.world_size, I_r, H_p, quantize=MOE_FP8
            ),
        )
        set_weight_loader(
            self.down_proj_weight,
            _expert_down_loader(shard, self.world_size, I_r, H_p, quantize=MOE_FP8),
        )
        if MOE_FP8:
            set_weight_loader(
                self.gate_up_scale,
                _expert_gate_up_loader(
                    self.intermediate_size, shard, self.world_size, I_r, H_p, scale_only=True
                ),
            )
            set_weight_loader(
                self.down_scale,
                _expert_down_loader(shard, self.world_size, I_r, H_p, scale_only=True),
            )

    def route(
        self, hidden_states: torch.Tensor, impl: str = "loop"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the affinities ``[T, E]`` and the expert indices ``[T, K]``.

        ``impl`` selects the top-k (see ``MOE_ROUTER_IMPL``).
        """
        if (impl == "nkif" and self.top_k == 8 and hidden_states.shape[0] % 128 == 0
                and hidden_states.shape[1] % 128 == 0 and can_run_kernel(hidden_states)
                and _RPK._wrapped is not None):
            # The whole router in one NKI call (router_prefill_kernel.py): norm,
            # matmul, softmax, top-8 (loop order), renormalize, per-expert scale.
            aff, idx = _RPK._wrapped[get_logical_nc_config()](
                hidden_states.contiguous(),
                self.router_proj_weight.float().t().contiguous(),
                (self.router_scale.float() * self.hidden_size**-0.5).view(1, -1),
                self.per_expert_scale.float().view(1, -1),
                eps=float(self.eps),
            )
            return aff, idx
        x = hidden_states.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        x = x * (self.router_scale.float() * self.hidden_size**-0.5)
        probs = torch.softmax(F.linear(x, self.router_proj_weight.float()), dim=-1)
        if impl == "exact":
            impl = "rank" if probs.shape[0] == 1 else "topkx"
        if impl == "rank":
            selected, indices = self._top_k_rank(probs)
        elif impl == "topkx":
            selected, indices = self._top_k_torch_exact(probs)
        elif impl == "topk":
            selected, indices = self._top_k_torch(probs)
        elif impl == "loopf":
            selected, indices = self._top_k_loop_f32(probs)
        elif impl == "nki8" and self.top_k == 8 and probs.shape[0] % 128 == 0 and can_run_kernel(probs) \
                and _RT8._wrapped is not None:
            selected, indices = self._top_k_nki8(probs)
        else:
            selected, indices = self._top_k_loop(probs)
        weights = probs * selected.to(probs.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        weights = weights * self.per_expert_scale.float()
        return weights, indices

    def _top_k_loop(self, probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """K rounds of max, compare and mask. Returns the selection mask
        ``[T, E]`` and the indices ``[T, K]`` in int32.

        Each round picks exactly one expert: the highest index among the
        maxima. The index feeds the kernel's indirect weight DMA, so it is
        clamped into range: an all-NaN row (warmup garbage) matches no maximum
        and gives index 0 in every round. torch.argmax is avoided for the same
        reason.
        """
        expert_ids = torch.arange(
            self.num_experts, device=probs.device, dtype=torch.int32
        )
        remaining = probs
        selected = torch.zeros_like(probs, dtype=torch.bool)
        indices = []
        for _ in range(self.top_k):
            peak = remaining.amax(dim=-1, keepdim=True)
            index = torch.where(remaining == peak, expert_ids, -1).amax(
                dim=-1, keepdim=True
            )
            index = index.clamp(0, self.num_experts - 1)
            hit = expert_ids == index
            indices.append(index)
            selected = selected | hit
            remaining = remaining.masked_fill(hit, -1.0)
        return selected, torch.cat(indices, dim=-1).to(torch.int32).contiguous()

    def _drop_thin_experts(self, affinities: torch.Tensor, real: torch.Tensor | None) -> torch.Tensor:
        """APPROXIMATION (prefill only, VLLM_NEURON_GEMMA4_MOE_PREFILL_DROP_MAX=N):
        drop every (token, expert) pair of an expert that holds at most N real
        tokens in this prefill, and renormalize each token's remaining weights
        to the same total. Fewer, fuller items for the item-loop kernel. The
        dropped expert ids stay in expert_index; their weight is 0, and the
        tables skip zero-weight pairs. A token keeps at least one expert."""
        a = affinities
        if real is not None:
            a = torch.where(real, a, torch.zeros_like(a))
        nz = (a != 0)
        cnt = nz.float().sum(0, keepdim=True)  # tokens per expert
        thin = (cnt <= float(MOE_PREFILL_DROP_MAX)) & (cnt > 0)
        keep = nz & ~thin
        # Never drop all of a token's experts.
        none_left = ~keep.any(-1, keepdim=True)
        keep = keep | (nz & none_left)
        kept = torch.where(keep, a, torch.zeros_like(a))
        tot = a.sum(-1, keepdim=True)
        ksum = kept.sum(-1, keepdim=True)
        scale = torch.where(ksum != 0, tot / torch.where(ksum != 0, ksum, torch.ones_like(ksum)), torch.ones_like(ksum))
        return kept * scale

    def _top_k_nki8(self, probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``_top_k_loop`` on the vector engine's max8 / find_index8 (one NKI call,
        ``router_top8_kernel``): the same experts and slot order, also for
        equal probabilities. The selection mask is a one-hot sum of the indices."""
        idx = _RT8._wrapped[get_logical_nc_config()](probs.float().contiguous())
        idx = idx[0] if isinstance(idx, (tuple, list)) else idx
        E = self.num_experts
        ids = torch.arange(E, device=probs.device, dtype=torch.float32)
        hit = (idx.float().unsqueeze(-1) == ids.view(1, 1, E)).float().sum(1)
        return hit > 0, idx.to(torch.int32).contiguous()

    def _top_k_loop_f32(self, probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``_top_k_loop`` with every compare and select in fp32 (expert ids
        < 2**24 are exact), so the device runs it on the vector engine instead
        of int32 GpSimd ops. Same experts, same order."""
        E = self.num_experts
        ids = torch.arange(E, device=probs.device, dtype=torch.float32)
        remaining = probs.float()
        sel = torch.zeros_like(remaining)
        indices = []
        for _ in range(self.top_k):
            peak = remaining.amax(dim=-1, keepdim=True)
            index = torch.where(remaining == peak, ids, -1.0).amax(dim=-1, keepdim=True)
            index = index.clamp(0.0, float(E - 1))
            hit = (ids == index).float()
            indices.append(index)
            sel = sel + hit
            remaining = torch.where(hit > 0, -1.0, remaining)
        return sel > 0, torch.cat(indices, dim=-1).to(torch.int32).contiguous()

    def _top_k_rank(self, probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The result of ``_top_k_loop`` from one pairwise rank, with no
        sequential rounds.

        The loop takes the experts in the order "larger probability first,
        then larger index first". The rank of expert i in that order is the
        number of experts j with ``p_j > p_i``, or ``p_j == p_i`` and
        ``j > i``. In a row without NaN the ranks are a permutation of
        ``0 .. E-1``, so expert i is selected when its rank is below K, and
        index slot r holds the expert of rank r. This holds also for equal
        probabilities.

        A softmax row with a NaN is NaN in every column. All comparisons are
        then false and every rank is 0. The loop gives index 0 in every slot
        for such a row, so the indices are set to 0 here too. The weights are
        NaN in all columns with both methods.
        """
        T, E = probs.shape
        expert_ids = torch.arange(E, device=probs.device, dtype=torch.int32)
        p_i = probs.unsqueeze(-1)  # [T, E(i), 1]
        p_j = probs.unsqueeze(-2)  # [T, 1, E(j)]
        later = (expert_ids.unsqueeze(-1) < expert_ids.unsqueeze(0)).unsqueeze(0)
        before = (p_j > p_i) | ((p_j == p_i) & later)  # [T, E(i), E(j)]
        rank = before.to(torch.int32).sum(dim=-1)  # [T, E]
        selected = rank < self.top_k
        slots = torch.arange(self.top_k, device=probs.device, dtype=torch.int32)
        at_slot = rank.unsqueeze(-1) == slots  # [T, E, K]
        indices = torch.where(at_slot, expert_ids.unsqueeze(-1), -1).amax(dim=1)
        nan_row = probs[:, :1] != probs[:, :1]
        indices = torch.where(nan_row, 0, indices.clamp(0, E - 1))
        return selected, indices.to(torch.int32).contiguous()

    def _top_k_torch_exact(
        self, probs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The result of ``_top_k_loop`` from ``torch.topk`` values, also for
        equal probabilities.

        The K largest values (with repeats) do not depend on how torch.topk
        orders equal values, so only the values of torch.topk are used. Let v
        be these values, in descending order. The experts with ``p > v[K-1]``
        are selected. The remaining places go to the experts with
        ``p == v[K-1]`` of highest index, as in the loop. The slot of a
        selected expert i is the number of values in v above ``p_i``, plus the
        number of selected experts of the same probability and a higher index.
        The counts over higher indices are one matmul with a strictly lower
        triangular 0/1 matrix ``[E, E]``, exact in FP32 for E <= 2**24.
        NaN rows get index 0 in every slot, as with the loop.
        """
        T, E = probs.shape
        K = self.top_k
        expert_ids = torch.arange(E, device=probs.device, dtype=torch.int32)
        # higher[j, i] = 1 where j > i, so (m @ higher)[i] = sum_{j > i} m[j].
        higher = (expert_ids.unsqueeze(-1) > expert_ids.unsqueeze(0)).to(probs.dtype)
        values = torch.topk(probs, K, dim=-1).values  # [T, K], descending
        last = values[:, K - 1 :]
        above = probs > last
        tied = probs == last
        free = K - above.to(torch.int32).sum(dim=-1, keepdim=True)
        tied_higher = torch.matmul(tied.to(probs.dtype), higher)
        selected = above | (tied & (tied_higher < free.to(probs.dtype)))
        # Slot of each selected expert.
        p = probs.unsqueeze(1)  # [T, 1, E]
        v = values.unsqueeze(-1)  # [T, K, 1]
        n_above = (v > p).to(torch.int32).sum(dim=1)  # [T, E]
        same = (v == p) & selected.unsqueeze(1)  # [T, K, E]
        same_higher = torch.matmul(same.to(probs.dtype), higher)  # [T, K, E]
        same_higher = torch.where(same, same_higher, 0.0).amax(dim=1)
        slot = n_above + same_higher.to(torch.int32)
        slots = torch.arange(K, device=probs.device, dtype=torch.int32)
        at_slot = (slot.unsqueeze(-1) == slots) & selected.unsqueeze(-1)  # [T, E, K]
        indices = torch.where(at_slot, expert_ids.unsqueeze(-1), -1).amax(dim=1)
        nan_row = probs[:, :1] != probs[:, :1]
        indices = torch.where(nan_row, 0, indices.clamp(0, E - 1))
        return selected, indices.to(torch.int32).contiguous()

    def _top_k_torch(self, probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``torch.topk``. Equal probabilities at the K-th place can select a
        different expert than ``_top_k_loop``. NaN rows get index 0."""
        E = probs.shape[-1]
        _, indices = torch.topk(probs, self.top_k, dim=-1)
        indices = indices.to(torch.int32)
        nan_row = probs[:, :1] != probs[:, :1]
        indices = torch.where(nan_row, 0, indices.clamp(0, E - 1))
        expert_ids = torch.arange(E, device=probs.device, dtype=torch.int32)
        selected = (indices.unsqueeze(-1) == expert_ids).any(dim=1)
        return selected, indices.contiguous()

    def prepare_prefill(
        self, residual: torch.Tensor, positions: torch.Tensor | None = None
    ) -> dict | None:
        """Router, norm and item tables of an item-loop prefill (token-gathered
        input), so a caller can issue them ahead of independent work. None when
        this prefill does not take the item-loop path."""
        if not self._use_itemloop_prefill(residual.shape[0], True):
            return None
        real = None
        if positions is not None and positions.shape[0] == residual.shape[0]:
            token_ids = torch.arange(positions.shape[0], device=positions.device)
            last_real = torch.where(
                positions == positions.amax(), token_ids, -1
            ).amax()
            real = (token_ids <= last_real).unsqueeze(-1)
            residual = torch.where(real, residual, torch.zeros_like(residual))
        affinities, expert_index = self.route(residual, impl=MOE_PREFILL_ROUTER_IMPL)
        if real is not None:
            affinities = torch.where(real, affinities, torch.zeros_like(affinities))
        hidden = self.norm(residual)
        if self.padded_hidden_size > self.hidden_size:
            hidden = F.pad(hidden, (0, self.padded_hidden_size - self.hidden_size))
        from vllm_neuron.functional.moe.moe_itemloop_prefill import (
            moe_itemloop_tables,
        )
        T = hidden.shape[0]
        pad = (-T) % 128
        aff_p = F.pad(affinities, (0, 0, 0, pad)) if pad else affinities
        idx_p = F.pad(expert_index, (0, 0, 0, pad)) if pad else expert_index
        tables = moe_itemloop_tables(T + pad, aff_p, self.top_k, idx_p)
        return {"hidden": hidden, "affinities": affinities,
                "expert_index": expert_index, "tables": tables}

    def forward(
        self,
        residual: torch.Tensor,
        is_prefill: bool,
        collectives: bool = True,
        positions: torch.Tensor | None = None,
        prepared: dict | None = None,
        real_tokens: torch.Tensor | None = None,
        decode_real: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """With ``collectives=False`` the input is already token-gathered and the
        caller reduces the partial output across TP ranks.

        ``positions`` (prefill, all tokens) marks the padding past the last real
        token. Padded rows get zero input and zero affinity, so no garbage
        reaches the expert kernels.
        """
        if prepared is not None:
            output = self._experts_itemloop(
                prepared["hidden"], prepared["affinities"], prepared["expert_index"],
                tables=prepared["tables"],
            )
            return output[:, : self.hidden_size]
        if collectives and is_prefill and self.world_size > 1:
            residual = self.tp_group.all_gather(residual, dim=0)
        real = None
        if is_prefill and real_tokens is not None:
            # Packed prefill: positions restart per prompt, so the last real
            # token is not the one at the largest position. The real tokens are
            # the first packed_real_tokens rows (all padding is at the end).
            token_ids = torch.arange(residual.shape[0], device=residual.device)
            real = (token_ids < real_tokens.to(token_ids.dtype)).unsqueeze(-1)
            residual = torch.where(real, residual, torch.zeros_like(residual))
        elif (
            is_prefill
            and positions is not None
            and positions.shape[0] == residual.shape[0]
        ):
            token_ids = torch.arange(positions.shape[0], device=positions.device)
            last_real = torch.where(
                positions == positions.amax(), token_ids, -1
            ).amax()
            real = (token_ids <= last_real).unsqueeze(-1)
            residual = torch.where(real, residual, torch.zeros_like(residual))
        affinities, expert_index = self.route(
            residual, impl=MOE_PREFILL_ROUTER_IMPL if is_prefill else MOE_ROUTER_IMPL
        )
        if is_prefill and MOE_PREFILL_DROP_MAX > 0:
            affinities = self._drop_thin_experts(affinities, real)
        if real is not None:
            affinities = torch.where(real, affinities, torch.zeros_like(affinities))
        if decode_real is not None and decode_real.shape[0] == affinities.shape[0]:
            affinities = torch.where(decode_real, affinities, torch.zeros_like(affinities))
        if not is_prefill and DECODE_NORM_KERNEL:
            hidden = _decode_rmsnorm(self.norm, residual, out_cols=self.padded_hidden_size)
        else:
            hidden = self.norm(residual)
            if self.padded_hidden_size > self.hidden_size:
                hidden = F.pad(hidden, (0, self.padded_hidden_size - self.hidden_size))

        if MOE_FP8 and not (
            self._use_gather_prefill(hidden.shape[0], is_prefill)
            or self._use_itemloop_prefill(hidden.shape[0], is_prefill)
            or self._use_dedup_decode(hidden.shape[0], is_prefill)
            or self._use_routed_decode(hidden.shape[0], is_prefill)
        ):
            raise ValueError(
                f"VLLM_NEURON_GEMMA4_MOE_FP8: {hidden.shape[0]} rows "
                f"({'prefill' if is_prefill else 'decode'}) would run an MoE path "
                "without FP8 support. Use VLLM_NEURON_GEMMA4_MOE_PREFILL=gather "
                "(MOE_GATHER_MAX_TOKENS >= max_num_batched_tokens), "
                "VLLM_NEURON_GEMMA4_MOE_DECODE=dedup with DEDUP_MIN_TOKENS=1 and "
                "DEDUP_MAX_TOKENS >= the largest decode step."
            )
        if self._use_once_prefill(hidden.shape[0], is_prefill):
            output = self._experts_once(hidden, affinities)
        elif self._use_gather_prefill(hidden.shape[0], is_prefill):
            output = self._experts_gather(hidden, affinities)
        elif self._use_itemloop_prefill(hidden.shape[0], is_prefill):
            output = self._experts_itemloop(hidden, affinities, expert_index)
        elif (
            is_prefill
            and MOE_PREFILL_IMPL == "tkgdyn"
            and hidden.shape[0] <= MOE_TKGDYN_MAX_TOKENS
            and hidden.shape[0] % MOE_TKGDYN_BLOCK == 0
            and hidden.shape[0] // MOE_TKGDYN_BLOCK >= 2
        ):
            output = self._experts_tkg_dynamic(hidden, affinities)
        elif is_prefill and MOE_PREFILL_IMPL in ("cte", "once", "gather", "tkgdyn", "itemloop"):
            output = self._experts_cte(hidden, affinities)
        elif self._use_routed_decode(hidden.shape[0], is_prefill):
            output = self._experts_routed(hidden, affinities)
        elif self._use_dedup_decode(hidden.shape[0], is_prefill):
            output = self._experts_dedup(hidden, affinities)
        else:
            use_all_experts = is_prefill or (
                hidden.shape[0] * self.top_k / self.num_experts
                >= MOE_SELECTIVE_LOADING_THRESHOLD
            )
            output = self._experts_tkg(hidden, affinities, expert_index, use_all_experts)

        output = output[:, : self.hidden_size]
        if collectives and self.world_size > 1:
            if is_prefill:
                output = self.tp_group.reduce_scatter(output, dim=0)
            else:
                output = self.tp_group.all_reduce(output)
        return output

    @staticmethod
    def _use_once_prefill(num_tokens: int, is_prefill: bool) -> bool:
        """Return whether a prefill runs on the expert-once kernel."""
        return (
            MOE_PREFILL_IMPL == "once"
            and is_prefill
            and num_tokens <= MOE_ONCE_MAX_TOKENS
        )

    def _experts_once(
        self, hidden: torch.Tensor, affinities: torch.Tensor
    ) -> torch.Tensor:
        """Expert-once prefill: each expert's weights are read once per call.

        The layouts are those of ``_experts_dedup``. The kernel tiles the
        tokens by 128, so a token count off that multiple is padded with zero
        rows (zero input, zero affinity) and cut off after.
        """
        from vllm_neuron.functional.moe.moe_expert_once_prefill import (
            moe_expert_once_prefill,
        )

        E, H_p, _, I_r = self.gate_up_proj_weight.shape
        T = hidden.shape[0]
        pad = (-T) % 128
        if pad:
            hidden = F.pad(hidden, (0, 0, 0, pad))
            affinities = F.pad(affinities, (0, 0, 0, pad))
        output = moe_expert_once_prefill(
            hidden,
            affinities,
            self.gate_up_proj_weight.view(E, H_p, 2 * I_r),
            self.down_proj_weight,
            activation="gelu_tanh",
            signed_aff=True,
        )
        return output[:T].to(hidden.dtype)

    @staticmethod
    def _use_gather_prefill(num_tokens: int, is_prefill: bool) -> bool:
        """Return whether a prefill runs on the gathered expert-once kernel."""
        return (
            MOE_PREFILL_IMPL == "gather"
            and is_prefill
            and (MOE_GATHER_CHUNK or num_tokens <= MOE_GATHER_MAX_TOKENS)
        )

    def _experts_gather(
        self, hidden: torch.Tensor, affinities: torch.Tensor
    ) -> torch.Tensor:
        """Gathered expert-once prefill: each expert's weights are read once,
        and each expert runs only on its routed tokens.

        The layouts are those of ``_experts_dedup``. A token count off a
        multiple of 128 is padded with zero rows (zero input, zero affinity),
        which no expert gathers, and cut off after.
        """
        from vllm_neuron.functional.moe.moe_gather_prefill import moe_gather_prefill

        E, H_p, _, I_r = self.gate_up_proj_weight.shape
        T = hidden.shape[0]
        if T > MOE_GATHER_MAX_TOKENS:
            C = MOE_GATHER_MAX_TOKENS
            return torch.cat(
                [
                    self._experts_gather(hidden[i : i + C], affinities[i : i + C])
                    for i in range(0, T, C)
                ],
                dim=0,
            )
        pad = (-T) % 128
        if pad:
            hidden = F.pad(hidden, (0, 0, 0, pad))
            affinities = F.pad(affinities, (0, 0, 0, pad))
        output = moe_gather_prefill(
            hidden,
            affinities,
            self.gate_up_proj_weight.view(E, H_p, 2 * I_r),
            self.down_proj_weight,
            top_k=self.top_k,
            activation="gelu_tanh",
            static_tiles=MOE_GATHER_STATIC_TILES,
            out_bf16=MOE_GATHER_OUT_BF16,
            num_weight_buffers=MOE_GATHER_WEIGHT_BUFS,
            prefetch_index=MOE_GATHER_PREFETCH,
            gu_scale=self.gate_up_scale if MOE_FP8 else None,
            d_scale=self.down_scale if MOE_FP8 else None,
        )
        return output[:T].to(hidden.dtype)

    @staticmethod
    def _use_routed_decode(num_tokens: int, is_prefill: bool) -> bool:
        return MOE_ROUTED_MIN_ROWS > 0 and not is_prefill and num_tokens >= MOE_ROUTED_MIN_ROWS

    def _routed_overflow_fallback(self, hidden: torch.Tensor, affinities: torch.Tensor):
        """The dedup kernel as the overflow guard of the routed path, or None.

        Raises at trace time when the guard is on, there is no overflow pass, and
        the dedup kernel cannot run this step (more than MAX_ROWS_RT rows): its
        torch fallback would be far slower than the routed kernel.
        """
        if not MOE_ROUTED_OVERFLOW_GUARD or MOE_ROUTED_OVERFLOW_PASSES:
            return None
        from vllm_neuron.functional.moe.moe_dedup_decode import (
            can_use_moe_dedup_decode,
            can_use_moe_dedup_decode_rt,
        )

        gu = self.gate_up_proj_weight
        if not (can_use_moe_dedup_decode(hidden, gu) or can_use_moe_dedup_decode_rt(hidden, gu)):
            raise ValueError(
                f"VLLM_NEURON_GEMMA4_MOE_ROUTED_OVERFLOW_GUARD=1 with OVERFLOW_PASSES=0 needs the "
                f"dedup kernel as the fallback, which does not run {hidden.shape[0]} rows. Set "
                "VLLM_NEURON_GEMMA4_MOE_ROUTED_OVERFLOW_PASSES=1, or OVERFLOW_GUARD=0 to accept "
                "dropped rows for experts past the table size."
            )
        return lambda: self._experts_dedup(hidden, affinities)

    def _experts_routed(self, hidden: torch.Tensor, affinities: torch.Tensor) -> torch.Tensor:
        """Routed-row decode MoE: only the rows routed to each expert are computed."""
        from vllm_neuron.functional.moe.moe_routed_decode import moe_routed_decode

        E, H_p, _, I_r = self.gate_up_proj_weight.shape
        out = moe_routed_decode(
            hidden,
            affinities,
            self.gate_up_proj_weight.view(E, H_p, 2 * I_r),
            self.down_proj_weight,
            top_k=self.top_k,
            h_valid=self.hidden_size,
            gu_scale=self.gate_up_scale if MOE_FP8 else None,
            d_scale=self.down_scale if MOE_FP8 else None,
            overflow_passes=MOE_ROUTED_OVERFLOW_PASSES,
            fallback=self._routed_overflow_fallback(hidden, affinities),
        )
        return out.to(hidden.dtype)

    @staticmethod
    def _use_itemloop_prefill(num_tokens: int, is_prefill: bool) -> bool:
        """Return whether a prefill runs on the item-loop kernel."""
        return (
            MOE_PREFILL_IMPL == "itemloop"
            and is_prefill
            and (num_tokens <= MOE_ITEMLOOP_MAX_TOKENS or MOE_HIDDEN_TILE % 512 != 0)
        )

    def _experts_itemloop(
        self, hidden: torch.Tensor, affinities: torch.Tensor, expert_index: torch.Tensor | None = None,
        tables: tuple | None = None,
    ) -> torch.Tensor:
        """Item-loop prefill: each expert runs only on its routed tokens, in
        128-slot items, and its weights load once per role.

        The layouts are those of ``_experts_dedup``. A token count off a
        multiple of 128 is padded with zero rows (zero input, zero affinity),
        which no item holds, and cut off after. The kernel computes only the
        first ``hidden_size`` output columns (the padded ones are 0).
        """
        from vllm_neuron.functional.moe.moe_itemloop_prefill import (
            moe_itemloop_prefill,
        )

        E, H_p, _, I_r = self.gate_up_proj_weight.shape
        T = hidden.shape[0]
        pad = (-T) % 128
        if pad:
            hidden = F.pad(hidden, (0, 0, 0, pad))
            affinities = F.pad(affinities, (0, 0, 0, pad))
            if expert_index is not None:
                expert_index = F.pad(expert_index, (0, 0, 0, pad))
        output = moe_itemloop_prefill(
            hidden,
            affinities,
            self.gate_up_proj_weight.view(E, H_p, 2 * I_r),
            self.down_proj_weight,
            top_k=self.top_k,
            activation="gelu_tanh",
            h_valid=self.hidden_size,
            out_bf16=MOE_ITEMLOOP_OUT_BF16,
            expert_index=expert_index,
            tables=tables,
            gu_scale=self.gate_up_scale if MOE_FP8 else None,
            d_scale=self.down_scale if MOE_FP8 else None,
        )
        return output[:T].to(hidden.dtype)

    @staticmethod
    def _use_dedup_decode(num_tokens: int, is_prefill: bool) -> bool:
        """Return whether a step runs on the unique-expert decode kernel."""
        return (
            MOE_DECODE_IMPL == "dedup"
            and not is_prefill
            and MOE_DEDUP_MIN_TOKENS <= num_tokens <= MOE_DEDUP_MAX_TOKENS
        )

    def _experts_dedup(
        self, hidden: torch.Tensor, affinities: torch.Tensor
    ) -> torch.Tensor:
        """Unique-expert decode: each routed expert is read once per step.

        ``gate_up_proj_weight`` is ``[E, H_pad, 2, I_r]``, so its view as
        ``[E, H_pad, 2 * I_r]`` has the gate in the first ``I_r`` columns and
        the up projection in the next ``I_r``: the layout of the kernel.
        ``down_proj_weight`` is ``[E, I_r, H_pad]``. The affinities already
        hold the POST_SCALE weights. ``per_expert_scale`` is a learned value,
        so an expert is present where its weight is not 0 (``signed_aff``).
        """
        from vllm_neuron.functional.moe.moe_dedup_decode import moe_dedup_decode

        E, H_p, _, I_r = self.gate_up_proj_weight.shape
        extra = {}
        slots = MOE_DEDUP_STATIC_SLOTS
        if MOE_DEDUP_STATIC_SLOTS_WIDE is not None and hidden.shape[0] >= MOE_DEDUP_WIDE_MIN_ROWS:
            slots = MOE_DEDUP_STATIC_SLOTS_WIDE
        if slots is not None:
            extra = {
                "static_slots": slots,
                "tail_unroll": MOE_DEDUP_TAIL_UNROLL,
            }
        if MOE_DEDUP_KMAJOR:
            extra["k_major"] = True
        output = moe_dedup_decode(
            hidden,
            affinities,
            self.gate_up_proj_weight.view(E, H_p, 2 * I_r),
            self.down_proj_weight,
            top_k=self.top_k,
            all_routes_local=True,
            activation="gelu_tanh",
            signed_aff=True,
            h_valid=self.hidden_size if MOE_DEDUP_SKIP_PAD else 0,
            gu_scale=self.gate_up_scale if MOE_FP8 else None,
            d_scale=self.down_scale if MOE_FP8 else None,
            **extra,
        )
        return output.to(hidden.dtype)

    def _experts_tkg(
        self,
        hidden: torch.Tensor,
        affinities: torch.Tensor,
        expert_index: torch.Tensor,
        use_all_experts: bool,
    ) -> torch.Tensor:
        """``NF.moe_tkg``: the selected experts per token, or all of them.

        The selective kernel needs fp32 affinities and in-range indices. All-
        expert mode ignores the indices and tiles any number of tokens.
        """
        if use_all_experts:
            expert_index = torch.zeros(
                hidden.shape[0], self.top_k, dtype=torch.int32, device=hidden.device
            )
        return NF.moe_tkg(
            hidden_input=hidden,
            expert_gate_up_weights=self.gate_up_proj_weight,
            expert_down_weights=self.down_proj_weight,
            expert_affinities=affinities,
            expert_index=expert_index,
            is_all_expert=use_all_experts,
            rank_id=(
                torch.zeros((1, 1), dtype=torch.int32, device=hidden.device)
                if use_all_experts
                else None
            ),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            activation_fn=ActFnType.GELU_Tanh_Approx,
        )

    def _experts_tkg_dynamic(
        self, hidden: torch.Tensor, affinities: torch.Tensor
    ) -> torch.Tensor:
        """``NF.moe_tkg`` all-expert mode with dynamic control flow (prefill).

        Each expert finds its routed token blocks at run time and runs only
        those blocks, so an expert with few tokens does not compute a full pass.
        """
        expert_index = torch.zeros(
            hidden.shape[0], self.top_k, dtype=torch.int32, device=hidden.device
        )
        return NF.moe_tkg(
            hidden_input=hidden,
            expert_gate_up_weights=self.gate_up_proj_weight,
            expert_down_weights=self.down_proj_weight,
            # nkilib 0.7 traces the dynamic path only with non-fp32
            # affinities (the fp32 path has a dma_transpose shape mismatch).
            expert_affinities=affinities.to(hidden.dtype),
            expert_index=expert_index,
            is_all_expert=True,
            rank_id=torch.zeros((1, 1), dtype=torch.int32, device=hidden.device),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            activation_fn=ActFnType.GELU_Tanh_Approx,
            is_all_expert_dynamic=True,
            block_size=MOE_TKGDYN_BLOCK,
        )

    def _experts_cte(
        self, hidden: torch.Tensor, affinities: torch.Tensor
    ) -> torch.Tensor:
        """Blockwise prefill (``NF.moe_cte``) over the selected experts only."""
        block_size = _moe_cte_block_size(hidden.shape[0])
        (
            affinities_masked,
            token_position_to_id,
            block_to_expert,
            conditions,
        ) = NF.build_blockwise_mapping(
            expert_affinities=affinities,
            num_local_experts=self.num_experts,
            num_experts_per_token=self.top_k,
            block_size=block_size,
            moe_group=self.tp_group,
            tp_degree=self.world_size,
        )
        return NF.moe_cte(
            implementation=MoECTEImplementation.shard_on_block,
            conditions=conditions,
            hidden_states=hidden,
            expert_affinities_masked=affinities_masked,
            gate_up_proj_weight=self.gate_up_proj_weight,
            down_proj_weight=self.down_proj_weight,
            activation_function=ActFnType.GELU_Tanh_Approx,
            block_size=block_size,
            token_position_to_id=token_position_to_id.to(dtype=torch.int32),
            block_to_expert=block_to_expert.to(dtype=torch.int32),
            expert_affinities_scaling_mode=ExpertAffinityScaleMode.POST_SCALE,
            skip_token=True,
            skip_weight=MOE_CTE_SKIP_WEIGHT,
            is_tensor_update_accumulating=True,
            compute_dtype=nl.bfloat16,
        )


# =============================================================================
# Section 5: Decoder Layer
# 4 norms per layer + layer_scalar at the end.
# =============================================================================


class Gemma4DecoderLayer(nn.Module):
    """Single decoder layer with 4 norms and per-layer scalar.

    Architecture:
        hidden -> input_layernorm -> Attention -> post_attention_layernorm -> residual
               -> pre_feedforward_layernorm -> MLP -> post_feedforward_layernorm -> residual
               [E-variants: -> PLE gate -> gelu_tanh -> * per_layer_input -> PLE
                projection -> post_per_layer_input_norm -> residual]
               -> multiply by layer_scalar

    The PLE weights are small (2 x H x P per layer) and stay replicated on every
    rank, so the PLE residual runs on whatever token shard the residual stream
    holds (T/TP rows in sequence-parallel prefill, all rows in decode) with no
    collective.
    """

    def __init__(self, config: Gemma4Config, layer_idx: int):
        super().__init__()
        self.input_layernorm = Gemma4RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Gemma4RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.pre_feedforward_layernorm = Gemma4RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_feedforward_layernorm = Gemma4RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.self_attn = Gemma4Attention(config, layer_idx=layer_idx)
        self.mlp = Gemma4MLP(config)
        self.layer_idx = layer_idx

        # MoE layers add a routed expert MLP next to the dense MLP:
        #   h = post_ff(post_ff_1(mlp(pre_ff(x))) + post_ff_2(moe(pre_ff_2(x))))
        self.moe = None
        if config.enable_moe_block:
            self.moe = Gemma4MoE(config)
            self.post_feedforward_layernorm_1 = Gemma4RMSNorm(
                config.hidden_size, config.rms_norm_eps, config.torch_dtype
            )
            self.post_feedforward_layernorm_2 = Gemma4RMSNorm(
                config.hidden_size, config.rms_norm_eps, config.torch_dtype
            )

        # Per-layer learned scalar (multiplied at end of forward)
        self.layer_scalar = nn.Parameter(
            torch.ones(1, dtype=config.torch_dtype), requires_grad=False
        )

        # E-variant per-layer input (PLE) residual. Stored [in, out] for x @ W.
        self.hidden_size_per_layer_input = config.hidden_size_per_layer_input
        if self.hidden_size_per_layer_input:
            ple = self.hidden_size_per_layer_input
            self.per_layer_input_gate_weight = nn.Parameter(
                torch.empty(config.hidden_size, ple, dtype=config.torch_dtype)
            )
            self.per_layer_projection_weight = nn.Parameter(
                torch.empty(ple, config.hidden_size, dtype=config.torch_dtype)
            )
            self.post_per_layer_input_norm = Gemma4RMSNorm(
                config.hidden_size, config.rms_norm_eps, config.torch_dtype
            )
            for param, rows in (
                (self.per_layer_input_gate_weight, config.hidden_size),
                (self.per_layer_projection_weight, ple),
            ):
                set_weight_loader(
                    param,
                    sharding_weight_loader(
                        shard_dim=0,
                        shard_size=rows,
                        num_shards=1,
                        is_storage_transposed=True,
                    ),
                )

    def _is_decode(self, attn_metadata) -> bool:
        layer_name = self.self_attn.attn_layer_name
        max_query_len = attn_metadata[layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[layer_name]["decode_token_threshold"]
        return max_query_len <= decode_token_threshold

    def _dense_and_moe(
        self,
        residual: torch.Tensor,
        is_prefill: bool,
        positions: torch.Tensor | None = None,
        real_tokens: torch.Tensor | None = None,
        decode_real: torch.Tensor | None = None,
        return_both: bool = False,
    ) -> torch.Tensor:
        """``post_ff_1(mlp(x)) + post_ff_2(moe(x))`` with one collective each way.

        Both branches read the same residual, so prefill gathers the tokens
        once. Each branch leaves a partial sum per rank; the two are reduced in
        one call over ``[T, 2H]`` before the per-branch norms.
        """
        world_size = self.mlp.world_size
        x = residual
        if is_prefill and world_size > 1:
            x = self.mlp.tp_group.all_gather(x, dim=0)
        # MOE_EARLY_TABLES: router + item tables first, so they can run under the
        # dense MLP kernel (both read x; the tables do not depend on the MLP).
        prepared = self.moe.prepare_prefill(x, positions) if (is_prefill and MOE_EARLY_TABLES) else None
        dense = self.mlp(
            x,
            is_prefill=is_prefill,
            norm_weight=self.pre_feedforward_layernorm.weight,
            norm_eps=self.pre_feedforward_layernorm.variance_epsilon,
            collectives=False,
        )
        moe = self.moe(
            x,
            is_prefill=is_prefill,
            collectives=False,
            positions=positions,
            prepared=prepared,
            real_tokens=real_tokens,
            decode_real=decode_real,
        )
        both = torch.cat([dense, moe.to(dense.dtype)], dim=-1)
        if world_size > 1:
            if is_prefill:
                both = self.mlp.tp_group.reduce_scatter(both, dim=0)
            else:
                both = self.mlp.tp_group.all_reduce(both)
        if return_both:
            return both
        dense, moe = both.split(dense.shape[-1], dim=-1)
        return self.post_feedforward_layernorm_1(
            dense
        ) + self.post_feedforward_layernorm_2(moe)

    def _fused_norm_residual(
        self, norm: Gemma4RMSNorm, hidden_states: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        """Fused: residual + norm(hidden_states). Single memory pass."""
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + norm.variance_epsilon)
        return residual + (hidden_states * norm.weight.float()).to(input_dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        per_layer_input: torch.Tensor | None = None,
        shared_kv: dict | None = None,
    ) -> torch.Tensor:
        is_decode = self._is_decode(attn_metadata)

        # Attention with pre/post norms (post-norm + residual fused)
        residual = hidden_states
        hidden_states = (
            _decode_rmsnorm(self.input_layernorm, hidden_states)
            if is_decode
            else self.input_layernorm(hidden_states)
        )
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            positions=positions,
            attn_metadata=attn_metadata,
            shared_kv=shared_kv,
        )
        if (
            is_decode
            and ATTN_EPILOGUE_KERNEL
            and hidden_states.dim() == 2
            and can_run_kernel(residual)
        ):
            from vllm_neuron.utils.hardware_config import get_logical_nc_config

            hidden_states = _ATTN_EPI_WRAPPED[get_logical_nc_config()](
                hidden_states.to(residual.dtype).contiguous(),
                residual.contiguous(),
                self.post_attention_layernorm.weight.contiguous(),
                eps=float(self.post_attention_layernorm.variance_epsilon),
            )
        else:
            hidden_states = self._fused_norm_residual(
                self.post_attention_layernorm, hidden_states, residual
            )

        # MLP with fused pre-norm + post norm + residual fused
        residual = hidden_states
        if self.moe is not None:
            meta = (
                next(iter(attn_metadata.values()))
                if isinstance(attn_metadata, dict) and attn_metadata
                else None
            )
            real_tokens = (
                meta.get("packed_real_tokens") if isinstance(meta, dict) else None
            )
            decode_real = None
            if (
                is_decode
                and MOE_ROUTED_MIN_ROWS > 0
                and MOE_ROUTED_ZERO_PAD
                and isinstance(meta, dict)
                and meta.get("slot_mapping") is not None
                and meta["slot_mapping"].shape[0] == residual.shape[0]
            ):
                # Padded decode rows (PAD_SLOT_ID < 0) get zero affinity: they are
                # copies of a row and would all route to the same experts (a hot
                # expert past the routed kernel's table slots).
                decode_real = (meta["slot_mapping"] >= 0).view(-1, 1)
            fused_epi = (
                is_decode
                and MOE_EPILOGUE_KERNEL
                and not self.hidden_size_per_layer_input
                and can_run_kernel(residual)
                and residual.dim() == 2
            )
            hidden_states = self._dense_and_moe(
                residual,
                is_prefill=not is_decode,
                positions=positions,
                real_tokens=real_tokens,
                decode_real=decode_real,
                return_both=fused_epi,
            )
            if fused_epi:
                # Fused epilogue: post_ff_1/_2 norms, their sum, post_ff norm, residual add
                # and layer_scalar in one NKI kernel (was ~10 Vector/ACT passes).
                return _moe_epilogue(
                    hidden_states.to(residual.dtype),
                    residual,
                    self.post_feedforward_layernorm_1.weight,
                    self.post_feedforward_layernorm_2.weight,
                    self.post_feedforward_layernorm.weight,
                    self.layer_scalar,
                    self.post_feedforward_layernorm.variance_epsilon,
                )
        else:
            hidden_states = self.mlp(
                hidden_states,
                is_prefill=not is_decode,
                norm_weight=self.pre_feedforward_layernorm.weight,
                norm_eps=self.pre_feedforward_layernorm.variance_epsilon,
            )
        hidden_states = self._fused_norm_residual(
            self.post_feedforward_layernorm, hidden_states, residual
        )

        # E-variant PLE residual: gate(h) -> gelu_tanh -> * per_layer_input ->
        # projection -> post norm -> + h (HF Gemma4TextDecoderLayer).
        if self.hidden_size_per_layer_input:
            residual = hidden_states
            gate = torch.matmul(hidden_states, self.per_layer_input_gate_weight)
            gate = gelu_tanh(gate) * per_layer_input
            hidden_states = torch.matmul(gate, self.per_layer_projection_weight)
            hidden_states = self._fused_norm_residual(
                self.post_per_layer_input_norm, hidden_states, residual
            )

        # Per-layer scalar
        hidden_states = hidden_states * self.layer_scalar

        return hidden_states


# =============================================================================
# Section 6: Model Backbone
# Scaled embeddings (sqrt(hidden_size)), heterogeneous layers.
# =============================================================================


class Gemma4Model(nn.Module):
    """Gemma4 transformer backbone."""

    def __init__(self, config: Gemma4Config):
        super().__init__()
        self.config = config

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )

        # Gemma4: scale embedding output by sqrt(hidden_size).
        # The reference (HuggingFace) stores this as a bf16 buffer, causing
        # truncation (e.g., sqrt(5376)=73.32 -> bf16: 73.5). We replicate the
        # bf16 rounding on CPU to avoid .item() on meta tensors during init.
        self.embed_scale = (
            torch.tensor(
                config.hidden_size**0.5, dtype=config.torch_dtype, device="cpu"
            )
            .float()
            .item()
        )

        self.layers = nn.ModuleList(
            [
                Gemma4DecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )

        # Eagle3 / DFlash target: the layers whose input (the residual stream
        # after the previous layer) is captured as an aux hidden state. Empty
        # by default, so the forward captures nothing. The runner sets the
        # list through set_aux_hidden_state_layers().
        self.aux_hidden_state_layers: list[int] = []

        self.norm = Gemma4RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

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

        # E-variant per-layer input embeddings (PLE), HF Gemma4TextModel
        # get_per_layer_inputs / project_per_layer_inputs:
        #   tok  = embed_tokens_per_layer(ids) * sqrt(P)            [T, L*P]
        #   proj = norm_P((x @ W_plmp) * H^-0.5 .view(T, L, P))      [T, L, P]
        #   ple  = (proj + tok.view(T, L, P)) * 2^-0.5
        # where x is the scaled token embedding. The table is vocab-sharded like
        # embed_tokens (the same reduce-scatter / all-reduce, so the PLE rows
        # follow the residual stream's token shard); W_plmp is replicated.
        self.hidden_size_per_layer_input = config.hidden_size_per_layer_input
        if self.hidden_size_per_layer_input:
            ple = self.hidden_size_per_layer_input
            num_layers = config.num_hidden_layers
            ple_vocab = config.vocab_size_per_layer_input or config.vocab_size
            self.ple_vocab_size = ple_vocab
            self.embed_tokens_per_layer = VocabDimShardedEmbedding(
                vocab_size=ple_vocab,
                embed_dim=num_layers * ple,
                dtype=config.torch_dtype,
                tp_group=self.tp_group.device_group,
            )
            set_weight_loader(
                self.embed_tokens_per_layer.weight,
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=self.embed_tokens_per_layer.vocab_size_per_rank,
                    num_shards=self.world_size,
                    is_storage_transposed=False,
                    pad_shard=True,
                ),
            )
            self.per_layer_model_projection_weight = nn.Parameter(
                torch.empty(
                    config.hidden_size, num_layers * ple, dtype=config.torch_dtype
                )
            )
            set_weight_loader(
                self.per_layer_model_projection_weight,
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=config.hidden_size,
                    num_shards=1,
                    is_storage_transposed=True,
                ),
            )
            self.per_layer_projection_norm = Gemma4RMSNorm(
                ple, config.rms_norm_eps, config.torch_dtype
            )
            # HF multiplies the bf16 lookup by the bf16-cast sqrt(P) (16.0, exact)
            # and the bf16 projection by Python-float scalars.
            self.per_layer_embed_scale = (
                torch.tensor(ple**0.5, dtype=config.torch_dtype, device="cpu")
                .float()
                .item()
            )
            self.per_layer_projection_scale = config.hidden_size**-0.5
            self.per_layer_input_scale = 2.0**-0.5

    def _per_layer_inputs(
        self,
        input_ids: torch.LongTensor,
        inputs_embeds: torch.Tensor,
        scatter_tokens: bool,
        rank: torch.Tensor | None,
    ) -> torch.Tensor:
        """PLE inputs ``[T', L, P]`` for the T' tokens of this rank's shard."""
        num_layers = self.config.num_hidden_layers
        ple = self.hidden_size_per_layer_input
        tok = self.embed_tokens_per_layer(
            input_ids, scatter_tokens=scatter_tokens, rank=rank
        )
        tok = (tok * self.per_layer_embed_scale).view(-1, num_layers, ple)
        proj = torch.matmul(inputs_embeds, self.per_layer_model_projection_weight)
        proj = (proj * self.per_layer_projection_scale).view(-1, num_layers, ple)
        proj = self.per_layer_projection_norm(proj)
        return (proj + tok) * self.per_layer_input_scale

    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        attn_metadata: object | None = None,
        rank: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run the backbone. Return ``(hidden_states, aux_hidden_states)``.

        ``encoder_embedding_buffer`` and ``encoder_slot_mapping`` are the
        on-device encoder cache inputs of a multimodal prefill step (an audio
        LLM that uses this backbone as its text decoder). The encoder rows
        replace the placeholder rows after the ``sqrt(hidden_size)`` scale,
        because the scale applies to the token embeddings only.

        ``aux_hidden_states`` holds the input of each layer in
        ``aux_hidden_state_layers``. It is empty when no Eagle3 or DFlash
        draft is configured.
        """
        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        hidden_states = self.embed_tokens(
            input_ids, scatter_tokens=is_prefill, rank=rank
        )

        # Scale embedding output by sqrt(hidden_size)
        hidden_states = hidden_states * self.embed_scale

        # Multimodal prefill: scatter the encoder rows from the on-device
        # encoder cache into the placeholder rows. The merge reads the rows of
        # this SP rank, so it runs on the SP-sharded hidden_states.
        if (
            is_prefill
            and encoder_embedding_buffer is not None
            and encoder_slot_mapping is not None
        ):
            hidden_states, _ = NF.merge_multimodal_embeddings(
                hidden_states,
                encoder_embedding_buffer,
                encoder_slot_mapping,
                self.tp_group.rank_in_group_tensor,
            )

        # PLE token ids, as upstream vLLM: a position without a text token (a
        # prompt-embeds row) and an id outside the PLE vocabulary read row 0.
        # Build them from the full token list, before the SP slice below.
        ple_ids = None
        if self.hidden_size_per_layer_input:
            ple_ok = (input_ids >= 0) & (input_ids < self.ple_vocab_size)
            if inputs_embeds is not None and is_token_ids is not None:
                ple_ok = ple_ok & is_token_ids.reshape(input_ids.shape).to(torch.bool)
            ple_ids = torch.where(ple_ok, input_ids, torch.zeros_like(input_ids))

        # Merge prompt embeds (multimodal / external embeddings)
        if (
            is_prefill
            and self.world_size > 1
            and inputs_embeds is not None
            and is_token_ids is not None
        ):
            local_len = hidden_states.shape[0]
            start = self.rank * local_len
            inputs_embeds = inputs_embeds[start : start + local_len]
            is_token_ids = is_token_ids[start : start + local_len]

        hidden_states = NF.merge_prompt_embeds(
            hidden_states, inputs_embeds, is_token_ids
        )

        per_layer_inputs = None
        if self.hidden_size_per_layer_input:
            per_layer_inputs = self._per_layer_inputs(
                ple_ids, hidden_states, scatter_tokens=is_prefill, rank=rank
            )

        # K/V of each layer type's KV-sharing source layer for this forward,
        # read by the KV-shared layers (HF ``shared_kv_states``).
        shared_kv: dict = {}
        # Eagle3 / DFlash aux states: the input of each configured layer (id k
        # is the output of layer k - 1), as in upstream vLLM Gemma4.
        aux_hidden_states = []
        for layer_idx, decoder_layer in enumerate(self.layers):
            if layer_idx in self.aux_hidden_state_layers:
                aux_hidden_states.append(hidden_states)
            hidden_states = decoder_layer(
                hidden_states,
                positions=positions,
                attn_metadata=attn_metadata,
                per_layer_input=(
                    per_layer_inputs[:, layer_idx, :]
                    if per_layer_inputs is not None
                    else None
                ),
                shared_kv=shared_kv,
            )

        hidden_states = self.norm(hidden_states)

        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            # Prefill tokens are sequence-parallel. Gather the aux states the
            # same way, so the draft gets every token.
            aux_hidden_states = [
                self.tp_group.all_gather(aux, dim=0) for aux in aux_hidden_states
            ]

        return hidden_states, aux_hidden_states


# =============================================================================
# Section 7: Language Model Head
# Logit softcapping + tied embeddings.
# =============================================================================


@async_speculative_decoding
class Gemma4ForCausalLM(nn.Module, SupportsEagle3):
    """Gemma4 model with language modeling head.

    Includes final logit soft-capping: logits = cap * tanh(logits / cap)
    where cap = 30.0.

    When paired with the Gemma4 MTP draft head for speculative decoding, the
    runner sets ``emit_backbone_hidden = True`` (analogous to eagle3's
    ``set_aux_hidden_state_layers``). ``forward`` then returns the full-sequence
    final backbone hidden state ``[T, hidden_size]`` in output slot 2 — the
    single hidden the MTP drafter consumes (not eagle3's 3 concatenated aux
    layers). The ``@async_speculative_decoding`` epilogue appends
    ``last_accepted_token`` on spec-decode steps, exactly as for eagle3 targets.

    Eagle3 and DFlash targets (``SupportsEagle3``): the runner sets the aux
    layers with ``set_aux_hidden_state_layers``. ``forward`` then returns the
    captured layer inputs, concatenated to ``[T, n * hidden_size]``, in the
    same output slot. The aux list is empty by default, so the graphs do not
    change when no draft is configured.

    """

    # Parameters that stay in FP32 after the load. A subclass can add suffixes.
    _fp32_param_suffixes: tuple[str, ...] = _FP32_ROUTER_PARAMS

    @property
    def swa_min_kernel_block_len(self) -> int:
        """SWA read-frame alignment the runner applies to this model's sliding
        layers: the block table is padded so the TKG kernel's derived DMA block
        length is at least this many tokens (8 -> a 2048-token frame at
        P_MAX*LNC, the frame SWA_BATCH_SHARD_SPRIOR_MAX is matched to). Other
        models do not define this and keep the runner's P_MAX alignment.

        The frame is two sliding windows wide: 8 for the 1024-token window of
        31B (the validated 2048-token frame), 4 for the 512-token window of the
        E-variants (a 1024-token frame). SWA_BATCH_SHARD_SPRIOR_MAX (2048) stays
        at or above both frames, as the partitioned decode kernel requires."""
        window = self.config.sliding_window or 0
        derived = (2 * window) // (128 * 2)
        return min(SWA_MIN_KERNEL_BLOCK_LEN, derived) if derived > 0 else 1

    @property
    def use_canonical_kv_layout(self) -> bool:
        """Ask the runner to bind one canonical layout per pooled KV buffer on
        the native route. The sliding and global layers share each buffer with
        different layouts, and two typed views of one buffer become an
        AOTAutograd synthetic base that turns every slot write into a
        full-buffer select. Gemma4Attention reads the canonical tensor through
        a reshape and writes it with Gemma4Attention._write_kv."""
        return True

    def __init__(self, config: Gemma4Config):
        super().__init__()
        self.config = config
        self.model = Gemma4Model(config)
        self.final_logit_softcapping = config.final_logit_softcapping
        # Set by the runner for Gemma4 MTP spec decode; emits the final
        # backbone hidden state for the drafter. Default off (dense serving).
        self.emit_backbone_hidden = False

        # Synthetic rejection sampling. The rates are None unless the
        # speculative config sets ``rejection_sample_method="synthetic"``, and a
        # None value leaves the standard greedy rejection sampler unchanged. A
        # decode-only benchmark uses this to pin the acceptance length when the
        # KV cache holds no real prefill and the drafter cannot draft correctly.
        from vllm_neuron.nn.rejection_sampler import (
            resolve_synthetic_conditional_rates,
        )

        self._synthetic_conditional_rates = resolve_synthetic_conditional_rates()

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group

        self.on_device_sampling_config = (
            config.neuron_config.on_device_sampling_config
            if config.neuron_config
            else None
        )
        debug_logits_enabled = (
            config.neuron_config is not None
            and config.neuron_config.debug_logits_dir is not None
        )
        self._gather_logits = (
            config.neuron_config is not None and config.neuron_config.max_logprobs != 0
        ) or debug_logits_enabled

        # Sharded sampler (VLLM_NEURON_GEMMA4_SHARDED_SAMPLER): keep lm_head output
        # vocab-sharded and let the sampler run the distributed 2-step top-k over an
        # 8,192-wide shard instead of a bare torch.topk over the full 262,144 vocab.
        # torch.topk's iterative max costs ceil(k/8) full-vocab passes, which measured
        # 6.314 ms = 30.3% of the bs=1 64K decode step.
        #
        # One condition forces the gathered path regardless of the flag:
        #  - all_greedy: sample() routes to _argmax_sample, which with a real
        #    process_group calls distributed_argmax -- the original "distributed_argmax
        #    tracing issue" this gather_output=True was introduced to dodge. Top-k
        #    filtering is skipped entirely in that mode, so there is nothing to win.
        #
        # _gather_logits is NOT a condition: max_logprobs / debug_logits_dir consume
        # `logits` after the sampler, and forward() restores the full vocab width there
        # with an all_gather(dim=1) instead of forcing gather_output=True upstream.
        #
        # E-variants (per-layer inputs) use the gathered path unless the flag is set
        # explicitly. The sharded path gives wrong tokens for
        # Gemma4-E4B at TP 2 (131072-wide shards): a decode step after the first
        # token gives <unused1> loops. The gathered path gives the HF tokens.
        _explicit = envs.is_set("VLLM_NEURON_GEMMA4_SHARDED_SAMPLER")
        self._sharded_sampler = (
            envs.VLLM_NEURON_GEMMA4_SHARDED_SAMPLER
            and (_explicit or not config.has_per_layer_inputs)
            and self.on_device_sampling_config is not None
            and not self.on_device_sampling_config.all_greedy
        )
        # The flag is ON by default, so a bare fallback would warn every all_greedy /
        # no-on-device-sampling run about a flag the operator never set. Only warn when
        # it was requested EXPLICITLY; otherwise log the fallback at info level.
        # (Keep the message text stable -- harness gates grep for "requested but NOT
        # applied" as the witness that the sharded path actually engaged.)
        # Greedy target (all_greedy, no logprobs): keep lm_head vocab-sharded and
        # take the greedy ids with one all-gather of (value, index) per row
        # (sharded_greedy_argmax), not an all-gather of the [rows, 262144] logits.
        # Same ids as argmax over the gathered vocab, lowest id on a tie. The
        # final logit soft-cap is monotonic, so it is skipped on this path.
        self._sharded_greedy = (
            os.environ.get("VLLM_NEURON_GEMMA4_SHARDED_GREEDY", "0") == "1"
            and self.on_device_sampling_config is not None
            and self.on_device_sampling_config.all_greedy
            and not self._gather_logits
            and not self._sharded_sampler
        )
        if os.environ.get("VLLM_NEURON_GEMMA4_SHARDED_GREEDY", "0") == "1":
            logger.info(
                "VLLM_NEURON_GEMMA4_SHARDED_GREEDY: %s (all_greedy=%s, gather_logits=%s, "
                "sharded_sampler=%s)",
                "applied" if self._sharded_greedy else "NOT applied",
                self.on_device_sampling_config is not None
                and self.on_device_sampling_config.all_greedy,
                self._gather_logits,
                self._sharded_sampler,
            )
        if envs.VLLM_NEURON_GEMMA4_SHARDED_SAMPLER and not self._sharded_sampler:
            logger.log(
                logging.WARNING if _explicit else logging.INFO,
                "VLLM_NEURON_GEMMA4_SHARDED_SAMPLER requested but NOT applied "
                "(on_device_sampling=%s, all_greedy=%s); "
                "falling back to gathered full-vocab logits + torch.topk.",
                self.on_device_sampling_config is not None,
                self.on_device_sampling_config.all_greedy
                if self.on_device_sampling_config is not None
                else None,
            )

        # Tied embeddings: lm_head weight will be loaded from embed_tokens
        self.lm_head = nxdi_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not (self._sharded_sampler or self._sharded_greedy),
            tp_group=self.tp_group.device_group,
        )

        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=(
                    self.tp_group.device_group if self._sharded_sampler else None
                ),
            )

    def _apply_logit_softcapping(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply final logit soft-capping: logits = cap * tanh(logits / cap)."""
        if self.final_logit_softcapping is not None:
            cap = self.final_logit_softcapping
            logits = logits.float()
            logits = cap * torch.tanh(logits / cap)
        return logits

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.LongTensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        is_token_ids: torch.Tensor | None = None,
        attn_metadata: object | None = None,
        sampling_positions: torch.Tensor | None = None,
        sampling_params: torch.Tensor | None = None,
        spec_decode_metadata=None,
        logit_mask: torch.Tensor | None = None,
        rank: torch.Tensor | None = None,
        encoder_embedding_buffer: torch.Tensor | None = None,
        encoder_slot_mapping: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        positions = positions.to(torch.int32)

        first_layer_name = "layers.0.self_attn"
        max_query_len = attn_metadata[first_layer_name]["max_query_len"]
        decode_token_threshold = attn_metadata[first_layer_name][
            "decode_token_threshold"
        ]
        is_prefill = max_query_len > decode_token_threshold

        T = input_ids.shape[0]

        if is_prefill and ((T <= self.world_size) or (T % self.world_size != 0)):
            raise ValueError(
                f"Prompt Length ({T}) must be > world_size ({self.world_size}) for SP."
            )

        hidden_states, aux_hidden_states = self.model(
            input_ids,
            positions,
            attn_metadata=attn_metadata,
            rank=rank,
            inputs_embeds=inputs_embeds,
            is_token_ids=is_token_ids,
            encoder_embedding_buffer=encoder_embedding_buffer,
            encoder_slot_mapping=encoder_slot_mapping,
        )

        # Gather the rows to compute logits at, via a ONE-HOT MATMUL rather than
        # `torch.index_select`/advanced indexing. On the compiled Neuron backend
        # the index-gather over a multi-row (s_active>1 spec-decode verify) hidden
        # lowered incorrectly — it kept row 0 but ZEROED rows >= 1 (the K>1 verify
        # garbage: correct bonus at pos 0, `32256` at pos >= 1, from lm_head(0));
        # `.contiguous()` + advanced indexing did NOT fix it. The model itself is
        # correct (captured per-layer + final-norm hiddens are healthy at every
        # active position). A one-hot matmul `[S, T] @ [T, H] -> [S, H]` lowers to
        # a plain matmul (no gather stride/index lowering), which the backend
        # handles correctly for any number of rows. Equivalent to index_select.
        T = hidden_states.shape[0]
        one_hot = torch.nn.functional.one_hot(
            sampling_positions.to(torch.int64), num_classes=T
        ).to(hidden_states.dtype)  # [num_sample, T]
        hidden_states_for_logits = torch.matmul(
            one_hot, hidden_states
        )  # [num_sample, H]

        logits = self.lm_head(hidden_states_for_logits)

        # Apply final logit soft-capping (monotonic: not needed for greedy ids)
        if not self._sharded_greedy:
            logits = self._apply_logit_softcapping(logits)

        # Gemma4 MTP: emit the full-sequence final backbone hidden state so the
        # drafter can consume it. Emitted on-device (inside the compile
        # boundary) to keep the target→draft handoff a single device future,
        # mirroring eagle3's on-device aux-hidden concat (llama3/model.py:1536).
        backbone_hidden = hidden_states if self.emit_backbone_hidden else None
        # Eagle3 / DFlash: emit the aux hidden states, concatenated on the
        # device to [T, num_aux * hidden], in the same slot. The MTP drafter and
        # an aux-state drafter are never active together.
        if aux_hidden_states:
            backbone_hidden = torch.cat(aux_hidden_states, dim=-1)
            aux_buf = getattr(self, "_aux_hidden_buf", None)
            if (
                aux_buf is not None
                and backbone_hidden.shape[0] <= aux_buf.shape[0]
                and backbone_hidden.shape[1] == aux_buf.shape[1]
            ):
                # VLLM_NEURON_AUX_HIDDEN_BUF: write the draft features into a
                # persistent device buffer (an in-place, aliased NEFF output)
                # instead of a fresh [T, n * H] output that the runtime
                # allocates on every call. The slot then carries a 1-element
                # placeholder; the runner reads aux_buf[:T].
                aux_buf[: backbone_hidden.shape[0]].copy_(backbone_hidden)
                backbone_hidden = backbone_hidden.new_zeros(1)

        if self.on_device_sampling_config is None:
            if backbone_hidden is not None:
                return logits, backbone_hidden
            return logits

        if self._sharded_greedy and logit_mask is None:
            sampled_tokens = sharded_greedy_argmax(
                logits, self.tp_group.device_group if self.world_size > 1 else None
            )
        else:
            if self._sharded_greedy and self.world_size > 1:
                logits = self.tp_group.all_gather(logits, dim=1)
            if self._sharded_greedy:
                logits = self._apply_logit_softcapping(logits)
            sampled_tokens = self.sampler(
                logits, sampling_params, logit_mask=logit_mask, tp_rank=rank
            )
        # Defensive upper-clamp: at long horizons (esp. --ignore-eos forcing decode
        # past EOS into degenerate/NaN logit rows) the distributed max-index kernel
        # can return the OOB sentinel `vocab_size` (262144), which the model runner
        # rejects ("Token IDs out of range") and crashes the engine. Clamping the id
        # into [0, vocab-1] keeps the engine alive; the degenerate tail token content
        # is meaningless anyway. No-op on valid ids.
        sampled_tokens = torch.clamp(sampled_tokens, max=self.config.vocab_size - 1)

        # Restore the full vocab width for logprobs / debug-logit consumers. When the
        # sharded sampler is active the lm_head left `logits` vocab-sharded, so gather
        # here rather than forcing gather_output=True upstream (Z.65). Matches
        # smollm3/model.py:953-958.
        gathered_logits = None
        if self._gather_logits:
            if self._sharded_sampler and self.tp_group is not None:
                gathered_logits = self.tp_group.all_gather(logits, dim=1)
            else:
                gathered_logits = logits

        if spec_decode_metadata is not None:
            from vllm_neuron.nn.rejection_sampler import rejection_sampler

            rejection_sampled_tokens = rejection_sampler(
                spec_decode_metadata,
                sampled_tokens,
                synthetic_conditional_rates=getattr(
                    self, "_synthetic_conditional_rates", None
                ),
            )
            if backbone_hidden is not None:
                # MTP spec-decode arity: (sampled, backbone_hidden,
                # gathered_logits). Mirrors eagle3's 3-tuple; the decorator
                # epilogue appends last_accepted_token -> 4-tuple.
                return rejection_sampled_tokens, backbone_hidden, gathered_logits
            return rejection_sampled_tokens

        if backbone_hidden is not None:
            return sampled_tokens, backbone_hidden, gathered_logits

        return sampled_tokens, gathered_logits

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig):
        config = Gemma4Config.from_configs(hf_config, neuron_config)
        return cls(config)

    # -- Eagle3 / DFlash Target Interface --

    def set_aux_hidden_state_layers(self, layers: tuple[int, ...]) -> None:
        """Capture the input of each layer in ``layers`` (pre-layer convention)."""
        if layers is None:
            return
        num_layers = len(self.model.layers)
        bad = [i for i in layers if not 0 <= i < num_layers]
        if bad:
            raise ValueError(
                f"The aux hidden-state layers {bad} are out of range "
                f"[0, {num_layers}). Set target layer ids that the target has."
            )
        self.model.aux_hidden_state_layers = list(layers)

    def get_eagle3_aux_hidden_state_layers(self) -> tuple[int, ...]:
        if self.model.aux_hidden_state_layers:
            return tuple(self.model.aux_hidden_state_layers)
        num_layers = len(self.model.layers)
        # Early/middle/late, the default of the speculators trainer.
        return (2, num_layers // 2, num_layers - 3)

    def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
        num_layers = len(self.model.layers)
        return (2, num_layers // 2, num_layers - 3)

    def _extra_weight_mappings(self) -> dict[str, str | list[str]]:
        """Return the mappings of parameters outside the text decoder.

        The text decoder has none. A composite model (an audio LLM with this
        decoder) adds its encoder parameters here, so that one pipelined load
        reads every parameter.
        """
        return {}

    # -- KV Cache Management --

    def get_kv_spec(self):
        """Return per-layer KV cache specifications.

        Gemma4 has heterogeneous layers with different head_dim and KV heads:
        - SWA: head_dim=256, 31B: 16 KV heads (2 per rank at TP=8), window 1024;
          E4B: 2 KV heads, window 512
        - Global: head_dim=512, 31B: 4 KV heads (1 per rank at TP=8); E4B: 2
        KV-shared layers (E-variants) have no entry: they read the cache of
        their source layer.
        """
        layers = []
        for i, layer in enumerate(self.model.layers):
            # KV-shared layers (E-variants) read their source layer's cache and
            # get no cache of their own.
            if layer.self_attn.is_kv_shared:
                continue
            layer_name = f"layers.{i}.self_attn"
            layers.append(
                LayerSpec(
                    name=layer_name,
                    num_kv_heads=layer.self_attn.num_key_value_heads_per_rank,
                    head_size=layer.self_attn.head_dim,
                    dtype=layer.self_attn.dtype,
                    sliding_window_size=layer.self_attn.sliding_window,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor, torch.Tensor]]):
        # Set by the runner when it binds a canonical layout per pooled buffer.
        kv_cache_block_sizes = getattr(self, "kv_cache_block_sizes", {})
        for i, layer in enumerate(self.model.layers):
            # A KV-shared layer binds its source layer's cache (views only).
            layer_name = layer.self_attn.attn_layer_name
            if layer_name not in kv_caches:
                raise Exception(f"KV cache for layer {layer_name} not initialized")
            layer.self_attn.kv_block_size = kv_cache_block_sizes.get(layer_name)
            layer.self_attn.k_cache = kv_caches[layer_name][0]
            layer.self_attn.v_cache = kv_caches[layer_name][1]
            if layer.self_attn._packed_k:
                # The packed-K pair read uses the row kernel, whose trace shim
                # must exist before graph capture (one per row width).
                from vllm_neuron.functional import recurrent_state as _rs

                _w = layer.self_attn._k_cache_buf.shape[-1]
                if _rs._can_use_row_kernel(layer.self_attn._k_cache_buf, _w):
                    _rs._READ_SHIMS.setdefault(_w, _rs._build_row_shim(_w, read=True))
                    _rs._WRITE_SHIMS.setdefault(_w, _rs._build_row_shim(_w))
                    prewarm_packed_k_rmw(_w)

    # -- Weight Loading --

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Load weights from checkpoint.

        A multimodal checkpoint (Gemma4ForConditionalGeneration) prefixes the
        text keys with 'model.language_model.'. A text-only checkpoint
        (Gemma4ForCausalLM) prefixes them with 'model.'. The loader detects the
        prefix from the checkpoint keys.
        Key transformations:
          - Strip the checkpoint prefix
          - Fuse Q/K/V into QKV (with KV replication for global layers)
          - Copy K weights to V for global layers (attention_k_eq_v)
          - Load QK norm weights (q_norm -> q_norm, k_norm -> k_norm)
          - Load layer_scalar per layer
          - Tied embeddings: lm_head from embed_tokens
        """
        tp_rank = self.rank
        tp_size = self.world_size

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        ckpt_prefix = self._detect_checkpoint_prefix(checkpoint)

        mappings = dict()
        for layer_id in range(len(self.model.layers)):
            prefix = f"{ckpt_prefix}layers.{layer_id}"
            target_prefix = f"model.layers.{layer_id}"

            is_kv_shared = self.config.is_kv_shared_layer(layer_id)
            if is_kv_shared:
                # Q only. The checkpoint still ships k_proj / v_proj / k_norm
                # for KV-shared layers; HF drops them on load, and so do we.
                mappings[f"{target_prefix}.self_attn.q_proj_weight"] = (
                    f"{prefix}.self_attn.q_proj.weight"
                )
            else:
                # Fused QKV weights
                qkv_sources = [
                    f"{prefix}.self_attn.q_proj.weight",
                    f"{prefix}.self_attn.k_proj.weight",
                ]
                # For global layers with k_eq_v, v_proj is absent from checkpoint.
                # We duplicate k_proj as v_proj.
                is_global = self.config.is_global_layer(layer_id)
                if is_global and self.config.attention_k_eq_v:
                    qkv_sources.append(f"{prefix}.self_attn.k_proj.weight")
                else:
                    qkv_sources.append(f"{prefix}.self_attn.v_proj.weight")
                mappings[f"{target_prefix}.self_attn.qkv_proj_weight"] = qkv_sources
            mappings[f"{target_prefix}.self_attn.o_proj_weight"] = (
                f"{prefix}.self_attn.o_proj.weight"
            )

            # QK norm weights
            mappings[f"{target_prefix}.self_attn.q_norm.weight"] = (
                f"{prefix}.self_attn.q_norm.weight"
            )
            if not is_kv_shared:
                mappings[f"{target_prefix}.self_attn.k_norm.weight"] = (
                    f"{prefix}.self_attn.k_norm.weight"
                )

            # E-variant PLE residual weights
            if self.config.has_per_layer_inputs:
                for name in ("per_layer_input_gate", "per_layer_projection"):
                    mappings[f"{target_prefix}.{name}_weight"] = (
                        f"{prefix}.{name}.weight"
                    )
                mappings[f"{target_prefix}.post_per_layer_input_norm.weight"] = (
                    f"{prefix}.post_per_layer_input_norm.weight"
                )

            # 4 norm weights per layer
            mappings[f"{target_prefix}.input_layernorm.weight"] = (
                f"{prefix}.input_layernorm.weight"
            )
            mappings[f"{target_prefix}.post_attention_layernorm.weight"] = (
                f"{prefix}.post_attention_layernorm.weight"
            )
            mappings[f"{target_prefix}.pre_feedforward_layernorm.weight"] = (
                f"{prefix}.pre_feedforward_layernorm.weight"
            )
            mappings[f"{target_prefix}.post_feedforward_layernorm.weight"] = (
                f"{prefix}.post_feedforward_layernorm.weight"
            )

            # MLP weights
            mappings[f"{target_prefix}.mlp.gate_proj_weight"] = (
                f"{prefix}.mlp.gate_proj.weight"
            )
            mappings[f"{target_prefix}.mlp.up_proj_weight"] = (
                f"{prefix}.mlp.up_proj.weight"
            )
            mappings[f"{target_prefix}.mlp.down_proj_weight"] = (
                f"{prefix}.mlp.down_proj.weight"
            )

            # layer_scalar
            mappings[f"{target_prefix}.layer_scalar"] = f"{prefix}.layer_scalar"

            # MoE block (26B-A4B)
            if self.config.enable_moe_block:
                for norm in (
                    "post_feedforward_layernorm_1",
                    "post_feedforward_layernorm_2",
                ):
                    mappings[f"{target_prefix}.{norm}.weight"] = (
                        f"{prefix}.{norm}.weight"
                    )
                moe = f"{target_prefix}.moe"
                mappings[f"{moe}.norm.weight"] = (
                    f"{prefix}.pre_feedforward_layernorm_2.weight"
                )
                mappings[f"{moe}.router_proj_weight"] = f"{prefix}.router.proj.weight"
                mappings[f"{moe}.router_scale"] = f"{prefix}.router.scale"
                mappings[f"{moe}.per_expert_scale"] = (
                    f"{prefix}.router.per_expert_scale"
                )
                mappings[f"{moe}.gate_up_proj_weight"] = (
                    f"{prefix}.experts.gate_up_proj"
                )
                mappings[f"{moe}.down_proj_weight"] = f"{prefix}.experts.down_proj"
                if MOE_FP8:
                    mappings[f"{moe}.gate_up_scale"] = f"{prefix}.experts.gate_up_proj"
                    mappings[f"{moe}.down_scale"] = f"{prefix}.experts.down_proj"

        # Embedding
        mappings["model.embed_tokens.weight"] = f"{ckpt_prefix}embed_tokens.weight"

        # E-variant per-layer input embedding table and its context projection
        if self.config.has_per_layer_inputs:
            mappings["model.embed_tokens_per_layer.weight"] = (
                f"{ckpt_prefix}embed_tokens_per_layer.weight"
            )
            mappings["model.per_layer_model_projection_weight"] = (
                f"{ckpt_prefix}per_layer_model_projection.weight"
            )
            mappings["model.per_layer_projection_norm.weight"] = (
                f"{ckpt_prefix}per_layer_projection_norm.weight"
            )

        # Final norm
        mappings["model.norm.weight"] = f"{ckpt_prefix}norm.weight"

        # Tied embeddings: lm_head from embed_tokens
        mappings["lm_head.weight"] = f"{ckpt_prefix}embed_tokens.weight"

        mappings.update(self._extra_weight_mappings())

        load_result = checkpoint.load_sharded_pipelined(
            tp_rank, tp_size, self, mappings, device
        )
        rank_sharded = load_result.state_dict

        # Convert to model dtype. The MoE router parameters stay in FP32.
        target_dtype = self.config.torch_dtype
        for name, tensor in rank_sharded.items():
            if name.endswith(self._fp32_param_suffixes):
                rank_sharded[name] = tensor.to(torch.float32)
            elif tensor.dtype == torch.float8_e4m3fn:
                continue  # FP8 expert weights (VLLM_NEURON_GEMMA4_MOE_FP8)
            elif tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)

        self._load_kv_cache_scales(checkpoint, device)

    @staticmethod
    def _detect_checkpoint_prefix(checkpoint: SafetensorsCheckpoint) -> str:
        """Return the key prefix of the text decoder in ``checkpoint``.

        The multimodal checkpoint stores the text decoder under
        ``model.language_model.``. The text-only checkpoint stores it under
        ``model.``. The embedding key identifies the layout. A checkpoint
        without either key keeps the multimodal prefix.
        """
        tensor_names = checkpoint.get_tensor_names()
        if "model.language_model.embed_tokens.weight" in tensor_names:
            return "model.language_model."
        if "model.embed_tokens.weight" in tensor_names:
            return "model."
        return "model.language_model."

    def _load_kv_cache_scales(
        self, checkpoint: SafetensorsCheckpoint, device: torch.device
    ):
        """Load KV cache quantization scales from checkpoint if provided."""
        from vllm_neuron.utils.dtype_utils import QUANTIZED_KV_CACHE_DTYPES
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
        ckpt_prefix = self._detect_checkpoint_prefix(checkpoint)

        for layer_id in range(len(self.model.layers)):
            attn = self.model.layers[layer_id].self_attn

            if vllm_config.cache_config.cache_dtype not in QUANTIZED_KV_CACHE_DTYPES:
                continue

            # A KV-shared layer reads its source layer's cache, so it uses the
            # source's scales (the loop reaches the source first).
            src_id = attn.kv_layer_idx
            for scale_name in ("k_scale", "v_scale"):
                key = f"{ckpt_prefix}layers.{src_id}.self_attn.{scale_name}"
                if key in checkpoint._tensor_name_to_file:
                    val = 1.0 / checkpoint._get_slice(key)[:].to(
                        dtype=torch.bfloat16, device=device
                    )
                else:
                    val = torch.ones(1, dtype=torch.bfloat16, device=device)
                setattr(attn, scale_name, val.reshape(1, 1))

            attn.k_scale_float = attn.k_scale.item()
            attn.v_scale_float = attn.v_scale.item()

    def load_weights_lite(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None
    ) -> None:
        """Lightweight weight loading for CPU compilation.

        Only loads KV cache scales so scale-derived constants are correctly
        embedded in compiled graphs.
        """
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        checkpoint._ensure_indexed()
        self._load_kv_cache_scales(checkpoint, device)
