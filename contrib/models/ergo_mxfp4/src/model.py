# SPDX-License-Identifier: Apache-2.0
"""
Ergo (``ErgoForCausalLM``) for the Neuron backend.

Reference: transformers 5.25.1 ``models/ergo/modular_ergo.py``. Architecture summary in
``config.py``. Supported parallelism: TP (attention heads, dense / shared MLP intermediate),
SP in prefill, and EP for the routed experts (EP degree == TP degree, whole experts per rank).

Reused from ``gemma3_base`` (this folder): the attention module (TP heads,
per-head QK-norm before RoPE, per-layer sliding window in prefill and decode, decode masks, the
deferred / coalesced KV write-back), the KV spec / bind, and the LM-head + sampler forward.

Ergo specifics handled here:
  * Interleaved RoPE (pairs (2i, 2i+1)). The Gemma3 kernels use half-split RoPE, so the Q/K rows of
    each head (and q_norm / k_norm) are permuted at load to [evens, odds]. Q.K is unchanged.
  * Global (full-attention) layers use NO position embedding: they get the identity table
    (cos = 1, sin = 0).
  * fp32 residual stream with learned sigmoid residual gates; four RMSNorms per layer.
  * relu2 (squared ReLU) MLPs with no gate (dense layer 0, shared expert, routed experts).
  * MoE: fp32 sigmoid router, top-k on (score + e_score_correction_bias), weights = renormalized
    unbiased scores x moe_routed_scaling_factor (rounded to bf16 like HF), a learned per-expert
    RMSNorm on each route's output BEFORE the weighted sum, plus a shared expert with its own
    output RMSNorm.

The per-expert output norm does not fit any fused nkilib MoE kernel. The MXFP4 release runs the routed experts with
the NKI MX kernels in ``kernels/mx_expert.py`` in the expert-group layout (``ERGO_MOE_EPG``, see the README); the
BF16 / torch paths below remain for small checkpoints and CPU tests.

ENV GATES (read at trace time):
  ERGO_MOE_DECODE   "auto" (default): gather the routed expert slices when T * top_k <= local
                    experts, else run every local expert ("dense"). "gather" / "dense" force one.
  ERGO_MOE_PREFILL  "dense" (default; every local expert on every token) or "gather".
"""

from __future__ import annotations

import logging
import os

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig
from vllm.distributed.parallel_state import get_tp_group

import vllm_neuron.nn as neuron_nn
from .gemma3_base.model import (
    Gemma3Attention,
    Gemma3ForCausalLM,
    Gemma3RMSNorm,
    _coalesce_kv_writes,
    _precompute_decode_attn_masks,
    _resolve_schedule_probe_layers,
)
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
    sharding_weight_loader,
)

from .config import ErgoConfig

logger = logging.getLogger(__name__)

_GATHER_CHUNK = 64


def envs_cpu_mode() -> bool:
    return os.environ.get("VLLM_NEURON_CPU_MODE", "0").lower() in ("1", "true")
_DBG: dict = {}


def _half_split_perm(head_dim: int) -> torch.Tensor:
    """Index that reorders an interleaved-RoPE head ([x0, x1, x2, x3, ...]) to [x0, x2, ..., x1, x3, ...]."""
    # Built on CPU explicitly: model construction runs under torch.device("meta").
    return torch.cat(
        [torch.arange(0, head_dim, 2, device="cpu"), torch.arange(1, head_dim, 2, device="cpu")]
    )


_FP8_MAX = 240.0  # trn2 float8_e4m3 finite range


def _fp8_enabled(kind: str) -> bool:
    """ERGO_FP8=<comma list> of {routed, shared, dense}. Weight-only FP8 e4m3, per-output-channel scale."""
    return kind in {t.strip() for t in os.environ.get("ERGO_FP8", "").split(",") if t.strip()}


def _fp8_quant(w: torch.Tensor, red_dim: int):
    """w (any float) -> (fp8 codes, fp32 scale with red_dim kept as size 1). dequant = q * scale."""
    wf = w.float()
    amax = wf.abs().amax(dim=red_dim, keepdim=True).clamp(min=1e-12)
    scale = amax / _FP8_MAX
    q = (wf / scale).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
    return q, scale


class _QuantLoader:
    """Wrap a loader: part='q' returns fp8 codes, part='s' the fp32 scale (reduce over red_dim).

    out_in=True: the base loader returns (in, out) [K, N]; store the transpose [N, K] (nn.Linear layout) with a
    per-output-row scale [1, N] (F.linear(x, W) lowers better than x @ W at decode).
    """

    def __init__(self, base: SafetensorsWeightLoader, red_dim: int, part: str, out_in: bool = False):
        self.base, self.red_dim, self.part, self.out_in = base, red_dim, part, out_in

    def loader(self) -> SafetensorsWeightLoader:
        def transform(slices, rank):
            w = self.base.load(slices, rank)
            q, sc = _fp8_quant(w, self.red_dim)
            if self.out_in:
                q = q.t().contiguous()
            return q if self.part == "q" else sc

        return SafetensorsWeightLoader(transform=transform)


def _RowScaleLoader(base):
    """[K, N] weight -> fp32 per-output-column scale pre-broadcast to [128, N] (nkilib ROW quantization)."""

    def transform(slices, rank):
        _, sc = _fp8_quant(base.load(slices, rank), 0)
        return sc.expand(128, sc.shape[1]).contiguous()

    return SafetensorsWeightLoader(transform=transform)


_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _mx_tables(device, dtype):
    """Byte -> (low, high) e2m1 value pair [256, 2], and E8M0 byte -> 2^(b-127) [256, 1], in ``dtype``.

    Every e2m1 value times a power of two in [2^-127, 2^127] is exact in bf16 (8-bit exponent), so the
    dequant is exact. Built from python floats (no meta tensors at trace time).
    """
    pair = [[_E2M1[b & 15], _E2M1[b >> 4]] for b in range(256)]
    sc = [[2.0 ** (b - 127)] if b < 255 else [0.0] for b in range(256)]
    return (
        torch.tensor(pair, dtype=torch.float32, device=device).to(dtype),
        torch.tensor(sc, dtype=torch.float32, device=device).to(dtype),
    )


def _mx_dequant(q: torch.Tensor, sc: torch.Tensor, dtype) -> torch.Tensor:
    impl = os.environ.get("ERGO_MX_DEQUANT", "arith")
    if impl == "table":
        return _mx_dequant_table(q, sc, dtype)
    if impl == "arith" or dtype != torch.bfloat16:
        return _mx_dequant_arith(q, sc, dtype)
    return _mx_dequant_bits(q, sc)


def _mx_dequant_bits(q: torch.Tensor, sc: torch.Tensor) -> torch.Tensor:
    """NOTE: exact on CPU but WRONG on trn2 (vllm-neuron 0.29 native lite; int16 -> bf16 view), so not the default.

    MXFP4 -> bf16 by building the bf16 bit pattern (few int ops, no float math, no gather).

    e2m1 nibble n = s|e(2)|m(1). Nonzero value = 2^(E-127) * (1.m) with E = 126 + e (e>=1, mantissa m)
    or E = 126, mantissa 0 (e=0, m=1 -> 0.5). The E8M0 block scale adds (sc - 127) to the exponent.
    bf16 bits = s<<15 | E'<<7 | m<<6. Exact while 1 <= E' <= 254 (always true for the release scales).
    """
    lead, half = q.shape[:-1], q.shape[-1]
    nb = sc.shape[-1]
    qi = q.to(torch.int32) & 255
    n = torch.stack([qi & 15, qi >> 4], dim=-1).reshape(*lead, nb, 32)
    e = (n >> 1) & 3
    mbit = n & 1
    is_sub = (e == 0).to(torch.int32)  # e == 0: value is 0 (m=0) or 0.5 (m=1)
    exp = 126 + e + (sc.to(torch.int32) & 255).unsqueeze(-1) - 127
    mant = mbit * (1 - is_sub)
    nz = ((n & 7) != 0).to(torch.int32)
    bits = ((n >> 3) << 15) | (((exp << 7) | (mant << 6)) * nz)
    bits = torch.where(bits >= 32768, bits - 65536, bits)  # to signed int16 range
    return bits.to(torch.int16).view(torch.bfloat16).reshape(*lead, half * 2)


def _mx_dequant_arith(q: torch.Tensor, sc: torch.Tensor, dtype) -> torch.Tensor:
    """Gather-free MXFP4 dequant: decode e2m1 bits arithmetically (int32 ops + exp2), E8M0 as exp2(b-127).

    e2m1 nibble n: sign = n>>3, e = (n>>1)&3, m = n&1; value = e==0 ? m*0.5 : 2^(e-1) * (1 + m/2).
    """
    lead, half = q.shape[:-1], q.shape[-1]
    qi = q.to(torch.int32) & 255
    n = torch.stack([qi & 15, qi >> 4], dim=-1).reshape(*lead, half * 2)
    sign = 1.0 - 2.0 * ((n >> 3) & 1).to(torch.float32)
    e = ((n >> 1) & 3).to(torch.float32)
    m = (n & 1).to(torch.float32)
    mag = torch.where(e == 0, m * 0.5, torch.exp2(e - 1.0) * (1.0 + 0.5 * m))
    scale = torch.exp2((sc.to(torch.int32) & 255).to(torch.float32) - 127.0)
    v = (sign * mag).reshape(*sc.shape, 32) * scale.unsqueeze(-1)
    return v.reshape(*lead, half * 2).to(dtype)


def _mx_dequant_table(q: torch.Tensor, sc: torch.Tensor, dtype) -> torch.Tensor:
    """MXFP4 (OCP MX, e2m1 codes, low nibble first, E8M0 scale per 32 along the last dim).

    q: uint8 [..., out, in/2]; sc: uint8 [..., out, in/32] -> dtype [..., out, in] (exact in bf16).
    Table lookups with int32 indices: no int64 / fp32 intermediates (device scratch).
    """
    pair_t, sc_t = _mx_tables(q.device, dtype)
    lead, half = q.shape[:-1], q.shape[-1]
    # "& 255": guards a backend that reads uint8 storage as signed int8 (bytes >= 128 -> negative index).
    v = F.embedding(q.reshape(-1, half).to(torch.int32) & 255, pair_t)  # [N, in/2, 2]
    s = F.embedding(sc.reshape(-1, sc.shape[-1]).to(torch.int32) & 255, sc_t)  # [N, in/32, 1]
    v = v.reshape(v.shape[0], sc.shape[-1], 32) * s
    return v.reshape(*lead, half * 2)


def _qmm(x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor | None) -> torch.Tensor:
    """x @ dequant(w). w fp8 codes + per-output-column scale, or plain bf16 w (scale None)."""
    if scale is None:
        return x @ w
    return (x @ w.to(x.dtype)) * scale.to(x.dtype)


def _relu2(x: torch.Tensor) -> torch.Tensor:
    r = F.relu(x)
    return r * r


# =============================================================================
# Section 1: RoPE (sliding layers: default theta; global layers: identity)
# =============================================================================


class ErgoRotaryEmbedding(nn.Module):
    """Returns ``{"sliding": (cos, sin), "global": (ones, zeros)}`` in the Gemma3 half-split layout."""

    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.head_dim = config.head_dim
        self.theta = float(config.rope_theta)

    def forward(self, position_ids, device, dtype):
        d = self.head_dim
        inv = 1.0 / (self.theta ** (torch.arange(0, d, 2, dtype=torch.float32, device=device) / d))
        freqs = position_ids.reshape(-1).to(torch.float32)[:, None] * inv[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos().to(dtype), emb.sin().to(dtype)
        return {
            "sliding": (cos, sin),
            "global": (torch.ones_like(cos), torch.zeros_like(sin)),
        }


# =============================================================================
# Section 2: Attention (Gemma3 module; fused Ergo wqkv with the RoPE row permutation)
# =============================================================================


def _ergo_qkv_loader(nh, nkv, hd, hidden, nh_rank, nkv_rank, num_kv_replicas):
    """``wqkv`` [ (nh + 2 nkv) * hd, H ] (out, in) -> this rank's [H, (nh_r + 2 nkv_r) * hd].

    Q and K rows of each head are reordered to the half-split RoPE layout.
    """
    def rows(t, head_lo, n_heads, base, permute):
        perm = _half_split_perm(hd)
        w = t[base + head_lo * hd : base + (head_lo + n_heads) * hd, :]
        if permute:
            w = w.reshape(n_heads, hd, hidden)[:, perm, :].reshape(n_heads * hd, hidden)
        return w

    def transform(slices, rank):
        (s,) = slices
        if tuple(s.get_shape()) != ((nh + 2 * nkv) * hd, hidden):
            raise ValueError(f"wqkv shape {list(s.get_shape())} != [{(nh + 2 * nkv) * hd}, {hidden}]")
        t = s[:]
        kv_rank = rank // num_kv_replicas
        q = rows(t, rank * nh_rank, nh_rank, 0, True)
        k = rows(t, kv_rank * nkv_rank, nkv_rank, nh * hd, True)
        v = rows(t, kv_rank * nkv_rank, nkv_rank, (nh + nkv) * hd, False)
        return torch.cat([q, k, v], dim=0).t().contiguous()

    return SafetensorsWeightLoader(transform=transform)


def _permuted_norm_loader(hd):
    return SafetensorsWeightLoader(transform=lambda slices, rank: slices[0][:][_half_split_perm(hd)])


class ErgoAttention(Gemma3Attention):
    """Gemma3 TP / SWA / QK-norm attention with Ergo's fused, RoPE-permuted wqkv.

    ERGO_FP8 contains "attn": decode uses weight-only FP8 copies of qkv / o_proj (per-output-column scale), via
    torch matmuls; prefill keeps the bf16 weights (kernel paths).
    """

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx=layer_idx)
        self.attn_fp8 = _fp8_enabled("attn")
        # ERGO_DECODE_QKV_OI=1 (default): decode-only bf16 copy of W_qkv in nn.Linear layout [I, H]
        # (x @ W lowered with 128x64 W-stationary tiles; F.linear streams W -> ~35 % faster qkv).
        self.qkv_oi = (not self.attn_fp8) and os.environ.get("ERGO_DECODE_QKV_OI", "0") == "1"
        if self.qkv_oi:
            qkv_shape = tuple(self.qkv_proj_weight.shape)
            # only the [I, H] copy is kept; prefill uses it through F.linear (qkv_proj_weight is a 0-size stub)
            del self.qkv_proj_weight
            # non-parameter 0-size stub (never loaded; prefill and decode use decode_qkv_weight)
            self.qkv_proj_weight = torch.empty(0, dtype=config.torch_dtype, device="cpu")
            self.decode_qkv_weight = nn.Parameter(torch.empty(qkv_shape[::-1], dtype=config.torch_dtype),
                                                  requires_grad=False)
            self.decode_qkv_scale = nn.Parameter(torch.ones(1, 1, dtype=torch.float32), requires_grad=False)
            base = self._qkv_loader()
            set_weight_loader(self.decode_qkv_weight,
                              SafetensorsWeightLoader(transform=lambda sl, r: base.load(sl, r).t().contiguous()))
            set_weight_loader(self.decode_qkv_scale, SafetensorsWeightLoader(transform=lambda sl, r: torch.ones(1, 1)))
        if self.attn_fp8:
            # ROW FP8 (per-output-channel) for the nkilib qkv_tkg / output_projection_tkg kernels (decode only).
            qkv_shape = tuple(self.qkv_proj_weight.shape)  # [H, I_qkv]
            o_shape = tuple(self.o_proj_weight.shape)  # [N*D, H]
            self.decode_o_row = os.environ.get("ERGO_ATTN_FP8_O", "1") == "1"
            self.decode_qkv_row = os.environ.get("ERGO_ATTN_FP8_QKV", "1") == "1"
            self.decode_qkv_weight = nn.Parameter(torch.empty(qkv_shape, dtype=torch.float8_e4m3fn), requires_grad=False)
            self.decode_qkv_scale = nn.Parameter(torch.empty(128, qkv_shape[1], dtype=torch.float32), requires_grad=False)
            self.decode_o_weight = nn.Parameter(torch.empty(o_shape, dtype=torch.float8_e4m3fn), requires_grad=False)
            self.decode_o_scale = nn.Parameter(torch.empty(128, o_shape[1], dtype=torch.float32), requires_grad=False)
            ql = self._qkv_loader()
            ol = self._o_loader()
            set_weight_loader(self.decode_qkv_weight, _QuantLoader(ql, 0, "q").loader())
            set_weight_loader(self.decode_qkv_scale, _RowScaleLoader(ql))
            set_weight_loader(self.decode_o_weight, _QuantLoader(ol, 0, "q").loader())
            set_weight_loader(self.decode_o_scale, _RowScaleLoader(ol))
            # Drop the bf16 qkv / o_proj weights (prefill uses the FP8 copies via torch dequant): saves ~2.5 GiB/rank.
            self.fp8_only = self.decode_qkv_row and self.decode_o_row and os.environ.get("ERGO_ATTN_FP8_ONLY", "1") == "1"
            if self.fp8_only:
                del self.qkv_proj_weight
                self.qkv_proj_weight = torch.empty(0, dtype=config.torch_dtype, device="cpu")
                del self.o_proj_weight
                self.o_proj_weight = torch.empty(0, dtype=config.torch_dtype, device="cpu")

    def _qkv_loader(self):
        return _ergo_qkv_loader(
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.hidden_size,
            self.num_attention_heads_per_rank,
            self.num_key_value_heads_per_rank,
            self.num_kv_replicas,
        )

    def _o_loader(self):
        return sharding_weight_loader(
            shard_dim=0,
            shard_size=self.num_attention_heads * self.head_dim // self.world_size,
            num_shards=self.world_size,
            is_storage_transposed=True,
        )

    def _setup_weight_loaders(self):
        set_weight_loader(self.qkv_proj_weight, self._qkv_loader())
        set_weight_loader(self.o_proj_weight, self._o_loader())
        set_weight_loader(self.q_norm.weight, _permuted_norm_loader(self.head_dim))
        set_weight_loader(self.k_norm.weight, _permuted_norm_loader(self.head_dim))

    def forward_decode(self, hidden_states, positions, position_embeddings, attn_mask, attn_metadata, kv_writeback=None):
        if self.attn_fp8 or self.qkv_oi:
            return self._forward_decode_torch_baseline(
                hidden_states, positions, position_embeddings, attn_mask, attn_metadata, kv_writeback=kv_writeback
            )
        if os.environ.get("ERGO_DECODE_ATTN", "auto") == "torch":
            return self._forward_decode_torch_baseline(
                hidden_states, positions, position_embeddings, attn_mask, attn_metadata, kv_writeback=kv_writeback
            )
        return super().forward_decode(
            hidden_states, positions, position_embeddings, attn_mask, attn_metadata, kv_writeback=kv_writeback
        )


# =============================================================================
# Section 3: relu2 MLPs (dense layer 0, shared expert), TP on the intermediate size
# =============================================================================


def _rows_loader(shard, n, transpose):
    """2D weight: take rows [r*shard, (r+1)*shard) (dim 0), optionally transpose."""

    def transform(slices, rank):
        w = slices[0][(rank % n) * shard : (rank % n + 1) * shard, :]
        return w.t() if transpose else w

    return SafetensorsWeightLoader(transform=transform)


def _cols_loader(shard, n, transpose):
    """2D weight: take columns [r*shard, (r+1)*shard) (dim 1), optionally transpose."""

    def transform(slices, rank):
        w = slices[0][:, (rank % n) * shard : (rank % n + 1) * shard]
        return w.t() if transpose else w

    return SafetensorsWeightLoader(transform=transform)


class ErgoDenseMLP(nn.Module):
    """down(relu2(up(x))). Weights kept as [H, I_tp] and [I_tp, H]. Returns the TP-partial sum.

    fp8=True: weight-only FP8 codes + per-output-column fp32 scales ([1, I_tp] and [1, H]).
    """

    def __init__(self, hidden: int, inter: int, dtype, world: int, up_stored_out_in: bool, fp8: bool = False):
        super().__init__()
        if inter % world:
            raise ValueError(f"MLP intermediate {inter} not divisible by TP {world}")
        it = inter // world
        self.fp8 = fp8
        self.oi = fp8 and os.environ.get("ERGO_LINEAR_OI", "0") == "1"
        wdt = torch.float8_e4m3fn if fp8 else dtype
        if self.oi:  # nn.Linear layout [out, in]
            self.up_w = nn.Parameter(torch.empty(it, hidden, dtype=wdt), requires_grad=False)
            self.down_w = nn.Parameter(torch.empty(hidden, it, dtype=wdt), requires_grad=False)
        else:
            self.up_w = nn.Parameter(torch.empty(hidden, it, dtype=wdt), requires_grad=False)
            self.down_w = nn.Parameter(torch.empty(it, hidden, dtype=wdt), requires_grad=False)
        if up_stored_out_in:
            # nn.Linear layout: up [I, H], down [H, I]
            up_l = _rows_loader(it, world, transpose=True)
            dn_l = _cols_loader(it, world, transpose=True)
        else:
            # (in, out) layout: up [H, I], down [I, H]
            up_l = _cols_loader(it, world, transpose=False)
            dn_l = _rows_loader(it, world, transpose=False)
        if fp8:
            self.up_s = nn.Parameter(torch.empty(1, it, dtype=torch.float32), requires_grad=False)
            self.down_s = nn.Parameter(torch.empty(1, hidden, dtype=torch.float32), requires_grad=False)
            set_weight_loader(self.up_w, _QuantLoader(up_l, 0, "q", self.oi).loader())
            set_weight_loader(self.up_s, _QuantLoader(up_l, 0, "s", self.oi).loader())
            set_weight_loader(self.down_w, _QuantLoader(dn_l, 0, "q", self.oi).loader())
            set_weight_loader(self.down_s, _QuantLoader(dn_l, 0, "s", self.oi).loader())
        else:
            self.up_s = self.down_s = None
            set_weight_loader(self.up_w, up_l)
            set_weight_loader(self.down_w, dn_l)

    def partial(self, x: torch.Tensor) -> torch.Tensor:
        if self.oi:
            h = _relu2(F.linear(x, self.up_w.to(x.dtype)) * self.up_s.to(x.dtype))
            return F.linear(h, self.down_w.to(h.dtype)) * self.down_s.to(h.dtype)
        return _qmm(_relu2(_qmm(x, self.up_w, self.up_s)), self.down_w, self.down_s)


# =============================================================================
# Section 4: MoE (sigmoid + bias router, relu2 experts with per-expert output norm, shared expert)
# =============================================================================


def _expert_slice_loader(lo: int, n: int):
    """[E, ...] -> experts [lo, lo + n)."""
    return SafetensorsWeightLoader(transform=lambda slices, rank: slices[0][lo : lo + n])


def get_neuron_ep_degree_tp() -> int:
    from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_tp_group

    return get_neuron_ep_tp_group().world_size


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


class ErgoMoE(nn.Module):
    """>>> PARALLELISM <<<
    - Attention TP group = MoE group. EP (``--enable-expert-parallel``) puts experts
      [k*E_L, (k+1)*E_L) on rank k with full I; without EP the model must run at TP=1.
    - Shared expert: TP on its intermediate size.
    - Decode: every rank has all tokens -> local partials -> one all-reduce.
    - Prefill: SP shard -> all-gather -> local partials -> one reduce-scatter.
    """

    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        from vllm.config import get_current_vllm_config

        pc = get_current_vllm_config().parallel_config
        ep = bool(pc.enable_expert_parallel)
        if self.world_size > 1 and not ep:
            raise NotImplementedError(
                "Ergo on Neuron needs --enable-expert-parallel at TP > 1 (the per-expert output RMSNorm "
                "needs whole experts per rank)."
            )
        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_degree, get_neuron_ep_rank

        self.ep_degree = get_neuron_ep_degree() if ep else 1
        _epg_env = int(os.environ.get("ERGO_MOE_EPG", "1"))
        if ep and self.ep_degree != self.world_size and not (_epg_env > 1 and self.ep_degree == _epg_env):
            raise NotImplementedError(
                f"Ergo on Neuron needs EP degree == TP degree (got EP {self.ep_degree}, TP {self.world_size})"
            )
        self.dtype = config.torch_dtype
        self.hidden = config.hidden_size
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.scale = float(config.moe_routed_scaling_factor)
        self.eps = config.rms_norm_eps
        if self.num_experts % self.ep_degree:
            raise ValueError(f"num_experts {self.num_experts} not divisible by EP {self.ep_degree}")
        # ERGO_MOE_ISHARD=1: every rank holds all experts, each sharded on I (TP) -> balanced work; the per-expert
        # output norm then needs the per-slot partial sums all-reduced (done once with the shared-expert partial).
        self.ishard = os.environ.get("ERGO_MOE_ISHARD", "1") == "1" and self.world_size > 1 and bool(getattr(config, "experts_mxfp4", False))
        # ERGO_MOE_EPG=<G> (with ishard): G expert groups; group g = rank // (TP/G) holds experts
        # [g*E/G, (g+1)*E/G), each sliced on I over the TP/G ranks of the group (EP x I-TP hybrid, for large TP).
        self.epg = int(os.environ.get("ERGO_MOE_EPG", "1")) if self.ishard else 1
        if self.epg > 1 and not getattr(ErgoMoE, "_epg_logged", False):
            ErgoMoE._epg_logged = True
            logger.info("[ergo] EPG=%d, EP degree=%d, grouped prefill=%s, H-split combine=%s", self.epg, self.ep_degree,
                        os.environ.get("ERGO_EPG_GROUPED", "1") == "1" and self.ep_degree == self.epg,
                        os.environ.get("ERGO_EPG_HSPLIT", "1") == "1")
        if self.ishard:
            if self.world_size % self.epg or self.num_experts % self.epg:
                raise ValueError(f"ERGO_MOE_EPG={self.epg} must divide TP {self.world_size} and E {self.num_experts}")
            self.ep_degree = 1
        self.num_local = self.num_experts // self.ep_degree
        self.ep_rank = get_neuron_ep_rank() if self.ep_degree > 1 else 0
        self.tp_rank = self.tp_group.rank_in_group
        H, I = config.hidden_size, config.moe_intermediate_size

        self.router_weight = nn.Parameter(torch.empty(self.num_experts, H, dtype=torch.float32))
        self.router_bias = nn.Parameter(torch.empty(self.num_experts, dtype=torch.float32))
        self.mx = bool(getattr(config, "experts_mxfp4", False))
        self.fp8 = _fp8_enabled("routed") and not self.mx
        lo = self.ep_rank * self.num_local
        E = self.num_experts
        set_weight_loader(
            self.router_weight, SafetensorsWeightLoader(transform=lambda s, r: s[0][:, :E].t().contiguous())
        )
        set_weight_loader(self.router_bias, SafetensorsWeightLoader(transform=lambda s, r: s[0][:E]))
        self.expert_norm = nn.Parameter(torch.empty(self.num_local, H, dtype=torch.float32))
        set_weight_loader(self.expert_norm, _expert_slice_loader(lo, self.num_local))  # ishard: lo=0, all E
        if self.mx:
            # Native MXFP4 release layout (out, in) packed along in: up [E, I, H/2] + [E, I, H/32],
            # down [E, H, I/2] + [E, H, I/32]. Dequantized per use (no MX hardware on trn2).
            u8 = torch.uint8
            # ERGO_MX_KERNEL=1 (default): NKI kernel (kernels/mx_expert.py) on the kernel layout from repack_mx:
            # up [E, H, I/2] + [E, H/32, I]; down [E, I, H/2] + [E, I/32, H]. Same bytes as the release layout.
            self.mx_kernel = os.environ.get("ERGO_MX_KERNEL", "1") == "1"
            # ERGO_MX_KERNEL_FN: mx_expert_mlp_v3 (default; GpSimd TensorDequantize on x8 records) or
            # mx_expert_mlp_v2 / mx_expert_mlp (Vector-engine decode on the repack_mx layout).
            self.mx_fn = os.environ.get("ERGO_MX_KERNEL_FN", "mx_expert_mlp_v3")
            if self.mx_kernel and self.mx_fn == "mx_expert_mlp_v3" and self.ishard:
                from .kernels.mx_expert import X8_ROW, repack_x8

                itp = self.world_size // self.epg
                Is = I // itp
                if Is % 1024:
                    raise ValueError(f"ERGO_MOE_ISHARD needs I/(TP/EPG) % 1024 == 0 (I={I}, TP={self.world_size}, EPG={self.epg})")
                self.grp = self.tp_rank // itp
                self.e_lo = self.grp * (E // self.epg)
                El = E // self.epg
                self.num_group = El
                a0 = (self.tp_rank % itp) * Is
                e_lo = self.e_lo
                self.up = nn.Parameter(torch.empty(El, H // 8, (Is // 512) * X8_ROW, dtype=u8), requires_grad=False)
                self.up_sc = nn.Parameter(torch.empty(El, 1, Is, dtype=torch.float32), requires_grad=False)
                # ERGO_DOWN_FP8=1: down weights as float8_e5m2 rows [El, Is, H] + one power-of-two scale per expert
                # (exact for the release), so the decode kernel can gather only the rows ReLU^2 leaves nonzero
                # (mx_moe_pairs_gd_hs_f32). +~3 GiB/rank of HBM (fewer KV blocks): a latency / low-concurrency mode.
                self.down_fp8 = os.environ.get("ERGO_DOWN_FP8", "0") == "1"
                if self.down_fp8:
                    self.down = nn.Parameter(torch.empty(El, Is, H, dtype=torch.float8_e5m2), requires_grad=False)
                else:
                    self.down = nn.Parameter(torch.empty(El, Is // 8, (H // 512) * X8_ROW, dtype=u8),
                                             requires_grad=False)
                self.down_sc = nn.Parameter(torch.empty(El, 1, H, dtype=torch.float32), requires_grad=False)

                def _rp_is(which, proj):
                    def transform(slices, rank):
                        q, sc = slices
                        es = slice(e_lo, e_lo + El)
                        if proj == "up":  # [E, I, H/2], [E, I, H/32] -> rows a0..a0+Is
                            q, sc = q[es, a0 : a0 + Is, :], sc[es, a0 : a0 + Is, :]
                        else:  # [E, H, I/2], [E, H, I/32] -> cols
                            q = q[es, :, a0 // 2 : (a0 + Is) // 2]
                            sc = sc[es, :, a0 // 32 : (a0 + Is) // 32]
                        if proj == "down" and self.down_fp8:
                            from .kernels.mx_expert import repack_down_fp8

                            w8, fac = repack_down_fp8(q.contiguous(), sc.contiguous())
                            return w8 if which == "q" else fac
                        rec, fac = repack_x8(q.contiguous(), sc.contiguous())
                        return rec if which == "q" else fac

                    return SafetensorsWeightLoader(transform=transform)

                set_weight_loader(self.up, _rp_is("q", "up"))
                set_weight_loader(self.up_sc, _rp_is("s", "up"))
                set_weight_loader(self.down, _rp_is("q", "down"))
                set_weight_loader(self.down_sc, _rp_is("s", "down"))
            elif self.mx_kernel and self.mx_fn == "mx_expert_mlp_v3":
                from .kernels.mx_expert import X8_ROW, repack_x8

                self.up = nn.Parameter(torch.empty(self.num_local, H // 8, (I // 512) * X8_ROW, dtype=u8), requires_grad=False)
                self.up_sc = nn.Parameter(torch.empty(self.num_local, 1, I, dtype=torch.float32), requires_grad=False)
                self.down = nn.Parameter(torch.empty(self.num_local, I // 8, (H // 512) * X8_ROW, dtype=u8), requires_grad=False)
                self.down_sc = nn.Parameter(torch.empty(self.num_local, 1, H, dtype=torch.float32), requires_grad=False)

                def _rp(which):
                    def transform(slices, rank):
                        q, sc = slices
                        rec, fac = repack_x8(q[lo : lo + self.num_local], sc[lo : lo + self.num_local])
                        return rec if which == "q" else fac

                    return SafetensorsWeightLoader(transform=transform)

                set_weight_loader(self.up, _rp("q"))
                set_weight_loader(self.up_sc, _rp("s"))
                set_weight_loader(self.down, _rp("q"))
                set_weight_loader(self.down_sc, _rp("s"))
            elif self.mx_kernel:
                from .kernels.mx_expert import repack_mx

                self.up = nn.Parameter(torch.empty(self.num_local, H, I // 2, dtype=u8), requires_grad=False)
                self.up_sc = nn.Parameter(torch.empty(self.num_local, H // 32, I, dtype=u8), requires_grad=False)
                self.down = nn.Parameter(torch.empty(self.num_local, I, H // 2, dtype=u8), requires_grad=False)
                self.down_sc = nn.Parameter(torch.empty(self.num_local, I // 32, H, dtype=u8), requires_grad=False)

                def _rp(which):
                    def transform(slices, rank):
                        q, sc = slices
                        q = q[lo : lo + self.num_local]
                        sc = sc[lo : lo + self.num_local]
                        kq, ks = repack_mx(q, sc)
                        return kq if which == "q" else ks

                    return SafetensorsWeightLoader(transform=transform)

                set_weight_loader(self.up, _rp("q"))
                set_weight_loader(self.up_sc, _rp("s"))
                set_weight_loader(self.down, _rp("q"))
                set_weight_loader(self.down_sc, _rp("s"))
            else:
                self.up = nn.Parameter(torch.empty(self.num_local, I, H // 2, dtype=u8), requires_grad=False)
                self.up_sc = nn.Parameter(torch.empty(self.num_local, I, H // 32, dtype=u8), requires_grad=False)
                self.down = nn.Parameter(torch.empty(self.num_local, H, I // 2, dtype=u8), requires_grad=False)
                self.down_sc = nn.Parameter(torch.empty(self.num_local, H, I // 32, dtype=u8), requires_grad=False)
                for p in (self.up, self.up_sc, self.down, self.down_sc):
                    set_weight_loader(p, _expert_slice_loader(lo, self.num_local))
            self.up_s = self.down_s = None
        else:
            wdt = torch.float8_e4m3fn if self.fp8 else self.dtype
            self.up = nn.Parameter(torch.empty(self.num_local, H, I, dtype=wdt), requires_grad=False)
            self.down = nn.Parameter(torch.empty(self.num_local, I, H, dtype=wdt), requires_grad=False)
        if self.mx:
            pass
        elif self.fp8:
            # per (expert, output column) scales: up [E_L, 1, I], down [E_L, 1, H]
            self.up_s = nn.Parameter(torch.empty(self.num_local, 1, I, dtype=torch.float32), requires_grad=False)
            self.down_s = nn.Parameter(torch.empty(self.num_local, 1, H, dtype=torch.float32), requires_grad=False)
            base = _expert_slice_loader(lo, self.num_local)
            set_weight_loader(self.up, _QuantLoader(base, 1, "q").loader())
            set_weight_loader(self.up_s, _QuantLoader(base, 1, "s").loader())
            set_weight_loader(self.down, _QuantLoader(base, 1, "q").loader())
            set_weight_loader(self.down_s, _QuantLoader(base, 1, "s").loader())
        else:
            self.up_s = self.down_s = None
            for p in (self.up, self.down):
                set_weight_loader(p, _expert_slice_loader(lo, self.num_local))

        self.shared = ErgoDenseMLP(
            H, config.shared_intermediate_size, self.dtype, self.world_size, False, fp8=_fp8_enabled("shared")
        )
        self.shared_norm = nn.Parameter(torch.empty(H, dtype=torch.float32))

    def _ep_lo(self, device) -> torch.Tensor:
        if self.ep_degree == 1:
            return torch.zeros((), dtype=torch.long, device=device)
        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_group

        return get_neuron_ep_group().rank_in_group_tensor.to(torch.long).reshape(()) * self.num_local

    def _route(self, x: torch.Tensor):
        """HF ErgoTopkRouter. Returns weights fp32 (bf16-rounded) [T, k] and global ids [T, k]."""
        logits = x.float() @ self.router_weight.float().t()
        scores = logits.sigmoid()
        topi = torch.topk(scores + self.router_bias.float(), self.top_k, dim=-1).indices
        topv = scores.gather(1, topi)
        topv = topv / (topv.sum(-1, keepdim=True) + 1e-20) * self.scale
        return topv.to(self.dtype).float(), topi

    def _routed_gather(self, x, topv, topi):
        """Read only the T * top_k routed expert slices. Non-local routes get weight 0."""
        T = x.shape[0]
        lo = self._ep_lo(x.device)
        local = topi - lo
        mine = (local >= 0) & (local < self.num_local)
        w = torch.where(mine, topv, torch.zeros_like(topv))
        idx = torch.where(mine, local, torch.zeros_like(local)).reshape(-1)
        n = T * self.top_k
        xr = x.unsqueeze(1).expand(T, self.top_k, self.hidden).reshape(n, 1, self.hidden)
        ys = []
        for c0 in range(0, n, _GATHER_CHUNK):
            c1 = min(c0 + _GATHER_CHUNK, n)
            ic = idx[c0:c1]
            if self.mx:
                wu = _mx_dequant(self.up.index_select(0, ic), self.up_sc.index_select(0, ic), self.dtype)
                h = _relu2(torch.bmm(xr[c0:c1], wu.transpose(1, 2)))
                wd = _mx_dequant(self.down.index_select(0, ic), self.down_sc.index_select(0, ic), self.dtype)
                ys.append(torch.bmm(h, wd.transpose(1, 2)))
                continue
            wu = self.up.index_select(0, ic).to(self.dtype)
            hu = torch.bmm(xr[c0:c1], wu)
            if self.up_s is not None:
                hu = hu * self.up_s.index_select(0, ic).to(self.dtype)
            h = _relu2(hu)
            yd = torch.bmm(h, self.down.index_select(0, ic).to(self.dtype))
            if self.down_s is not None:
                yd = yd * self.down_s.index_select(0, ic).to(self.dtype)
            ys.append(yd)
        y = (torch.cat(ys, 0) if len(ys) > 1 else ys[0]).reshape(T, self.top_k, self.hidden)
        g = self.expert_norm.index_select(0, idx).reshape(T, self.top_k, self.hidden)
        yn = (_rms(y, self.eps) * g).to(self.dtype)
        # where, not multiply: an unrouted slot can be inf/NaN (bf16 overflow), and NaN * 0 = NaN.
        contrib = torch.where((w > 0).unsqueeze(-1), yn.float() * w.unsqueeze(-1), torch.zeros_like(yn, dtype=torch.float32))
        return contrib.sum(1)

    def _routed_dense(self, x, topv, topi):
        """Every local expert on every token, weighted by the (local) affinity."""
        T = x.shape[0]
        aff = torch.zeros(T, self.num_experts, dtype=torch.float32, device=x.device).scatter(1, topi, topv)
        if self.ep_degree > 1:
            cols = torch.arange(self.num_local, device=x.device, dtype=torch.long) + self._ep_lo(x.device)
            aff = aff.index_select(1, cols)
        if self.mx and self.mx_kernel:
            if self.mx_fn == "mx_expert_mlp_v3" and T <= 128 and os.environ.get("ERGO_MX_MOE_V4", "1") == "1":
                return self._routed_mx_moe_v4(x, aff)
            return self._routed_mx_kernel(x, aff)
        if self.mx:
            # One local expert at a time: only one expert is dequantized in device scratch.
            acc = torch.zeros(T, self.hidden, dtype=torch.float32, device=x.device)
            for e in range(self.num_local):
                wu = _mx_dequant(self.up[e], self.up_sc[e], self.dtype)  # [I, H]
                h = _relu2(x @ wu.t())
                wd = _mx_dequant(self.down[e], self.down_sc[e], self.dtype)  # [H, I]
                y = h @ wd.t()
                yn = (_rms(y, self.eps) * self.expert_norm[e]).to(self.dtype)
                ae = aff[:, e : e + 1]
                acc = acc + torch.where(ae > 0, yn.float() * ae, torch.zeros_like(yn, dtype=torch.float32))
            return acc
        hu = torch.einsum("th,ehi->eti", x, self.up.to(self.dtype))
        if self.up_s is not None:
            hu = hu * self.up_s.to(self.dtype)
        h = _relu2(hu)
        y = torch.einsum("eti,eih->eth", h, self.down.to(self.dtype))
        if self.down_s is not None:
            y = y * self.down_s.to(self.dtype)
        yn = (_rms(y, self.eps) * self.expert_norm.unsqueeze(1)).to(self.dtype)
        a_t = aff.t().unsqueeze(-1)
        return torch.where(a_t > 0, yn.float() * a_t, torch.zeros_like(yn, dtype=torch.float32)).sum(0)

    def _forward_epg(self, x, xb, aff, mask, rows, is_decode):
        """EP-group x I-TP MX experts. Global compact slots (routed experts, ascending id) are shared by all ranks;
        a rank computes the slots whose expert is in its group (others stay zero), so the single all-reduce
        sums the I-partials within a group and the zeros of other groups."""
        from .kernels import mx_expert as _mxk

        T = x.shape[0]
        E = self.num_experts
        El = self.num_group
        dev = x.device
        # global slot order: routed experts first (stable, ascending id)
        order = torch.argsort((~mask).to(torch.int32), stable=True).to(torch.int32)  # [E]
        n = mask.to(torch.int32).sum()
        # local view: the slots (global positions) of the routed experts that this group owns
        lid = order - self.e_lo  # local expert id per global slot
        mine = (lid >= 0) & (lid < El) & (torch.arange(E, device=dev, dtype=torch.int32) < n)
        # local compact list: (local expert id, global slot) for mine, mine first
        lorder = torch.argsort((~mine).to(torch.int32), stable=True).to(torch.int32)[:El]  # global slot positions
        lmask = mine.index_select(0, lorder.to(torch.long))  # [El]
        lexp = torch.where(lmask, lid.index_select(0, lorder.to(torch.long)), torch.zeros_like(lorder))
        nl_ = lmask.to(torch.int32).sum()
        if envs_cpu_mode():
            nprog = 2
        else:
            from vllm_neuron.utils.hardware_config import get_logical_nc_config

            nprog = get_logical_nc_config()
        eh = (El + nprog - 1) // nprog
        pad = eh * nprog - El
        sl = torch.arange(eh * nprog, device=dev, dtype=torch.int32)
        lexp_p = torch.cat([lexp, lexp[:1].expand(pad)]) if pad else lexp
        lslot_p = torch.cat([lorder, lorder[:1].expand(pad)]) if pad else lorder
        lexp_p = torch.where(sl < nl_, lexp_p, lexp_p[:1].expand(eh * nprog))
        lslot_p = torch.where(sl < nl_, lslot_p, lslot_p[:1].expand(eh * nprog))
        # unused padding entries recompute entry 0 into its own slot (same value), only if nl_ > 0
        ids = lexp_p.reshape(eh, nprog).t().contiguous()
        slots = lslot_p.reshape(eh, nprog).t().contiguous()
        cnt = ((nl_ + nprog - 1) // nprog).reshape(1, 1).expand(nprog, 1).to(torch.int32).contiguous()
        if envs_cpu_mode():
            y = _mxk.ref_x8_moe_slots(xb, self.up, self.up_sc, self.down, self.down_sc, ids, slots, cnt, rows)
        else:
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            k = wrap_nki(_mxk.mx_moe_slots_f32)
            k = k[nprog] if nprog > 1 else k
            yspec = torch.zeros(rows, 1, dtype=torch.int32, device=dev)
            TC = 128  # kernel T limit: chunk the tokens (prefill), each chunk computes every routed slot
            ys = []
            for t0 in range(0, T, TC):
                xc = xb[t0 : t0 + TC].contiguous()
                offs = _mxk.routed_offsets_slots(ids, slots, self.up, self.up_sc, self.down, self.down_sc,
                                                 xc.shape[0], self.hidden)
                yc = k(xc, self.up, self.up_sc, self.down, self.down_sc, offs, cnt, yspec)
                ys.append(yc if isinstance(yc, torch.Tensor) else yc[0])
            y = ys[0] if len(ys) == 1 else torch.cat(ys, dim=1)
            # slots not written by this rank hold garbage in the kernel output: zero them
            wmask = torch.zeros(rows, dtype=torch.bool, device=dev).scatter(
                0, slots.reshape(-1).to(torch.long), (cnt.reshape(-1)[:1] > 0).expand(slots.numel()))
            y = torch.where(wmask.view(rows, 1, 1), y, torch.zeros_like(y))
        shared_part = self.shared.partial(x).float()
        both = torch.cat([y, shared_part.unsqueeze(0)], dim=0)
        if is_decode:
            both = self.tp_group.all_reduce(both)
        else:
            both = self.tp_group.reduce_scatter(both.transpose(0, 1).contiguous(), dim=0).transpose(0, 1)
            T_l = both.shape[1]
            aff = aff.reshape(self.world_size, T_l, E)[self.tp_rank] if T_l != T else aff
        y = both[:rows]
        slr = torch.arange(rows, device=dev, dtype=torch.int32)
        order_ext = torch.cat([order, order[:1]])[:rows].to(torch.long)
        valid = slr < n
        a_s = aff.index_select(1, order_ext) * valid.to(torch.float32).unsqueeze(0)
        g = self._expert_norm_full().index_select(0, order_ext)
        yn = (_rms(y.to(self.dtype), self.eps) * g.unsqueeze(1)).to(self.dtype)
        a_t = a_s.t().unsqueeze(-1)
        routed_sum = torch.where(a_t > 0, yn.float() * a_t, torch.zeros_like(yn, dtype=torch.float32)).sum(0)
        shared = (_rms(both[rows].to(self.dtype), self.eps) * self.shared_norm.float()).to(self.dtype)
        return routed_sum.to(self.dtype) + shared

    def _forward_epg_grouped(self, x, xb, aff, mask):
        """EP-group x I-TP MX experts with group-local slots (prefill). y holds this group's El local experts
        (row = local expert id); the I-partials are summed over the group's ranks only (EP-TP group, ep_degree =
        EPG), the per-expert norm and affinity are applied locally, and one [2, T, H] all-reduce over TP sums
        the group contributions (group rank 0 only) and the shared-expert partials."""
        from .kernels import mx_expert as _mxk
        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_tp_group

        T = x.shape[0]
        El = self.num_group
        dev = x.device
        lmask = mask[self.e_lo : self.e_lo + El]  # [El] local experts with >= 1 routed token
        if envs_cpu_mode():
            nprog = 2
        else:
            from vllm_neuron.utils.hardware_config import get_logical_nc_config

            nprog = get_logical_nc_config()
        ids, cnt = _mxk.split_routed(lmask, nprog)  # local expert ids; equal trip counts per core
        if envs_cpu_mode():
            y = _mxk.ref_x8_moe_slots(xb, self.up, self.up_sc, self.down, self.down_sc, ids, ids, cnt, El)
        else:
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            k = wrap_nki(_mxk.mx_moe_slots_f32)
            k = k[nprog] if nprog > 1 else k
            yspec = torch.zeros(El, 1, dtype=torch.int32, device=dev)
            offs = _mxk.routed_offsets_slots(ids, ids, self.up, self.up_sc, self.down, self.down_sc, T, self.hidden)
            y = k(xb, self.up, self.up_sc, self.down, self.down_sc, offs, cnt, yspec)
            y = y if isinstance(y, torch.Tensor) else y[0]  # [El, T, H] fp32 I-partials (unrouted rows: garbage)
        y = get_neuron_ep_tp_group().all_reduce(y)
        a_l = aff[:, self.e_lo : self.e_lo + El].t().unsqueeze(-1)  # [El, T, 1]
        g = self._expert_norm_full()[self.e_lo : self.e_lo + El]  # [El, H]
        yn = (_rms(y.to(self.dtype), self.eps) * g.unsqueeze(1)).to(self.dtype)
        # where, not multiply: rows of unrouted experts are uninitialized kernel output (may be inf/NaN)
        contrib = torch.where(a_l > 0, yn.float() * a_l, torch.zeros_like(yn, dtype=torch.float32)).sum(0)
        lead = (self.tp_rank % (self.world_size // self.epg)) == 0
        contrib = contrib * (1.0 if lead else 0.0)
        shared_part = self.shared.partial(x).float()
        both = self.tp_group.all_reduce(torch.stack([contrib, shared_part], 0))  # [2, T, H]
        shared = (_rms(both[1].to(self.dtype), self.eps) * self.shared_norm.float()).to(self.dtype)
        return both[0].to(self.dtype) + shared

    def _epg_hsplit_kernel(self, xb, aff_c, mask_c, ns=0):
        """Grouped-slot MX kernel for one <= 128-token chunk: [El, Tc, H] fp32 I-partials.

        ERGO_EPG_ALL_EXPERTS=1 (default): every local expert is computed (at 128 tokens x top-8 a group sees ~64
        routes over its 16 experts, so nearly all are routed anyway), so every row is defined and no mask pass over
        the [El, Tc, H] output is needed. Otherwise only routed experts are computed and the other rows are
        uninitialized."""
        from .kernels import mx_expert as _mxk

        T = xb.shape[0]
        El = self.num_group
        dev = xb.device
        if os.environ.get("ERGO_EPG_ALL_EXPERTS", "1") == "1":
            lmask = torch.ones(El, dtype=torch.bool, device=dev)
        else:
            lmask = mask_c[self.e_lo : self.e_lo + El]
        if envs_cpu_mode():
            nprog = 2
        else:
            from vllm_neuron.utils.hardware_config import get_logical_nc_config

            nprog = get_logical_nc_config()
        ids, cnt = _mxk.split_routed(lmask, nprog)
        if ns:  # bf16 H-split output [ns, El, T, H/ns]
            if envs_cpu_mode():
                return _mxk.ref_x8_moe_slots_hs(xb, self.up, self.up_sc, self.down, self.down_sc, ids, ids, cnt, El, ns)
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            k = wrap_nki(_mxk.mx_moe_slots_hs_bf16)
            k = k[nprog] if nprog > 1 else k
            yspec = torch.zeros(El, 1, dtype=torch.int32, device=dev)
            hspec = torch.zeros(ns, 1, dtype=torch.int32, device=dev)
            offs = _mxk.routed_offsets_slots_hs(ids, ids, self.up, self.up_sc, self.down, self.down_sc, T, self.hidden, ns)
            y = k(xb, self.up, self.up_sc, self.down, self.down_sc, offs, cnt, yspec, hspec)
            return y if isinstance(y, torch.Tensor) else y[0]
        if envs_cpu_mode():
            return _mxk.ref_x8_moe_slots(xb, self.up, self.up_sc, self.down, self.down_sc, ids, ids, cnt, El)
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

        k = wrap_nki(_mxk.mx_moe_slots_f32)
        k = k[nprog] if nprog > 1 else k
        yspec = torch.zeros(El, 1, dtype=torch.int32, device=dev)
        offs = _mxk.routed_offsets_slots(ids, ids, self.up, self.up_sc, self.down, self.down_sc, T, self.hidden)
        y = k(xb, self.up, self.up_sc, self.down, self.down_sc, offs, cnt, yspec)
        return y if isinstance(y, torch.Tensor) else y[0]

    def _forward_epg_hsplit(self, x, xb, aff):
        """Prefill EPG MoE with an H-split combine. Per 128-token chunk: the kernel's [El, Tc, H] I-partials are
        reduce-scattered over the EP-TP group along H (rank j of the group gets columns [j H/4, (j+1) H/4) of the
        full expert outputs); the per-expert RMS uses the full-H sum of squares (a tiny [El, Tc] all-reduce over
        the group); norm, gamma and affinity are applied on the H/4 slice only. The routed slices of all groups
        and the shared-expert partials are then summed by one TP reduce-scatter along tokens, which leaves each
        rank its sequence-parallel token slice. Returns [T / TP, H]."""
        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_tp_group

        if envs_cpu_mode() and os.environ.get("ERGO_DEBUG_HSPLIT_MARK"):
            open(os.environ["ERGO_DEBUG_HSPLIT_MARK"], "a").write(f"{self.tp_rank} {x.shape[0]}\n")
        T, H = x.shape
        El = self.num_group
        G = get_neuron_ep_tp_group()
        itp = G.world_size
        j = G.rank_in_group
        Hs = H // itp
        a_loc = aff[:, self.e_lo : self.e_lo + El]  # [T, El]
        g_loc = self._expert_norm_full()[self.e_lo : self.e_lo + El, j * Hs : (j + 1) * Hs]  # [El, Hs]
        parts = []
        for t0 in range(0, T, 128):
            a_c = aff[t0 : t0 + 128]
            Tc = a_c.shape[0]
            al = a_loc[t0 : t0 + 128].t().unsqueeze(-1)  # [El, Tc, 1]
            direct = itp > 1 and os.environ.get("ERGO_EPG_HS_KERNEL", "1") == "1" and \
                os.environ.get("ERGO_EPG_ALL_EXPERTS", "1") == "1"
            if direct:
                # kernel writes bf16 [itp, El, Tc, Hs] directly: reduce-scatter along dim 0, no transpose/cast
                yh = self._epg_hsplit_kernel(xb[t0 : t0 + 128], a_c, (a_c > 0).any(0), ns=itp)
                ys = G.reduce_scatter(yh, dim=0)[0]
            else:
                y = self._epg_hsplit_kernel(xb[t0 : t0 + 128], a_c, (a_c > 0).any(0))  # [El, Tc, H] fp32
                if os.environ.get("ERGO_EPG_ALL_EXPERTS", "1") != "1":
                    # rows of unrouted experts are uninitialized kernel output: zero them before any sum
                    y = torch.where(al > 0, y, torch.zeros_like(y))
                # ERGO_EPG_RS_BF16=1: send the I-partials as bf16 (half the bytes)
                if os.environ.get("ERGO_EPG_RS_BF16", "1") == "1":
                    y = y.to(self.dtype)
                if itp > 1:
                    ys = G.reduce_scatter(y.view(El, Tc, itp, Hs).permute(2, 0, 1, 3).contiguous(), dim=0)[0]
                else:
                    ys = y
            yb = ys.to(self.dtype).float()  # [El, Tc, Hs] full expert outputs (bf16 values, as the reference)
            ss = yb.pow(2).sum(-1)  # [El, Tc]
            if itp > 1:
                ss = G.all_reduce(ss)
            rstd = torch.rsqrt(ss / H + self.eps).unsqueeze(-1)
            yn = ((yb * rstd) * g_loc.unsqueeze(1)).to(self.dtype)
            parts.append(torch.where(al > 0, yn.float() * al, torch.zeros_like(yn, dtype=torch.float32)).sum(0))
        contrib = parts[0] if len(parts) == 1 else torch.cat(parts, 0)  # [T, Hs]
        if itp > 1:
            z = torch.zeros(T, Hs, dtype=contrib.dtype, device=contrib.device)
            contrib = torch.cat([z] * j + [contrib] + [z] * (itp - 1 - j), dim=1)  # [T, H], this rank's columns
        shared_part = self.shared.partial(x).float()
        both = torch.stack([contrib, shared_part], 0)  # [2, T, H]
        if self.world_size > 1:
            both = self.tp_group.reduce_scatter(both.transpose(0, 1).contiguous(), dim=0).transpose(0, 1)  # [2, T/TP, H]
        shared = (_rms(both[1].to(self.dtype), self.eps) * self.shared_norm.float()).to(self.dtype)
        return both[0].to(self.dtype) + shared

    def _forward_epg_blocks(self, x, xb, aff, topi):
        """Prefill EPG MoE, token-grouped: the (token, route) pairs of this group's 16 experts are gathered into
        128-row blocks (expert-major) and one kernel call runs each block's expert on its rows only, for the whole
        step (T tokens). The bf16 H-split block outputs are reduce-scattered over the EP-TP group along H, the
        per-expert RMS uses the full-H sum of squares, and each pair's normed, affinity-weighted output is
        scattered back to its token. One TP reduce-scatter along tokens sums groups and the shared expert."""
        from .kernels import mx_expert as _mxk
        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_tp_group

        if envs_cpu_mode() and os.environ.get("ERGO_DEBUG_HSPLIT_MARK"):
            open(os.environ["ERGO_DEBUG_HSPLIT_MARK"], "a").write(f"blocks {self.tp_rank} {x.shape[0]}\n")
        T, H = x.shape
        k = topi.shape[1]
        El = self.num_group
        dev = x.device
        G = get_neuron_ep_tp_group()
        itp = G.world_size
        j = G.rank_in_group
        Hs = H // itp
        if envs_cpu_mode():
            nprog = 2
        else:
            from vllm_neuron.utils.hardware_config import get_logical_nc_config

            nprog = get_logical_nc_config()
        # Block budget. The worst case (every token sends all min(k, El) routes to this group) is
        # El + ceil(T min(k,El) / 128), but routing is near-uniform so a group sees ~T k El / E local pairs. Size NB
        # to a multiple (ERGO_EPG_NB_FACTOR, default 4x) of that expectation; block_lists drops the rare overflow.
        # NB scales the EP-TP reduce-scatter payload, so the worst-case bound reduced ~2.6x of padding at T=512.
        nb_worst = El + (T * min(k, El) + 127) // 128 + 1
        if os.environ.get("ERGO_EPG_NB_TIGHT", "0") == "1":
            fac = float(os.environ.get("ERGO_EPG_NB_FACTOR", "4"))
            nb_bal = El + max(1, int(fac * T * k * El / self.num_experts + 127) // 128) + 2
            NB = min(nb_worst, nb_bal)
        else:
            NB = nb_worst
        NB = ((NB + nprog - 1) // nprog) * nprog
        tok_rows, row_of, b2e, ids, blocks, cnt = _mxk.block_lists(topi, self.e_lo, El, NB, nprog)
        fp8d = getattr(self, "down_fp8", False)
        gather_in = os.environ.get("ERGO_EPG_BLOCKS_GATHER", "0") == "1" and not fp8d
        xz = torch.cat([xb, torch.zeros(1, H, dtype=xb.dtype, device=dev)], 0)  # [T + 1, H], pad row = T
        if gather_in:
            rowtok = tok_rows.reshape(NB, 128).to(torch.int32)
            if envs_cpu_mode():
                yh = _mxk.ref_x8_moe_blocks_gather_hs(xz, rowtok, self.up, self.up_sc, self.down, self.down_sc,
                                                      ids, blocks, cnt, itp)
            else:
                from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

                kern = wrap_nki(_mxk.mx_moe_blocks_gather_hs_bf16)
                kern = kern[nprog] if nprog > 1 else kern
                hspec = torch.zeros(itp, 1, dtype=torch.int32, device=dev)
                offs = _mxk.block_offsets_gather(ids, blocks, self.up, self.up_sc, self.down, self.down_sc, H, itp)
                yh = kern(xz, rowtok, self.up, self.up_sc, self.down, self.down_sc, offs, cnt, hspec)
                yh = yh if isinstance(yh, torch.Tensor) else yh[0]
        elif envs_cpu_mode():
            xg = xz.index_select(0, tok_rows).contiguous()  # [NB * 128, H]
            ref = _mxk.ref_moe_blocks_fp8_hs if fp8d else _mxk.ref_x8_moe_blocks_hs
            yh = ref(xg, self.up, self.up_sc, self.down, self.down_sc, ids, blocks, cnt, itp)
        else:
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            xg = xz.index_select(0, tok_rows).contiguous()  # [NB * 128, H]
            kern = wrap_nki(_mxk.mx_moe_blocks_fp8_hs_bf16 if fp8d else _mxk.mx_moe_blocks_hs_bf16)
            kern = kern[nprog] if nprog > 1 else kern
            hspec = torch.zeros(itp, 1, dtype=torch.int32, device=dev)
            offs = _mxk.block_offsets(ids, blocks, self.up, self.up_sc, self.down, self.down_sc, H, itp)
            yh = kern(xg, self.up, self.up_sc, self.down, self.down_sc, offs, cnt, hspec)
            yh = yh if isinstance(yh, torch.Tensor) else yh[0]  # [itp, NB, 128, Hs] bf16
        ys = G.reduce_scatter(yh, dim=0)[0] if itp > 1 else yh[0]  # [NB, 128, Hs]
        NR = NB * 128
        ys = ys.reshape(NR, Hs)
        # rows of blocks the kernel did not write are uninitialized: zero rows that are not a local pair
        valid = torch.zeros(NR + 1, dtype=torch.bool, device=dev).scatter(0, row_of.reshape(-1), True)[:NR]
        yb = torch.where(valid.unsqueeze(-1), ys.float(), torch.zeros(NR, Hs, dtype=torch.float32, device=dev))
        ss = yb.pow(2).sum(-1)  # [NR]
        if itp > 1:
            ss = G.all_reduce(ss)
        rstd = torch.rsqrt(ss / H + self.eps).unsqueeze(-1)
        # per-row expert gamma (H slice)
        e_row = b2e.unsqueeze(1).expand(NB, 128).reshape(NR)
        g_loc = self._expert_norm_full()[self.e_lo : self.e_lo + El, j * Hs : (j + 1) * Hs]  # [El, Hs]
        yn = ((yb * rstd) * g_loc.index_select(0, e_row)).to(self.dtype).float()  # [NR, Hs]
        # affinity per pair
        w_pair = aff.gather(1, topi.to(torch.long))  # [T, k]
        if T <= int(os.environ.get("ERGO_EPG_COMBINE_MM_MAX_T", "1024")):
            # small T: one-hot [T, NR] matmul (TensorE). The per-token gather below lowers to many small Vector /
            # Scalar copies and was ~2.4x slower per 512-token step (0.95 vs 0.40 s) on trn2.
            w_row = torch.zeros(NR + 1, dtype=torch.float32, device=dev).scatter(
                0, row_of.reshape(-1), w_pair.reshape(-1))[:NR]
            sel = (tok_rows.unsqueeze(0) == torch.arange(T, device=dev, dtype=tok_rows.dtype).unsqueeze(1))  # [T, NR]
            wmat = torch.where(sel & valid.unsqueeze(0), w_row.unsqueeze(0),
                               torch.zeros(1, 1, dtype=torch.float32, device=dev))
            contrib = torch.matmul(wmat, yn)
        else:
            # large T: gather each token's k routed rows (O(T k Hs); the matmul is O(T * NR) = O(T^2)).
            ynz = torch.cat([yn, torch.zeros(1, Hs, dtype=yn.dtype, device=dev)], 0)  # [NR + 1, Hs]
            gath = ynz.index_select(0, row_of.reshape(-1)).view(T, k, Hs)  # [T, k, Hs]
            contrib = (gath * w_pair.unsqueeze(-1)).sum(1)  # [T, Hs]
        if itp > 1:
            z = torch.zeros(T, Hs, dtype=contrib.dtype, device=dev)
            contrib = torch.cat([z] * j + [contrib] + [z] * (itp - 1 - j), dim=1)
        shared_part = self.shared.partial(x).float()
        both = torch.stack([contrib, shared_part], 0)
        if self.world_size > 1:
            both = self.tp_group.reduce_scatter(both.transpose(0, 1).contiguous(), dim=0).transpose(0, 1)
        shared = (_rms(both[1].to(self.dtype), self.eps) * self.shared_norm.float()).to(self.dtype)
        return both[0].to(self.dtype) + shared

    def _forward_epg_decode_grouped(self, x, xb, aff, mask):
        """Decode EPG MoE in the trn3 EP16 x TP8 decode layout (sglang-neuron decode/moe.py), mapped to trn2.

        A group = the 4 logical cores of one trn2 device (EP-TP group, on-chip links). Each rank runs only its group's
        routed local experts (group-local slots [El, T, H], never the global [min(E, 8T)+1, T, H] slot tensor);
        the I-partials are reduce-scattered along H inside the device; the per-expert norm uses the full-H sum of
        squares (tiny group all-reduce); norm, gamma and route weight are applied on the H/4 slice; one TP all-reduce
        of [2, T, H] sums the groups' slices and the shared-expert partials. Returns [T, H] on every rank."""
        from .kernels import mx_expert as _mxk
        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_tp_group

        T, H = x.shape
        El = self.num_group
        dev = x.device
        G = get_neuron_ep_tp_group()
        itp = G.world_size
        j = G.rank_in_group
        Hs = H // itp
        lmask = mask[self.e_lo : self.e_lo + El]  # [El] routed local experts
        if envs_cpu_mode():
            nprog = 2
        else:
            from vllm_neuron.utils.hardware_config import get_logical_nc_config

            nprog = get_logical_nc_config()
        ids, cnt = _mxk.split_routed(lmask, nprog)
        if envs_cpu_mode():
            y = _mxk.ref_x8_moe_slots(xb, self.up, self.up_sc, self.down, self.down_sc, ids, ids, cnt, El)
        else:
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            k = wrap_nki(_mxk.mx_moe_slots_f32)
            k = k[nprog] if nprog > 1 else k
            yspec = torch.zeros(El, 1, dtype=torch.int32, device=dev)
            offs = _mxk.routed_offsets_slots(ids, ids, self.up, self.up_sc, self.down, self.down_sc, T, self.hidden)
            y = k(xb, self.up, self.up_sc, self.down, self.down_sc, offs, cnt, yspec)
            y = y if isinstance(y, torch.Tensor) else y[0]  # [El, T, H] fp32 I-partials (unrouted rows: garbage)
        y = torch.where(lmask.view(El, 1, 1), y, torch.zeros_like(y))
        if os.environ.get("ERGO_EPG_DEC_RS_BF16", "1") == "1":
            y = y.to(self.dtype)
        if itp > 1:
            ys = G.reduce_scatter(y.view(El, T, itp, Hs).permute(2, 0, 1, 3).contiguous(), dim=0)[0]  # [El, T, Hs]
        else:
            ys = y
        yb = ys.to(self.dtype).float()
        ss = yb.pow(2).sum(-1)  # [El, T]
        if itp > 1:
            ss = G.all_reduce(ss)
        rstd = torch.rsqrt(ss / H + self.eps).unsqueeze(-1)
        g_loc = self._expert_norm_full()[self.e_lo : self.e_lo + El, j * Hs : (j + 1) * Hs]  # [El, Hs]
        yn = ((yb * rstd) * g_loc.unsqueeze(1)).to(self.dtype)
        al = aff[:, self.e_lo : self.e_lo + El].t().unsqueeze(-1)  # [El, T, 1]
        contrib = torch.where(al > 0, yn.float() * al, torch.zeros_like(yn, dtype=torch.float32)).sum(0)  # [T, Hs]
        if itp > 1:
            # place this rank's H/itp columns with a rank-independent graph (a per-rank zeros concat compiles to a
            # different graph per j and hit NCC_IIIT901 "invalid split of dag" for j > 0)
            sel = (torch.arange(itp, device=dev) == G.rank_in_group).to(contrib.dtype)  # [itp]
            contrib = (sel.view(1, itp, 1) * contrib.unsqueeze(1)).reshape(T, H)  # [T, H]
        shared_part = self.shared.partial(x).float()
        both = self.tp_group.all_reduce(torch.stack([contrib, shared_part], 0))  # [2, T, H]
        shared = (_rms(both[1].to(self.dtype), self.eps) * self.shared_norm.float()).to(self.dtype)
        return both[0].to(self.dtype) + shared

    def _forward_epg_decode_pairs(self, x, xb, aff, topi):
        """Decode EPG MoE in pair space (large batch).

        The (token, route) pairs whose expert is local to this group are listed expert-major (``block_lists`` with
        one 128-row block per expert tile; NP = 128 * NB rows, padding rows point at a zero token). The MX kernel
        runs each routed local expert over all NP gathered rows (its cost is set by streaming the expert's weights,
        nearly flat in the row count up to 128), and every pair row keeps only its own expert's output. So the
        kernel output, the in-device reduce-scatter and the norm / combine glue are ``[NP, H]`` instead of
        ``[El, B, H]`` (B = 126: NP 128 rows vs 2016). The combine back to tokens is a one-hot ``[B, NP]`` matmul.
        Exact: each pair row belongs to one expert."""
        from .kernels import mx_expert as _mxk
        from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_tp_group

        if envs_cpu_mode() and os.environ.get("ERGO_DEBUG_HSPLIT_MARK"):
            open(os.environ["ERGO_DEBUG_HSPLIT_MARK"], "a").write(f"pairs {self.tp_rank} {x.shape[0]}\n")
        T, H = x.shape
        k = topi.shape[1]
        El = self.num_group
        dev = x.device
        G = get_neuron_ep_tp_group()
        itp = G.world_size
        j = G.rank_in_group
        Hs = H // itp
        if envs_cpu_mode():
            nprog = 2
        else:
            from vllm_neuron.utils.hardware_config import get_logical_nc_config

            nprog = get_logical_nc_config()
        # pair rows: one 128-row tile holds every local pair while T * k * El / E <= 128 (expected NP ~ 63 at
        # B = 126); NT tiles for the worst case seen in practice (ERGO_EPG_DEC_PAIR_TILES, default ceil(T*k/E*El*2/128))
        nt = int(os.environ.get("ERGO_EPG_DEC_PAIR_TILES", "0")) or max(
            1, -(-(2 * T * k * El // self.num_experts) // 128))
        NR = 128 * nt
        # small batches: a group holds at most T * min(k, El) pairs, so a tile of that many rows is exact (no pair
        # can be dropped) and the kernel, reduce-scatter and combine work on T * k rows instead of 128
        if T * min(k, El) <= NR and os.environ.get("ERGO_EPG_DEC_PAIR_EXACT_ROWS", "1") == "1":
            NR = max(8, -(-(T * min(k, El)) // 8) * 8)
        # expert-major pair rows with no per-expert block padding: rank of the pair among all local pairs
        le = topi.to(torch.int32) - self.e_lo
        inm = (le >= 0) & (le < El)  # [T, k]
        lec = torch.where(inm, le, torch.full_like(le, El)).reshape(-1)  # [M]
        oh = torch.nn.functional.one_hot(lec.to(torch.long), El + 1).to(torch.float32)  # [M, El + 1]
        n_e = oh.sum(0)  # pairs per local expert (+ non-local bucket)
        start = torch.cumsum(n_e, 0) - n_e  # expert-major start row
        rank_in_e = (torch.cumsum(oh, 0) * oh).sum(1) - 1.0
        row = (oh * start.unsqueeze(0)).sum(1) + rank_in_e  # [M] row in the expert-major list
        keep = inm.reshape(-1) & (row < float(NR))
        row = torch.where(keep, row, torch.full_like(row, float(NR))).to(torch.long)
        tok_f = torch.arange(T, device=dev, dtype=torch.long).unsqueeze(1).expand(T, k).reshape(-1)
        tok_rows = torch.full((NR + 1,), T, dtype=torch.long, device=dev).scatter(0, row, tok_f)[:NR]  # [NR]
        e_f = lec.to(torch.long)
        e_rows = torch.full((NR + 1,), El, dtype=torch.long, device=dev).scatter(0, row, e_f)[:NR]  # [NR]
        w_pair = aff.gather(1, topi.to(torch.long)).reshape(-1)
        w_rows = torch.zeros(NR + 1, dtype=torch.float32, device=dev).scatter(0, row, w_pair)[:NR]  # [NR]
        valid = e_rows < El
        xz = torch.cat([xb, torch.zeros(1, H, dtype=xb.dtype, device=dev)], 0)
        lmask = n_e[:El] > 0
        ids, cnt = _mxk.split_routed(lmask, nprog)
        offs = _mxk.pair_offsets(ids, self.up, self.up_sc, self.down, self.down_sc, H, lmask.to(torch.int32).sum())
        ys = []
        for t0 in range(0, NR, 128):
            xg = xz.index_select(0, tok_rows[t0 : t0 + 128]).contiguous()  # [min(NR, 128), H]
            rowe = e_rows[t0 : t0 + 128].to(torch.float32).unsqueeze(1).contiguous()  # [128, 1] local expert (El: pad)
            fp8d = getattr(self, "down_fp8", False)
            if fp8d and os.environ.get("ERGO_GD_TWO_KERNEL", "0") == "1":
                # two kernels: up + ReLU^2 -> h^T, torch work items over the active rows, one gathered-down loop
                # (slower: the torch item glue; kept as a reference / fallback)
                I_s = self.up_sc.shape[2]
                hspec = torch.zeros(itp, 1, dtype=torch.int32, device=dev)
                if envs_cpu_mode():
                    hT = _mxk.ref_moe_pairs_up_hT(xg, rowe, self.up, self.up_sc, ids, cnt, offs)
                else:
                    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

                    ka = wrap_nki(_mxk.mx_moe_pairs_up_hT)
                    ka = ka[nprog] if nprog > 1 else ka
                    rbase = _mxk.gd_row_base(nprog, ids.shape[1], I_s, 128, dev)
                    hT = ka(xg, rowe, self.up, self.up_sc, offs, cnt, rbase)
                    hT = hT if isinstance(hT, torch.Tensor) else hT[0]
                wi, hi, fi, ic = _mxk.gd_items(hT, ids, cnt, I_s, H, nprog)
                if envs_cpu_mode():
                    yt = _mxk.ref_moe_gd_items(hT, self.down, self.down_sc, wi, hi, fi, ic, itp)
                else:
                    kb = wrap_nki(_mxk.mx_moe_gd_items_hs_f32)
                    kb = kb[nprog] if nprog > 1 else kb
                    yt = kb(hT, self.down, self.down_sc, wi, hi, fi, ic, hspec)
                    yt = yt if isinstance(yt, torch.Tensor) else yt[0]
            elif fp8d:
                # fused: up, ReLU^2, active-row scan and the gathered fp8 down in one kernel (pass count equalized
                # across the LNC programs)
                if envs_cpu_mode():
                    yt = _mxk.ref_moe_pairs_gd(xg, rowe, self.up, self.up_sc, self.down, self.down_sc, ids, cnt, itp,
                                               offs)
                else:
                    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

                    kern = wrap_nki(_mxk.mx_moe_pairs_gd_hs_f32)
                    kern = kern[nprog] if nprog > 1 else kern
                    hspec = torch.zeros(itp, 1, dtype=torch.int32, device=dev)
                    yt = kern(xg, rowe, self.up, self.up_sc, self.down, self.down_sc, offs, cnt, hspec)
                    yt = yt if isinstance(yt, torch.Tensor) else yt[0]
            elif envs_cpu_mode():
                yt = _mxk.ref_x8_moe_pairs_hs(xg, rowe, self.up, self.up_sc, self.down, self.down_sc, ids, cnt, itp,
                                              offs)
            else:
                from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

                kern = wrap_nki(_mxk.mx_moe_pairs_hs_f32)
                kern = kern[nprog] if nprog > 1 else kern
                hspec = torch.zeros(itp, 1, dtype=torch.int32, device=dev)
                yt = kern(xg, rowe, self.up, self.up_sc, self.down, self.down_sc, offs, cnt, hspec)
                yt = yt if isinstance(yt, torch.Tensor) else yt[0]  # [NPROG, itp, 128, Hs] f32 partials
            ys.append(yt.sum(0).to(self.dtype))  # [itp, 128, Hs]: each pair row's own expert I-partial
        yp = ys[0] if len(ys) == 1 else torch.cat(ys, 1)  # [itp, NR, Hs]
        yp = G.reduce_scatter(yp, dim=0)[0] if itp > 1 else yp[0]  # [NR, Hs] full outputs, this rank's columns
        yb = torch.where(valid.unsqueeze(-1), yp.float(), torch.zeros(1, 1, device=dev))
        ss = yb.pow(2).sum(-1)  # [NR]
        if itp > 1:
            ss = G.all_reduce(ss)
        rstd = torch.rsqrt(ss / H + self.eps).unsqueeze(-1)
        g_loc = self._expert_norm_full()[self.e_lo : self.e_lo + El, j * Hs : (j + 1) * Hs]  # [El, Hs]
        g_row = torch.cat([g_loc, torch.zeros(1, Hs, dtype=g_loc.dtype, device=dev)], 0).index_select(0, e_rows)
        yn = ((yb * rstd) * g_row).to(self.dtype).float()  # [NR, Hs]
        selt = (tok_rows.unsqueeze(0) == torch.arange(T, device=dev, dtype=tok_rows.dtype).unsqueeze(1))  # [T, NR]
        wmat = torch.where(selt & valid.unsqueeze(0), w_rows.unsqueeze(0), torch.zeros(1, 1, device=dev))
        contrib = torch.matmul(wmat, yn)  # [T, Hs]
        if itp > 1:
            s_ = (torch.arange(itp, device=dev) == G.rank_in_group).to(contrib.dtype)
            contrib = (s_.view(1, itp, 1) * contrib.unsqueeze(1)).reshape(T, H)
        shared_part = self.shared.partial(x).float()
        both = self.tp_group.all_reduce(torch.stack([contrib, shared_part], 0))  # [2, T, H]
        shared = (_rms(both[1].to(self.dtype), self.eps) * self.shared_norm.float()).to(self.dtype)
        return both[0].to(self.dtype) + shared

    def _expert_norm_full(self):
        return self.expert_norm

    def _forward_ishard(self, x, topv, topi, is_decode):
        """I-sharded MX experts: compact routed slots, one kernel launch, one collective for routed + shared."""
        from .kernels import mx_expert as _mxk

        T = x.shape[0]
        E = self.num_experts
        aff = torch.zeros(T, E, dtype=torch.float32, device=x.device).scatter(1, topi, topv)  # [T, E]
        mask = (aff > 0).any(0)
        rows = min(E, T * self.top_k) + 1
        xb = x.to(torch.bfloat16).contiguous()
        if self.epg > 1:
            if is_decode and os.environ.get("ERGO_EPG_DEC_GROUPED", "1") == "1":
                from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_degree

                if get_neuron_ep_degree() == self.epg:
                    # pair space from ERGO_EPG_DEC_PAIRS_MIN_T rows (default 16): the [El, B, H] glue of the grouped
                    # path grows with B, the pair-space glue with B * k * El / E
                    # fp8 down rows (ERGO_DOWN_FP8): only the pair and block kernels read them -> pairs at every B
                    if getattr(self, "down_fp8", False) or \
                            x.shape[0] >= int(os.environ.get("ERGO_EPG_DEC_PAIRS_MIN_T", "16")):
                        return self._forward_epg_decode_pairs(x, xb, aff, topi)
                    return self._forward_epg_decode_grouped(x, xb, aff, mask)
            grouped = (not is_decode) and os.environ.get("ERGO_EPG_GROUPED", "1") == "1"
            if grouped:
                from vllm_neuron.parallel.neuron_parallel_state import get_neuron_ep_degree

                grouped = get_neuron_ep_degree() == self.epg
            if grouped and os.environ.get("ERGO_EPG_BLOCKS", "1") == "1" and T % self.world_size == 0 and (
                    envs_cpu_mode() or self.hidden % (get_neuron_ep_degree_tp() * 512) == 0):
                return self._forward_epg_blocks(x, xb, aff, topi)
            if getattr(self, "down_fp8", False):
                raise NotImplementedError(
                    f"ERGO_DOWN_FP8=1 needs the token-grouped prefill blocks (T={T} % TP={self.world_size} == 0, "
                    "ep_degree == EPG, ERGO_EPG_BLOCKS=1) and the EPG decode pair path")
            if grouped and os.environ.get("ERGO_EPG_HSPLIT", "1") == "1" and T % 128 == 0 and T % self.world_size == 0:
                return self._forward_epg_hsplit(x, xb, aff)
            if grouped:
                outs = []
                for t0 in range(0, T, 128):
                    a_c = aff[t0 : t0 + 128]
                    outs.append(self._forward_epg_grouped(x[t0 : t0 + 128], xb[t0 : t0 + 128], a_c, (a_c > 0).any(0)))
                full = outs[0] if len(outs) == 1 else torch.cat(outs, 0)
                T_l = T // self.world_size
                return full.narrow(0, self.tp_rank * T_l, T_l) if self.world_size > 1 else full
            if T <= 128:
                return self._forward_epg(x, xb, aff, mask, rows, is_decode)
            # prefill: x is the all-gathered [T, H]; process 128-token chunks end-to-end with an all-reduce each
            # (bounded [slots, 128, H] fp32 partials), then keep this rank's SP slice.
            outs = []
            for t0 in range(0, T, 128):
                a_c = aff[t0 : t0 + 128]
                m_c = (a_c > 0).any(0)
                r_c = min(E, a_c.shape[0] * self.top_k) + 1
                outs.append(self._forward_epg(x[t0 : t0 + 128], xb[t0 : t0 + 128], a_c, m_c, r_c, True))
            full = torch.cat(outs, 0)
            T_l = T // self.world_size
            return full.narrow(0, self.tp_rank * T_l, T_l) if self.world_size > 1 else full
        if envs_cpu_mode():
            ids, slots, cnt, order, n = _mxk.routed_slots(mask, 2)
            y = _mxk.ref_x8_moe_slots(xb, self.up, self.up_sc, self.down, self.down_sc, ids, slots, cnt, rows)
        else:
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from vllm_neuron.utils.hardware_config import get_logical_nc_config

            lnc = get_logical_nc_config()
            ids, slots, cnt, order, n = _mxk.routed_slots(mask, lnc)
            offs = _mxk.routed_offsets_slots(ids, slots, self.up, self.up_sc, self.down, self.down_sc, T, self.hidden)
            k = wrap_nki(_mxk.mx_moe_slots_f32)
            k = k[lnc] if lnc > 1 else k
            yspec = torch.zeros(rows, 1, dtype=torch.int32, device=x.device)
            y = k(xb, self.up, self.up_sc, self.down, self.down_sc, offs, cnt, yspec)
            y = y if isinstance(y, torch.Tensor) else y[0]  # [rows, T, H] fp32 TP partials
        shared_part = self.shared.partial(x).float()  # [T, H] TP partial
        both = torch.cat([y, shared_part.unsqueeze(0)], dim=0)  # [rows + 1, T, H]
        if is_decode:
            both = self.tp_group.all_reduce(both)
        else:
            both = self.tp_group.reduce_scatter(both.transpose(0, 1).contiguous(), dim=0).transpose(0, 1)
            T_l = both.shape[1]
            aff = aff.reshape(self.world_size, T_l, E)[self.tp_rank] if T_l != T else aff
        y = both[:rows]
        sl = torch.arange(rows, device=x.device, dtype=torch.int32)
        order_ext = torch.cat([order, order[:1]])[:rows].to(torch.long)
        valid = sl < n
        a_s = aff.index_select(1, order_ext) * valid.to(torch.float32).unsqueeze(0)  # [T_l, rows]
        g = self.expert_norm.index_select(0, order_ext)  # [rows, H]
        yn = (_rms(y.to(self.dtype), self.eps) * g.unsqueeze(1)).to(self.dtype)  # [rows, T_l, H]
        a_t = a_s.t().unsqueeze(-1)
        routed_sum = torch.where(a_t > 0, yn.float() * a_t, torch.zeros_like(yn, dtype=torch.float32)).sum(0)
        shared = (_rms(both[rows].to(self.dtype), self.eps) * self.shared_norm.float()).to(self.dtype)
        return routed_sum.to(self.dtype) + shared

    def _routed_mx_moe_v4(self, x, aff):
        """One launch per layer: only routed local experts, split over the LNC physical cores (decode, T <= 128)."""
        from .kernels import mx_expert as _mxk

        T = x.shape[0]
        mask = (aff > 0).any(0)  # [E_L]
        if envs_cpu_mode():
            from vllm_neuron.utils.hardware_config import get_logical_nc_config  # noqa: F401

            ids, cnt = _mxk.split_routed(mask, 2)
            y = _mxk.ref_x8_moe(x.to(torch.bfloat16), self.up, self.up_sc, self.down, self.down_sc, ids, cnt)
        else:
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from vllm_neuron.utils.hardware_config import get_logical_nc_config

            lnc = get_logical_nc_config()
            ids, cnt = _mxk.split_routed(mask, lnc)
            fn = os.environ.get("ERGO_MX_MOE_FN", "v5")
            if fn in ("v5", "v6"):
                ids = _mxk.routed_offsets(ids, self.up, self.up_sc, self.down, self.down_sc, T, self.hidden)
                k = wrap_nki(_mxk.mx_moe_experts_v6 if fn == "v6" else _mxk.mx_moe_experts_v5)
            else:
                k = wrap_nki(_mxk.mx_moe_experts_v4)
            k = k[lnc] if lnc > 1 else k
            y = k(x.to(torch.bfloat16).contiguous(), self.up, self.up_sc, self.down, self.down_sc, ids, cnt)
            y = y if isinstance(y, torch.Tensor) else y[0]
        # y [E_L, T, H]; unrouted slots are garbage -> masked by where(aff > 0)
        yn = (_rms(y, self.eps) * self.expert_norm.unsqueeze(1)).to(self.dtype)
        a_t = aff.t().unsqueeze(-1)
        return torch.where(a_t > 0, yn.float() * a_t, torch.zeros_like(yn, dtype=torch.float32)).sum(0)

    def _routed_mx_kernel(self, x, aff):
        """NKI MXFP4 expert MLP per local expert, T <= 128 rows per call. aff: [T, E_local] fp32."""
        from .kernels import mx_expert as _mxk

        mx_expert_mlp = getattr(_mxk, self.mx_fn)
        ref_kernel_layout_expert = _mxk.ref_x8_expert if self.mx_fn == "mx_expert_mlp_v3" else _mxk.ref_kernel_layout_expert

        T = x.shape[0]
        acc = torch.zeros(T, self.hidden, dtype=torch.float32, device=x.device)
        use_nki = not envs_cpu_mode()
        if use_nki:
            from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

            from vllm_neuron.utils.hardware_config import get_logical_nc_config

            k = wrap_nki(mx_expert_mlp)
            lnc = get_logical_nc_config()
            k = k[lnc] if lnc > 1 else k
        xb = x.to(torch.bfloat16).contiguous()
        for e in range(self.num_local):
            ys = []
            for t0 in range(0, T, 128):
                xc = xb[t0 : t0 + 128]
                if use_nki:
                    o = k(xc, self.up[e], self.up_sc[e], self.down[e], self.down_sc[e])
                    o = o if isinstance(o, torch.Tensor) else o[0]
                else:
                    o = ref_kernel_layout_expert(xc, self.up[e], self.up_sc[e], self.down[e], self.down_sc[e])
                ys.append(o)
            y = ys[0] if len(ys) == 1 else torch.cat(ys, 0)
            yn = (_rms(y, self.eps) * self.expert_norm[e]).to(self.dtype)
            ae = aff[:, e : e + 1]
            acc = acc + torch.where(ae > 0, yn.float() * ae, torch.zeros_like(yn, dtype=torch.float32))
        return acc

    def forward(self, x: torch.Tensor, is_decode: bool) -> torch.Tensor:
        """x: normalized bf16 [T_local, H]. Returns bf16 [T_local, H]."""
        if not is_decode and self.world_size > 1:
            x = self.tp_group.all_gather(x, dim=0)
        T = x.shape[0]
        topv, topi = self._route(x)
        if self.ishard:
            return self._forward_ishard(x, topv, topi, is_decode)
        if is_decode:
            mode = os.environ.get("ERGO_MOE_DECODE", "auto")
            if mode == "auto":
                # MX experts: the dense loop dequantizes each local expert once (E_local) instead of T*k slots.
                if self.mx:
                    mode = "dense"
                else:
                    mode = "gather" if T * self.top_k <= self.num_local else "dense"
        else:
            mode = os.environ.get("ERGO_MOE_PREFILL", "dense")
        routed = self._routed_gather(x, topv, topi) if mode == "gather" else self._routed_dense(x, topv, topi)
        shared_part = self.shared.partial(x).float()
        both = torch.stack([routed, shared_part], dim=1)  # [T, 2, H] fp32
        if self.world_size > 1:
            if is_decode:
                both = self.tp_group.all_reduce(both)
            else:
                both = self.tp_group.reduce_scatter(both, dim=0)
        routed_sum = both[:, 0].to(self.dtype)
        shared = (_rms(both[:, 1].to(self.dtype), self.eps) * self.shared_norm.float()).to(self.dtype)
        return routed_sum + shared


class ErgoDenseBlock(nn.Module):
    """Layer-0 dense MLP with the same collective convention as ErgoMoE."""

    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.dtype = config.torch_dtype
        self.mlp = ErgoDenseMLP(
            config.hidden_size, config.first_dense_intermediate_size, self.dtype, self.world_size, True,
            fp8=_fp8_enabled("dense"),
        )

    def forward(self, x: torch.Tensor, is_decode: bool) -> torch.Tensor:
        if not is_decode and self.world_size > 1:
            x = self.tp_group.all_gather(x, dim=0)
        out = self.mlp.partial(x)
        if self.world_size > 1:
            out = self.tp_group.all_reduce(out) if is_decode else self.tp_group.reduce_scatter(out, dim=0)
        return out


# =============================================================================
# Section 5: Decoder layer (four norms, sigmoid residual gates, fp32 residual)
# =============================================================================


def _residual_gate(w: torch.Tensor, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """w: [H] raw gate, or [2, H] precomputed (a, b) coefficients (see _GateLoader)."""
    if w.dim() == 2:
        return w[0] * branch + w[1] * residual
    w = w.float()
    a = w.sigmoid()
    b = torch.sqrt(1.0 + a) * torch.exp(-0.5 * F.softplus(w))
    return a * branch + b * residual


def _gate_coeffs_loader():
    """Checkpoint gate w [H] -> [2, H] fp32 (a = sigmoid(w), b = sqrt(1 + a) * exp(-0.5 softplus(w)))."""

    def transform(slices, rank):
        w = slices[0][:].float()
        a = w.sigmoid()
        b = torch.sqrt(1.0 + a) * torch.exp(-0.5 * F.softplus(w))
        return torch.stack([a, b])

    return SafetensorsWeightLoader(transform=transform)


class ErgoDecoderLayer(nn.Module):
    def __init__(self, config: ErgoConfig, layer_idx: int):
        super().__init__()
        H, eps, f32 = config.hidden_size, config.rms_norm_eps, torch.float32
        self.layer_idx = layer_idx
        self.dtype = config.torch_dtype
        self.input_layernorm = Gemma3RMSNorm(H, eps, f32)
        self.post_attention_layernorm = Gemma3RMSNorm(H, eps, f32)
        self.pre_feedforward_layernorm = Gemma3RMSNorm(H, eps, f32)
        self.post_feedforward_layernorm = Gemma3RMSNorm(H, eps, f32)
        if os.environ.get("ERGO_GATE_PRECOMPUTE", "1") == "1":
            self.attn_gate = nn.Parameter(torch.zeros(2, H, dtype=f32))
            self.ffn_gate = nn.Parameter(torch.zeros(2, H, dtype=f32))
            set_weight_loader(self.attn_gate, _gate_coeffs_loader())
            set_weight_loader(self.ffn_gate, _gate_coeffs_loader())
        else:
            self.attn_gate = nn.Parameter(torch.zeros(H, dtype=f32))
            self.ffn_gate = nn.Parameter(torch.zeros(H, dtype=f32))
        self.self_attn = ErgoAttention(config, layer_idx=layer_idx)
        self.mlp = ErgoDenseBlock(config) if config.is_dense(layer_idx) else ErgoMoE(config)

    def forward(self, hidden_states, positions, position_embeddings, attn_mask=None, attn_metadata=None, kv_writeback=None):
        m = attn_metadata[f"layers.{self.layer_idx}.self_attn"]
        is_decode = m["max_query_len"] <= m["decode_token_threshold"]
        residual = hidden_states  # fp32
        h = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states).to(self.dtype),
            positions=positions,
            position_embeddings=position_embeddings,
            attn_mask=attn_mask,
            attn_metadata=attn_metadata,
            kv_writeback=kv_writeback,
        )
        _d = _DBG.get("d")
        if _d is not None and self.layer_idx == 0:
            _d["l0_attn"] = h.detach().clone()
            _d["l0_attn_in"] = self.input_layernorm(hidden_states).to(self.dtype).detach().clone()
            _d["l0_meta"] = {k: (v.tolist() if torch.is_tensor(v) and v.numel() < 600 else (tuple(v.shape) if torch.is_tensor(v) else v)) for k, v in m.items()}
            _d["l0_qkv_w"] = self.self_attn.qkv_proj_weight.detach().clone()
        h = self.post_attention_layernorm(h.float())
        hidden_states = _residual_gate(self.attn_gate, h, residual)
        residual = hidden_states
        mi = self.pre_feedforward_layernorm(hidden_states).to(self.dtype)
        h = self.mlp(mi, is_decode=is_decode)
        if _d is not None and self.layer_idx == 0:
            _d["l0_mlp_in"] = mi.detach().clone()
            _d["l0_mlp_out"] = h.detach().clone()
        h = self.post_feedforward_layernorm(h.float())
        return _residual_gate(self.ffn_gate, h, residual)


# =============================================================================
# Section 6: Backbone
# =============================================================================


class ErgoModel(nn.Module):
    def __init__(self, config: ErgoConfig):
        super().__init__()
        self.config = config
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        self.kv_ptr_group_of = None
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=torch.float32,
            tp_group=self.tp_group.device_group,
        )
        self.layers = nn.ModuleList([ErgoDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = Gemma3RMSNorm(config.hidden_size, config.rms_norm_eps, torch.float32)
        self.rotary_emb = ErgoRotaryEmbedding(config)
        self.sliding_probe_layer, self.global_probe_layer = _resolve_schedule_probe_layers(config)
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

    def forward(self, input_ids, positions, attn_metadata=None, rank=None, inputs_embeds=None, is_token_ids=None):
        m0 = attn_metadata["layers.0.self_attn"]
        is_prefill = m0["max_query_len"] > m0["decode_token_threshold"]
        hidden_states = self.embed_tokens(input_ids, scatter_tokens=is_prefill, rank=rank).float()
        dtype = self.config.torch_dtype
        rope = self.rotary_emb(positions, device=hidden_states.device, dtype=dtype)

        sliding_mask = global_mask = None
        if not is_prefill:
            sliding_mask, global_mask = _precompute_decode_attn_masks(
                config=self.config,
                attn_metadata=attn_metadata,
                positions=positions,
                num_q_heads_per_rank=self.layers[0].self_attn.num_attention_heads_per_rank,
                sliding_probe_layer=self.sliding_probe_layer,
                num_kv_heads_per_rank=self.layers[0].self_attn.num_key_value_heads_per_rank,
                global_probe_layer=self.global_probe_layer,
            )
        if is_prefill:
            coalesce = os.environ.get("GEMMA3_PREFILL_KV_COALESCE", "1") == "1"
        else:
            coalesce = os.environ.get("GEMMA3_KV_COALESCE", "1") == "1"
        kv_writeback = [] if coalesce else None
        if not is_prefill:
            attn_metadata["_g3_kv_chain"] = {}

        _dump = os.environ.get("ERGO_DEBUG_DUMP") if is_prefill else None
        if _dump:
            _dbg = {"embed": hidden_states.detach().clone(), "positions": positions.detach().clone()}
            _DBG["d"] = _dbg
        aux_hidden_states = []
        aux_layers = getattr(self, "aux_hidden_state_layers", ())
        for layer in self.layers:
            if layer.layer_idx in aux_layers:
                # speculative decoding (DSpark / DFlash / Eagle3): the INPUT of this layer = output of the previous
                aux_hidden_states.append(hidden_states.to(dtype))
            sliding = layer.self_attn.is_sliding
            hidden_states = layer(
                hidden_states,
                positions=positions,
                position_embeddings=rope["sliding" if sliding else "global"],
                attn_mask=sliding_mask if sliding else global_mask,
                attn_metadata=attn_metadata,
                kv_writeback=kv_writeback,
            )

            if _dump:
                _dbg[f"layer{layer.layer_idx}"] = hidden_states.detach().clone()

        if _dump:
            import itertools

            _n = next(i for i in itertools.count() if not os.path.exists(f"{_dump}/prefill_{i}.pt"))
            torch.save(_dbg, f"{_dump}/prefill_{_n}.pt")
            _DBG.pop("d", None)
        if not is_prefill:
            attn_metadata.pop("_g3_kv_chain", None)
        if kv_writeback:
            _coalesce_kv_writes(kv_writeback, self.kv_ptr_group_of)

        # HF casts the final-norm output to the LM-head weight dtype (bf16) before the logits matmul.
        hidden_states = self.norm(hidden_states).to(dtype)
        if is_prefill and self.world_size > 1:
            hidden_states = self.tp_group.all_gather(hidden_states, dim=0)
            aux_hidden_states = [self.tp_group.all_gather(a, dim=0) for a in aux_hidden_states]
        return hidden_states, aux_hidden_states


# =============================================================================
# Section 7: LM head + weight loading
# =============================================================================


try:
    torch.matmul(torch.ones(1, 2, dtype=torch.bfloat16), torch.ones(2, 1, dtype=torch.bfloat16), out_dtype=torch.float32)
    _HAS_OUT_DTYPE = True
except Exception:  # noqa: BLE001
    _HAS_OUT_DTYPE = False


class _FP32OutLMHead(neuron_nn.ColumnParallelLinear):
    """bf16 operands, fp32 logits (HF ErgoLinearWithFP32Output)."""

    def forward(self, x):
        if os.environ.get("ERGO_LM_HEAD_WT", "1") == "1":
            # weight kept transposed [H, V/TP]: x @ WT lowers with x as the moving operand
            local_output = torch.matmul(x.to(self.weight.dtype), self.weight).float()
        elif os.environ.get("ERGO_LM_HEAD_BF16_MM", "0") == "1":
            # bf16 operands, fp32 PSUM accumulation; avoids re-casting the [V/TP, H] weight to fp32 every step.
            # bf16 x bf16 on TensorE accumulates in fp32 PSUM; the bf16 result is rounded once on eviction.
            local_output = F.linear(x.to(self.weight.dtype), self.weight).float()
        else:
            local_output = F.linear(x.to(self.weight.dtype).float(), self.weight.float())
        if self.tp_size == 1 or not self.gather_output:
            return local_output
        from torch.distributed._functional_collectives import all_gather_tensor

        return all_gather_tensor(local_output, gather_dim=1, group=self.tp_group)


from vllm_neuron.vllm.spec_decode.decorator import async_speculative_decoding  # noqa: E402


from vllm.model_executor.models.interfaces import SupportsEagle3  # noqa: E402


@async_speculative_decoding
class ErgoForCausalLM(Gemma3ForCausalLM, SupportsEagle3):
    is_text_generation_model = True

    def __init__(self, config: ErgoConfig | None = None, *, vllm_config=None, prefix: str = ""):
        nn.Module.__init__(self)
        if config is None:
            raise TypeError("Build the Ergo model with ErgoForCausalLM.from_configs(hf_config, neuron_config)")
        self.config = config
        self.model = ErgoModel(config)
        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.rank = self.tp_group.rank_in_group
        nc = config.neuron_config
        self.on_device_sampling_config = nc.on_device_sampling_config if nc else None
        self._gather_logits = (nc is not None and nc.max_logprobs != 0) or (
            nc is not None and nc.debug_logits_dir is not None
        )
        lm_cls = _FP32OutLMHead if os.environ.get("ERGO_LM_HEAD_FP32", "1") == "1" else neuron_nn.ColumnParallelLinear
        self.lm_head = lm_cls(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=not self.on_device_sampling_config,
            tp_group=self.tp_group.device_group,
        )
        if os.environ.get("ERGO_LM_HEAD_WT", "1") == "1":
            vs = config.vocab_size // self.world_size
            self.lm_head.weight = nn.Parameter(torch.empty(config.hidden_size, vs, dtype=config.torch_dtype),
                                               requires_grad=False)
            set_weight_loader(
                self.lm_head.weight,
                SafetensorsWeightLoader(transform=lambda s, r: s[0][r * vs:(r + 1) * vs, :].t().contiguous()),
            )
        else:
            set_weight_loader(
                self.lm_head.weight,
                sharding_weight_loader(
                    shard_dim=0,
                    shard_size=config.vocab_size // self.world_size,
                    num_shards=self.world_size,
                    is_storage_transposed=False,
                ),
            )
        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(self.on_device_sampling_config, process_group=self.tp_group.device_group)
        logger.info("Ergo config: %s", config.summary())

    def bind_kv_cache(self, kv_caches):
        """Bind as Gemma3, then zero every KV storage once (ERGO_ZERO_KV=1, default).

        Freshly allocated cache blocks hold whatever was in HBM. The decode kernel reads whole blocks and masks
        scores, but a masked slot with NaN in V still poisons P @ V (0 * NaN = NaN) -> NaN logits -> <pad>.
        """
        super().bind_kv_cache(kv_caches)
        if os.environ.get("ERGO_ZERO_KV", "1") != "1":
            return
        seen = set()
        n = 0
        for kv in kv_caches.values():
            for t in kv:
                key = (t.data_ptr(), t.numel())
                if key in seen:
                    continue
                seen.add(key)
                try:
                    with torch.no_grad():
                        t.copy_(torch.zeros(t.shape, dtype=t.dtype, device="cpu").to(t.device))
                    n += 1
                except RuntimeError as e:
                    logger.warning("Ergo: could not zero a KV storage (%s); continuing", e)
        logger.info("Ergo: zeroed %d KV cache storages", n)

    def compiler_args_for(self, graph_type, example_inputs, base):
        """ERGO_MAX_INSTRUCTIONS=<n>: raise neuronx-cc's instruction limit (NCC_EVRF007 at 10M by default).

        The torch MXFP4 dequant of 64 layers x E_local experts exceeds 10M instructions.
        """
        args = list(base)
        lim = os.environ.get("ERGO_MAX_INSTRUCTIONS")
        if lim:
            args.append(f"--internal-max-instruction-limit={int(lim)}")
        return args

    # vLLM interface stubs (the Neuron runner calls forward(); these satisfy registry inspection).
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        raise NotImplementedError

    @classmethod
    def from_configs(cls, hf_config: PretrainedConfig, neuron_config: NeuronConfig | None = None, **kwargs):
        cls._validate_prefill_config()
        return cls(ErgoConfig.from_configs(hf_config, neuron_config))

    @staticmethod
    def _validate_prefill_config() -> None:
        """Reject a chunked prefill that would run without segmented prefill.

        Without segmented prefill a prefill step attends only to its own tokens, so a prompt that prefills in more
        than one step would silently ignore its earlier steps. vllm-neuron turns segmented prefill off for an FP8
        KV cache without the packed layout (the segmented kernel cannot read an unpacked FP8 K cache), so with
        ``--kv-cache-dtype fp8`` every prompt must prefill in one step (``max_num_batched_tokens >=
        max_model_len``)."""
        try:
            from vllm.config import get_current_vllm_config_or_none

            from vllm_neuron.utils.bucket_utils import segmented_prefill_enabled
        except ImportError:  # pragma: no cover - older plugin
            return
        vc = get_current_vllm_config_or_none()
        if vc is None or vc.model_config is None:
            return  # unit tests without a vLLM config
        budget = vc.scheduler_config.max_num_batched_tokens
        mml = vc.model_config.max_model_len
        if budget >= mml:
            return
        nc = (vc.additional_config or {}).get("neuron_config") or {}
        cache_dtype = vc.cache_config.cache_dtype
        if segmented_prefill_enabled(nc, budget, mml, cache_dtype):
            return
        fp8 = str(cache_dtype).startswith("fp8")
        raise ValueError(
            f"max_num_batched_tokens ({budget}) is below max_model_len ({mml}), so a long prompt prefills in more "
            f"than one step, but segmented prefill is off (cache dtype {cache_dtype!r}). Ergo would then attend only "
            "to the tokens of each step. "
            + ("With an FP8 KV cache set max_num_batched_tokens >= max_model_len (single-step prefill), or use "
               "--kv-cache-dtype auto." if fp8 else
               "Set max_num_batched_tokens to 512, 1024, 2048, 4096 or 8192, or at least max_model_len.")
        )

    def _build_weight_mappings(self) -> dict:
        m: dict = {
            "model.embed_tokens.weight": "tok_embeddings.weight",
            "model.norm.weight": "norm.weight",
            "lm_head.weight": "output.weight",
        }
        for i, layer in enumerate(self.model.layers):
            src, dst = f"layers.{i}", f"model.layers.{i}"
            m[f"{dst}.input_layernorm.weight"] = f"{src}.attention_norm.weight"
            m[f"{dst}.post_attention_layernorm.weight"] = f"{src}.post_attention_norm.weight"
            m[f"{dst}.pre_feedforward_layernorm.weight"] = f"{src}.ffn_norm.weight"
            m[f"{dst}.post_feedforward_layernorm.weight"] = f"{src}.post_ffn_norm.weight"
            m[f"{dst}.attn_gate"] = f"{src}.post_attention_residual.scale"
            m[f"{dst}.ffn_gate"] = f"{src}.post_ffn_residual.scale"
            _fo = getattr(layer.self_attn, "fp8_only", False)
            if not getattr(layer.self_attn, "qkv_oi", False) and not _fo:
                m[f"{dst}.self_attn.qkv_proj_weight"] = f"{src}.attention.wqkv.weight"
            if not _fo:
                m[f"{dst}.self_attn.o_proj_weight"] = f"{src}.attention.wo.weight"
            if getattr(layer.self_attn, "qkv_oi", False):
                m[f"{dst}.self_attn.decode_qkv_weight"] = f"{src}.attention.wqkv.weight"
                m[f"{dst}.self_attn.decode_qkv_scale"] = f"{src}.attention.wqkv.weight"
            if getattr(layer.self_attn, "attn_fp8", False):
                m[f"{dst}.self_attn.decode_qkv_weight"] = f"{src}.attention.wqkv.weight"
                m[f"{dst}.self_attn.decode_qkv_scale"] = f"{src}.attention.wqkv.weight"
                m[f"{dst}.self_attn.decode_o_weight"] = f"{src}.attention.wo.weight"
                m[f"{dst}.self_attn.decode_o_scale"] = f"{src}.attention.wo.weight"
            m[f"{dst}.self_attn.q_norm.weight"] = f"{src}.attention.q_norm.weight"
            m[f"{dst}.self_attn.k_norm.weight"] = f"{src}.attention.k_norm.weight"
            ff = f"{src}.feed_forward"
            if isinstance(layer.mlp, ErgoDenseBlock):
                m[f"{dst}.mlp.mlp.up_w"] = f"{ff}.up.weight"
                m[f"{dst}.mlp.mlp.down_w"] = f"{ff}.down.weight"
                m[f"{dst}.mlp.mlp.up_s"] = f"{ff}.up.weight"
                m[f"{dst}.mlp.mlp.down_s"] = f"{ff}.down.weight"
            else:
                m[f"{dst}.mlp.router_weight"] = f"{ff}.gate_kernel"
                m[f"{dst}.mlp.router_bias"] = f"{ff}.router_bias"
                m[f"{dst}.mlp.up"] = f"{ff}.up_proj"
                m[f"{dst}.mlp.down"] = f"{ff}.down_proj"
                m[f"{dst}.mlp.up_s"] = f"{ff}.up_proj"
                m[f"{dst}.mlp.down_s"] = f"{ff}.down_proj"
                m[f"{dst}.mlp.up_sc"] = f"{ff}.up_proj_scale"
                m[f"{dst}.mlp.down_sc"] = f"{ff}.down_proj_scale"
                if getattr(layer.mlp, "mx_kernel", False) and layer.mlp.mx:
                    for nm, key in (("up", "up_proj"), ("down", "down_proj")):
                        m[f"{dst}.mlp.{nm}"] = [f"{ff}.{key}", f"{ff}.{key}_scale"]
                        m[f"{dst}.mlp.{nm}_sc"] = [f"{ff}.{key}", f"{ff}.{key}_scale"]
                m[f"{dst}.mlp.expert_norm"] = f"{ff}.expert_output_norm.scale"
                m[f"{dst}.mlp.shared.up_w"] = f"{ff}.shared_up_proj"
                m[f"{dst}.mlp.shared.down_w"] = f"{ff}.shared_down_proj"
                m[f"{dst}.mlp.shared.up_s"] = f"{ff}.shared_up_proj"
                m[f"{dst}.mlp.shared.down_s"] = f"{ff}.shared_down_proj"
                m[f"{dst}.mlp.shared_norm"] = f"{ff}.shared_expert_output_norm.scale"
        return m

    def load_weights(self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None) -> None:
        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
        params = dict(self.named_parameters())
        result = checkpoint.load_sharded_pipelined(
            self.rank,
            self.world_size,
            self,
            self._build_weight_mappings(),
            device,
            dtype_override={k: p.dtype for k, p in params.items()},
            strict=False,
        )
        missing = list(result.missing_keys or [])
        n = len(self.model.layers)

        mx = any(getattr(l.mlp, "mx", False) for l in self.model.layers)

        def _ignored(k: str) -> bool:
            if not mx and k.endswith("_proj_scale"):
                return True
            parts = k.split(".")
            return len(parts) > 1 and parts[0] == "layers" and parts[1].isdigit() and int(parts[1]) >= n

        unexpected = [k for k in (result.unexpected_keys or []) if not _ignored(k)]
        if missing or unexpected:
            raise RuntimeError(
                f"Ergo weights do not match the checkpoint: missing params {missing[:10]} ({len(missing)}), "
                f"unused checkpoint keys {unexpected[:10]} ({len(unexpected)})"
            )
        sd = result.state_dict
        for k, t in sd.items():
            want = params[k].dtype
            if t.dtype != want:
                sd[k] = t.to(want)
        self.load_state_dict(sd, strict=False, assign=True)
        if os.environ.get("ERGO_DEBUG_LOAD"):
            bad = [k for k, t in sd.items() if t.is_floating_point() and not torch.isfinite(t.float()).all()]
            logger.warning("Ergo load: %d tensors, non-finite in %s", len(sd), bad[:10])
            for k, p in self.named_parameters():
                if p.is_floating_point() and not torch.isfinite(p.float()).all():
                    logger.warning("Ergo load: param %s non-finite after load_state_dict", k)
