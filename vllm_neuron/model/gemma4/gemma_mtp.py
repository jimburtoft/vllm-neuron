# SPDX-License-Identifier: Apache-2.0
"""
Gemma4 Assistant (MTP draft head) — Neuron Implementation
=========================================================

This is the Multi-Token-Prediction (MTP) draft / assistant head for Gemma4
speculative decoding. It is NOT a standalone LM: it pairs with the full target
model (e.g. ``google/gemma-4-31B-it``) and drafts tokens by consuming the
target's hidden state and re-using the target's KV cache.

Ported to faithfully mirror the HuggingFace reference:
  transformers/models/gemma4_assistant/modeling_gemma4_assistant.py
  transformers/models/gemma4/modeling_gemma4.py   (inner Gemma4TextModel)

Structure (all verified against the checkpoint's 48 weight keys):
  Gemma4AssistantForCausalLM
    - pre_projection : Linear(2 * backbone_hidden_size -> hidden_size, no bias)
    - model (Gemma4AssistantModel): 4 decoder layers + final norm
    - post_projection: Linear(hidden_size -> backbone_hidden_size, no bias)
    - lm_head        : Linear(hidden_size -> vocab_size, no bias) — TIED to embed_tokens

Each decoder layer:
    - self_attn: q_proj + q_norm + o_proj ONLY. K,V are read AS-IS from the
      target model's ``shared_kv_states`` (KV sharing — all layers are shared
      because num_kv_shared_layers == num_hidden_layers). No k/v projections.
    - MLP: GeGLU (gelu_pytorch_tanh), 4 RMSNorms, per-layer ``layer_scalar``.

Layer types: [sliding, sliding, sliding, full]. Sliding layers use head_dim=256,
16 KV heads, RoPE theta=10000 (full rotation). The full layer uses head_dim=512,
4 KV heads (attention_k_eq_v), RoPE theta=1e6, partial_rotary_factor=0.25.
Attention scaling = 1.0 (no 1/sqrt(head_dim)). Attention is BIDIRECTIONAL over
the backbone cache; masks are supplied externally.

TWO BUILDS live in this file, selected by whether a TP group exists:
  * world_size == 1 (CPU equivalence / standalone): plain ``nn.Linear``, no NKI
    kernels, so it traces to Neuron via XLA and compares directly against the HF
    reference. The structural tests assert this shape.
  * world_size > 1 (the served path): raw per-rank sharded Q/O parameters, a
    TP-sharded MLP and vocab-parallel lm_head, paged-KV decode against the TARGET's
    cache through decomposed torch attention over a pre-gathered KV slice.
"""

import logging
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig

from vllm_neuron import envs
from vllm_neuron.model.neuron_config import NeuronConfig
import vllm_neuron.nn as nxdi_nn
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.weight_loader import (
    set_weight_loader,
    sharding_weight_loader,
)

from .config import Gemma4AssistantConfig

logger = logging.getLogger(__name__)


# VLLM_NEURON_GEMMA4_MTP_HOIST_SAMPLING=0 restores the un-hoisted full-T initial pass for A/B.
# It is an EQUIVALENT refactor (see the derivation in
# ``Gemma4AssistantForCausalLM.forward``), so the knob exists to attribute perf, not to
# choose semantics.
_MTP_HOIST_SAMPLING = envs.VLLM_NEURON_GEMMA4_MTP_HOIST_SAMPLING == "1"


# =============================================================================
# Section 0: Pure-torch building blocks (RMSNorm + proportional RoPE).
#
# These are inlined (rather than imported from ``.model``) so the assistant
# stays standalone: the target-model module pulls in NKI decode kernels that are
# unnecessary here and not always importable. The math is identical to the
# target model's Gemma4RMSNorm / Gemma4RotaryEmbedding, which in turn matches
# the HuggingFace gemma4 reference.
# =============================================================================


class Gemma4RMSNorm(nn.Module):
    """Standard RMSNorm with learnable weight (weight * normed), float32 reduce."""

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class Gemma4RotaryEmbedding(nn.Module):
    """Per-layer proportional RoPE.

    Non-rotary (NoPE) dimensions get zero-frequency entries (cos=1, sin=0) so
    they pass through unchanged. inv_freq denominator is always head_dim. This
    matches HuggingFace's ``_compute_proportional_rope_parameters`` exactly.
    """

    def __init__(self, head_dim: int, rope_theta: float, partial_rotary_factor: float):
        super().__init__()
        self.rope_theta = rope_theta
        self.head_dim = head_dim
        self.partial_rotary_factor = partial_rotary_factor
        self.rope_angles = int(partial_rotary_factor * head_dim // 2)
        self.nope_angles = head_dim // 2 - self.rope_angles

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
            return torch.cat(
                [
                    inv_freq_rotated,
                    torch.zeros(self.nope_angles, dtype=torch.float, device=device),
                ]
            )
        return inv_freq_rotated

    def forward(
        self, position_ids: torch.Tensor, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self._compute_inv_freq(device)  # [head_dim//2]
        inv_freq_expanded = inv_freq[:, None]  # [head_dim//2, 1]
        positions_expanded = position_ids[None, :].float()  # [1, T]
        freqs = (inv_freq_expanded @ positions_expanded).transpose(
            0, 1
        )  # [T, head_dim//2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, head_dim]
        return emb.cos().to(dtype=dtype), emb.sin().to(dtype=dtype)


# =============================================================================
# Section 1: MLP (GeGLU — gelu_pytorch_tanh), no TP.
# =============================================================================

# torch_neuronx (redirected to libtorch_neuronx_lite) monkey-patches F.gelu /
# nn.GELU with a C extension whose autograd Function.apply() rejects keyword
# arguments, so torch.compile(backend="vllm_neuron") cannot trace F.gelu(...,
# approximate="tanh") — it fails with "apply() takes no keyword arguments".
# We provide an explicit tanh-approximate GELU (the exact formula HF uses for
# gelu_pytorch_tanh) decorated with @torch.compiler.allow_in_graph so Dynamo
# treats it as an opaque, traceable op and never touches the patched C ext.
# (Mirrors the erf-based workaround in model/qwen3_vl/vision_encoder_bf16.py.)
_GELU_TANH_C0 = 0.7978845608028654  # sqrt(2/pi)


@torch.compiler.allow_in_graph
def _gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """tanh-approximate GELU, traceable by torch.compile on Neuron.

    0.5 * x * (1 + tanh( sqrt(2/pi) * (x + 0.044715 * x^3) ))
    Matches torch.nn.functional.gelu(x, approximate="tanh") / HF
    gelu_pytorch_tanh bit-for-bit in float math.
    """
    return 0.5 * x * (1.0 + torch.tanh(_GELU_TANH_C0 * (x + 0.044715 * x * x * x)))


class Gemma4AssistantMLP(nn.Module):
    """Dense SwiGLU/GeGLU MLP: down(gelu_tanh(gate(x)) * up(x)). No bias.

    TENSOR-PARALLEL over ``intermediate_size`` when a TP group exists.

    WHY. As plain ``nn.Linear`` this MLP was FULLY REPLICATED: every one of the 16 ranks
    held and streamed the same weights and redid the same matmuls. Per drafter step that is
    **201.3 MB of weights and 38.65 GFLOP recomputed identically on every rank**
    (4 layers x 3 x 1024 x 8192, bf16), for a drafter whose whole decode is ~5.1 ms and
    which is descriptor/DMA-bound rather than flops-bound. Sharding the intermediate dim
    cuts both by TP: ~12.6 MB and ~2.4 GFLOP per rank.

    This is the same lever, and the same layer classes, as the drafter ``lm_head`` vocab
    shard (B3) further down this file -- which was worth +4.6% on its own.

    LAYOUT. gate/up are column-parallel (shard ``out_features`` = intermediate), so each
    rank produces its own ``I/TP`` slice of the gated activation; down is row-parallel
    (shard ``in_features``), consuming that slice and all-reducing the ``hidden_size``
    result. The elementwise ``gelu(gate) * up`` is pointwise along the sharded dim, so it
    needs no communication -- ONE all-reduce per MLP, in down_proj. ``8192 % 16 == 0``, and
    RowParallelLinear/ColumnParallelLinear assert divisibility anyway.

    ``world_size == 1`` (CPU equivalence / standalone) keeps plain ``nn.Linear`` so the
    equivalence harness and the structural tests that assert
    ``mlp.gate_proj``/``up_proj``/``down_proj`` are ``nn.Linear`` continue to hold; the
    parallel classes also degrade to a local matmul at tp_size 1, but keeping the original
    types avoids perturbing that path at all.
    """

    def __init__(self, config: Gemma4AssistantConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size

        try:
            from vllm.distributed.parallel_state import get_tp_group

            tp_group = get_tp_group()
            self.world_size = tp_group.world_size
            device_group = tp_group.device_group
        except Exception:
            self.world_size = 1
            device_group = None

        # VLLM_NEURON_GEMMA4_MTP_SHARD_MLP=0 restores the replicated MLP for A/B. Read here, at
        # CONSTRUCTION time, which is safe -- unlike an env read inside a traced forward.
        _shard_enabled = envs.VLLM_NEURON_GEMMA4_MTP_SHARD_MLP == "1"
        self.tp_sharded = self.world_size > 1 and _shard_enabled
        if not self.tp_sharded:
            self.gate_proj = nn.Linear(
                self.hidden_size,
                self.intermediate_size,
                bias=False,
                dtype=config.torch_dtype,
            )
            self.up_proj = nn.Linear(
                self.hidden_size,
                self.intermediate_size,
                bias=False,
                dtype=config.torch_dtype,
            )
            self.down_proj = nn.Linear(
                self.intermediate_size,
                self.hidden_size,
                bias=False,
                dtype=config.torch_dtype,
            )
            return

        # Column-parallel gate/up: each rank owns intermediate_size / TP columns.
        # gather_output=False keeps the activation sharded so down_proj can consume it
        # directly -- gathering here would defeat the point and add a collective.
        self.gate_proj = nxdi_nn.ColumnParallelLinear(
            self.hidden_size,
            self.intermediate_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=False,
            tp_group=device_group,
        )
        self.up_proj = nxdi_nn.ColumnParallelLinear(
            self.hidden_size,
            self.intermediate_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=False,
            tp_group=device_group,
        )
        # Row-parallel down: input already sharded (input_is_parallel=True), so this
        # contributes a partial sum over its slice and all-reduces to the full hidden dim.
        self.down_proj = nxdi_nn.RowParallelLinear(
            self.intermediate_size,
            self.hidden_size,
            bias=False,
            input_is_parallel=True,
            dtype=config.torch_dtype,
            tp_group=device_group,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Identical expression in both modes; in the sharded mode every tensor between the
        # projections is the local I/TP slice and down_proj performs the all-reduce.
        return self.down_proj(_gelu_tanh(self.gate_proj(x)) * self.up_proj(x))


# =============================================================================
# Section 2: Attention — Q-projection only; K/V come from the backbone cache.
# =============================================================================


class Gemma4AssistantAttention(nn.Module):
    """KV-shared attention: only Q is projected here; K,V are supplied by the
    target model via ``shared_kv_states`` (already RoPE'd + normed by the
    backbone). scaling = 1.0. Bidirectional over the backbone cache."""

    def __init__(self, config: Gemma4AssistantConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.dtype = config.torch_dtype
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.is_global = config.is_global_layer(layer_idx)
        self.layer_type = "full_attention" if self.is_global else "sliding_attention"

        self.head_dim = config.get_layer_head_dim(layer_idx)
        self.num_key_value_heads = config.get_layer_num_kv_heads(layer_idx)
        self.scaling = 1.0

        # Sliding window: only for SWA layers (mirrors the target
        # Gemma4Attention). The drafter READS the target's paged cache, so its
        # verify mask must apply the SAME per-query causal + sliding-window
        # constraint the target uses (model.py:_forward_decode_sdpa); global
        # layers attend the full context.
        self.sliding_window = config.sliding_window if not self.is_global else None

        # -- TP head sharding (mirrors target Gemma4Attention.__init__) --------
        # The drafter READS the target's per-rank KV cache, so its Q heads and
        # GQA groups must be sharded exactly the way the target shards them.
        # get_tp_group() is only valid once vLLM's parallel state is initialized
        # (on the worker / device run). The standalone CPU-equivalence path never
        # initializes it, so we degrade cleanly to world_size==1 there — which
        # keeps the plain nn.Linear q_proj/o_proj the equivalence harness + the
        # committed structural test rely on.
        try:
            from vllm.distributed.parallel_state import get_tp_group

            self.tp_group = get_tp_group()
            self.world_size = self.tp_group.world_size
            self.rank = self.tp_group.rank_in_group
        except Exception:
            self.tp_group = None
            self.world_size = 1
            self.rank = 0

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

        q_size = self.num_attention_heads_per_rank * self.head_dim
        o_proj_in_features = (
            self.num_attention_heads * self.head_dim
        ) // self.world_size

        self.q_norm = Gemma4RMSNorm(self.head_dim, config.rms_norm_eps, self.dtype)

        # Only Q projection + Q norm + O projection exist in the drafter (no k/v
        # proj — K,V are read from the target's cache).
        if self.world_size == 1:
            # Equivalence / standalone path: plain nn.Linear (unchanged). The
            # committed test asserts ``hasattr(attn, 'q_proj'/'o_proj')``.
            self.q_proj = nn.Linear(
                self.hidden_size,
                self.num_attention_heads * self.head_dim,
                bias=False,
                dtype=self.dtype,
            )
            self.o_proj = nn.Linear(
                self.num_attention_heads * self.head_dim,
                self.hidden_size,
                bias=False,
                dtype=self.dtype,
            )
        else:
            # TP path: raw per-rank sharded parameters (storage-transposed),
            # mirroring the target's qkv_proj_weight/o_proj_weight layout so the
            # same weight loaders can shard Q/O identically. Q is column-parallel
            # (sharded on the head dim); O is row-parallel (all-reduced).
            self.q_proj_weight = nn.Parameter(
                torch.empty(self.hidden_size, q_size, dtype=self.dtype)
            )
            self.o_proj_weight = nn.Parameter(
                torch.empty(o_proj_in_features, self.hidden_size, dtype=self.dtype)
            )
            self._setup_weight_loaders(q_size, o_proj_in_features)

        rope_theta = config.get_layer_rope_theta(layer_idx)
        partial_rotary_factor = config.get_layer_partial_rotary_factor(layer_idx)
        self.rotary_emb = Gemma4RotaryEmbedding(
            self.head_dim, rope_theta, partial_rotary_factor
        )

        # KV-shared runtime path (M4): these point at the TARGET model's paged
        # KV cache tensors, installed by Gemma4AssistantForCausalLM.bind_kv_cache
        # (drafter has no k/v proj, so it never writes — read-only alias). Left
        # None until bind_kv_cache runs. ``kv_block_size`` is the target layer's
        # own block size when the runner binds the canonical layout of a pooled
        # buffer; the reads then reshape it to this layer's layout in forward.
        self.kv_block_size = None
        self.k_cache = None
        self.v_cache = None
        # FP8 dequant scales, also aliased from the target layer when present.
        self.k_scale_float = None
        self.v_scale_float = None

    def _setup_weight_loaders(self, q_size: int, o_proj_in_features: int) -> None:
        """Attach per-rank shard loaders to the TP Q/O params (world_size > 1).

        Mirrors the target ``Gemma4Attention._setup_weight_loaders`` but Q-only:
        the drafter has no k/v proj, so instead of ``fused_qkv_weight_loader`` we
        shard q_proj as a plain column-parallel weight along the head dim. The
        checkpoint stores both projections transposed relative to the parameter
        (``is_storage_transposed=True``), identical to the target.
        """
        # q_proj: checkpoint [num_heads*head_dim, hidden] -> param [hidden, q_size].
        # Shard the head dim (param dim 1); with transposed storage that maps to
        # checkpoint dim 0.
        set_weight_loader(
            self.q_proj_weight,
            sharding_weight_loader(
                shard_dim=1,
                shard_size=q_size,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )
        # o_proj: checkpoint [hidden, num_heads*head_dim] -> param
        # [o_proj_in_features, hidden]. Row-parallel: shard the input (head) dim.
        set_weight_loader(
            self.o_proj_weight,
            sharding_weight_loader(
                shard_dim=0,
                shard_size=o_proj_in_features,
                num_shards=self.world_size,
                is_storage_transposed=True,
            ),
        )

    def _cache_view(self, cache: torch.Tensor) -> torch.Tensor:
        """This layer's [N, nkh, block, head_dim] view of the bound target cache.

        The target binds the canonical layout of a pooled buffer (the sliding
        layout) to its global layer too. Reshape it here, inside the traced
        forward, as the target's Gemma4Attention does.
        """
        nkh = self.num_key_value_heads_per_rank
        if self.kv_block_size is None or tuple(cache.shape[1:]) == (
            nkh,
            self.kv_block_size,
            self.head_dim,
        ):
            return cache
        return cache.view(-1, nkh, self.kv_block_size, self.head_dim)

    def gather_paged_kv(
        self, attn_metadata: dict, layer_name: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather this layer's [B, nkh, S_ctx, head_dim] K/V from the target's paged cache.

        Extracted so ``propose()`` can do it ONCE per step instead of once per K-step
        iteration; ``forward_paged`` runs the identical code when no pre-gather is supplied,
        so there is a single implementation and the two paths cannot drift.
        """
        meta = attn_metadata[layer_name]
        block_size = meta["block_size"]
        max_blocks_per_seq = meta["max_blocks_per_seq"]
        block_table = meta["block_table_tensor"]
        B = block_table.shape[0]
        nkh = self.num_key_value_heads_per_rank
        S_ctx = max_blocks_per_seq * block_size

        if os.environ.get("VLLM_NEURON_GEMMA4_FP8_PACKED_K", "0") != "0":
            raise ValueError("VLLM_NEURON_GEMMA4_FP8_PACKED_K=1 is not supported with the Gemma MTP drafter")
        flat_indices = torch.clamp(block_table.reshape(-1), min=0)
        k_blocks = torch.index_select(self._cache_view(self.k_cache), 0, flat_indices)
        v_blocks = torch.index_select(self._cache_view(self.v_cache), 0, flat_indices)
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
        return k_gathered, v_gathered

    def forward_paged(
        self,
        hidden_states: torch.Tensor,  # [T, H] flat (T = B * S_decode)
        positions: torch.Tensor,  # [T]
        attn_metadata: dict,
        layer_name: str,
        gathered_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Runtime KV-shared attention: Q-only projection here; K/V are READ
        from the target's paged cache (``self.k_cache``/``self.v_cache``,
        aliased in bind_kv_cache). Mirrors the target's decode gather
        (``model.py`` forward_decode Step 6/7) but performs NO cache write —
        the drafter has no k/v projections.

        Bring-up path: TP=1, single-token decode (n_predict=1).
        """
        meta = attn_metadata[layer_name]
        block_size = meta["block_size"]
        max_blocks_per_seq = meta["max_blocks_per_seq"]
        block_table = meta["block_table_tensor"]
        # For SWA layers the runner trims the block table to the window and
        # passes the per-seq offset (= start_block * block_size); the gathered
        # slot i then holds ABSOLUTE position (offset + i). Global layers have
        # no trim (offset absent / 0).
        swa_kv_pos_offset = meta.get("swa_kv_pos_offset")

        B = block_table.shape[0]
        T, _ = hidden_states.shape
        S_decode = T // B
        assert T == B * S_decode

        hidden_states = hidden_states.to(self.dtype)
        # Per-rank head counts: the target's KV cache is stored per-rank, so the
        # drafter's Q heads + GQA groups are sharded the same way (world_size==1
        # on the equivalence path leaves these equal to the full counts).
        nh = self.num_attention_heads_per_rank
        nkh = self.num_key_value_heads_per_rank

        # Q projection + per-head Q norm + per-layer RoPE (validated math).
        if self.world_size == 1:
            q = self.q_proj(hidden_states).view(T, nh, self.head_dim)
        else:
            q = torch.matmul(hidden_states, self.q_proj_weight).view(
                T, nh, self.head_dim
            )
        q = self.q_norm(q)
        cos, sin = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )
        # cos/sin: [T, head_dim] -> broadcast over heads.
        q = _apply_rope_bl(
            q.unsqueeze(0), cos.unsqueeze(0).unsqueeze(2), sin.unsqueeze(0).unsqueeze(2)
        ).squeeze(0)
        q = q.view(T, nh, self.head_dim).transpose(0, 1)  # [nh, T, hd]

        # Read K/V from the TARGET's paged cache (no write).
        #
        # HOISTED (``gathered_kv``): ``propose()`` calls this K times per step -- once over
        # T = B*S_tkg tokens, then K-1 recurrent single-token steps -- and the gather is
        # IDENTICAL every time: the drafter is KV-shared/read-only (it never writes the
        # cache), ``attn_metadata`` is the same object, and every step predicts from the
        # same target position. So the gather is provably redundant after the first call.
        #
        # It is also the drafter's dominant cost. Profiled per layer per iteration:
        # the 16-token initial pass spends 167.9 us with ZERO DMA_INDIRECT (the compiler
        # emits a bulk contiguous read, 4096B median packet), while each 4-token recurrent
        # step spends ~600 us of which 590 us (99%) is 512 DMA_INDIRECT instructions with a
        # 16B median packet -- same bytes, same matmuls, 3.6x the wall time, because the
        # per-descriptor payload is too small to amortize the block indirection. Across the
        # 4 slow gaps that is ~2.36 ms of the 5.14 ms drafter (46%).
        S_ctx = max_blocks_per_seq * block_size
        if gathered_kv is not None:
            k_gathered, v_gathered = gathered_kv
        else:
            k_gathered, v_gathered = self.gather_paged_kv(attn_metadata, layer_name)

        # GQA expand + attention (Q@Kᵀ*scale + causal mask -> softmax -> @V).
        q = q.view(nh, B, S_decode, self.head_dim).permute(1, 0, 2, 3)  # [B,nh,S,hd]
        groups = self.num_key_value_groups
        k_exp = (
            k_gathered.unsqueeze(2)
            .expand(B, nkh, groups, S_ctx, self.head_dim)
            .reshape(B, nh, S_ctx, self.head_dim)
        )
        v_exp = (
            v_gathered.unsqueeze(2)
            .expand(B, nkh, groups, S_ctx, self.head_dim)
            .reshape(B, nh, S_ctx, self.head_dim)
        )
        attn_weights = torch.matmul(q, k_exp.transpose(-2, -1)) * self.scaling
        # PER-QUERY causal mask (mirrors the target's proven verify mask,
        # model.py:_forward_decode_sdpa). ``positions`` is [T] = [B*S_decode],
        # the absolute KV-context position of each active token. Each of the
        # S_decode active queries attends only KV slots <= its OWN position — a
        # causal staircase, not a single shared cutoff. Correct for any S_decode
        # (S_decode=1 recurrent step; S_decode=K+1 initial verify pass, where
        # active query j must NOT see later active tokens j+1..K). The previous
        # single-cutoff form (positions[:, -1]) let earlier queries illegally
        # attend later active tokens on the initial full-T pass — the K>1 bug.
        # ``swa_kv_pos_offset`` shifts kv_pos into the SWA-trimmed frame so the
        # absolute comparison holds when context > sliding_window (global layers
        # have offset 0 -> no-op).
        kv_pos = torch.arange(S_ctx, device=q.device).view(1, 1, 1, S_ctx)
        if swa_kv_pos_offset is not None:
            kv_pos = kv_pos + swa_kv_pos_offset.view(B, 1, 1, 1)
        query_pos = positions.view(B, 1, S_decode, 1)  # [B, 1, S_decode, 1]
        causal_mask = kv_pos <= query_pos
        if self.sliding_window is not None:
            window_start = torch.clamp(query_pos - self.sliding_window + 1, min=0)
            causal_mask = causal_mask & (kv_pos >= window_start)
        attn_weights = attn_weights.masked_fill(~causal_mask, float("-inf"))
        attn_weights = torch.nn.functional.softmax(attn_weights.float(), dim=-1).to(
            q.dtype
        )
        attn_output = torch.matmul(attn_weights, v_exp)  # [B, nh, S_decode, hd]
        attn_output = attn_output.permute(0, 2, 1, 3).reshape(T, nh * self.head_dim)
        if self.world_size == 1:
            return self.o_proj(attn_output)
        # Row-parallel o_proj: each rank produces a partial sum over its head
        # shard -> all-reduce to combine (mirrors target forward_decode Step 8).
        output = torch.matmul(attn_output, self.o_proj_weight)
        self.tp_group.all_reduce(output)
        return output


def _apply_rope_bl(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply RoPE to x [B, L, nh, hd] with cos/sin broadcastable [1, L, 1, hd]."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    return x * cos + rotated * sin


# =============================================================================


class Gemma4AssistantDecoderLayer(nn.Module):
    def __init__(self, config: Gemma4AssistantConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = Gemma4AssistantAttention(config, layer_idx)
        self.mlp = Gemma4AssistantMLP(config)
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
        self.layer_scalar = nn.Parameter(
            torch.ones(1, dtype=config.torch_dtype), requires_grad=False
        )

    def forward_paged(
        self,
        hidden_states: torch.Tensor,  # [T, H] flat
        positions: torch.Tensor,  # [T]
        attn_metadata: dict,
        layer_name: str,
        gathered_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Runtime KV-shared decode: the reference residual/norm structure, with
        attention reading the target's paged cache."""
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn.forward_paged(
            hidden_states,
            positions,
            attn_metadata,
            layer_name,
            gathered_kv=gathered_kv,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.pre_feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        hidden_states = hidden_states * self.layer_scalar
        return hidden_states


# =============================================================================
# Section 4: Backbone (inner Gemma4TextModel) — consumes inputs_embeds directly.
# =============================================================================


class Gemma4AssistantModel(nn.Module):
    """Inner text model. Receives already-projected ``inputs_embeds`` (NOT
    input_ids), so there is no embedding lookup and no sqrt(hidden) scaling."""

    def __init__(self, config: Gemma4AssistantConfig):
        super().__init__()
        self.config = config
        # embed_tokens is kept only because lm_head weight is tied to it and the
        # checkpoint stores it; it is NOT used in the assistant forward pass.
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, dtype=config.torch_dtype
        )
        self.layers = nn.ModuleList(
            [
                Gemma4AssistantDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Gemma4RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

    def gather_shared_kv(
        self, attn_metadata: dict, draft_layer_names: list[str]
    ) -> list[tuple[torch.Tensor, torch.Tensor] | None]:
        """Pre-gather each draft layer's slice of the target's paged KV cache.

        Hoisting this out of ``propose()``'s K-step loop is the drafter's single largest
        win: the gather is identical on every step (read-only KV-shared cache, same
        metadata, constant draft position) yet costs the SAME per call regardless of the
        query-token count, so the small recurrent steps pay ~600 us/layer against the
        initial pass's 168 us. See ``Gemma4AssistantAttention.forward_paged`` for the
        profile numbers.
        """
        return [
            layer.self_attn.gather_paged_kv(attn_metadata, draft_layer_names[i])
            for i, layer in enumerate(self.layers)
        ]

    def forward_paged(
        self,
        inputs_embeds: torch.Tensor,  # [T, hidden_size] flat
        positions: torch.Tensor,  # [T]
        attn_metadata: dict,
        draft_layer_names: list[str],
        gathered_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        """Runtime decode: each draft layer reads the target's paged cache via
        its aliased ``draft_layer_names[i]`` metadata entry."""
        hidden_states = inputs_embeds
        for i, layer in enumerate(self.layers):
            hidden_states = layer.forward_paged(
                hidden_states,
                positions=positions,
                attn_metadata=attn_metadata,
                layer_name=draft_layer_names[i],
                gathered_kv=None if gathered_kv is None else gathered_kv[i],
            )
        return self.norm(hidden_states)


# =============================================================================
# Section 5: Assistant wrapper (pre/post projection + lm_head).
# =============================================================================


class Gemma4AssistantForCausalLM(nn.Module):
    """Gemma4 MTP assistant / draft head.

    ``forward`` runs the K-step draft loop against the target's paged KV cache;
    see its docstring for the contract.
    """

    def __init__(self, config: Gemma4AssistantConfig):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.backbone_hidden_size = config.backbone_hidden_size

        self.model = Gemma4AssistantModel(config)
        self.pre_projection = nn.Linear(
            2 * self.backbone_hidden_size,
            self.hidden_size,
            bias=False,
            dtype=config.torch_dtype,
        )
        self.post_projection = nn.Linear(
            self.hidden_size,
            self.backbone_hidden_size,
            bias=False,
            dtype=config.torch_dtype,
        )
        # Vocab-parallel lm_head (B3 fix). The drafter's vocab is 262144; a plain
        # replicated nn.Linear streams the full 262144x1024 tied weight (~537MB
        # bf16) on EVERY rank, EVERY one of the K draft passes — the dominant
        # drafter-decode cost (~16% of the drafter NEFF, ~2.25ms/exec at TP16).
        # ColumnParallelLinear shards the vocab (out_features) across TP, so each
        # rank streams vocab/TP of the weight and matmuls only vocab/TP columns.
        #
        # gather_output=False (B3-complete): keep the logits SHARDED [bs, vocab/TP]
        # and do a DISTRIBUTED argmax (functional.argmax) — each rank argmaxes its
        # own vocab/TP shard (16x less reduce work), then all-gathers only the
        # 2-element (max_val, local_idx) pair to pick the global token. This kills
        # BOTH (a) the full-vocab all-gather of logits AND (b) the 262144-wide
        # local argmax that the profile showed dominates the drafter decode
        # (~12.8ms GpSimd/Vector, K=3x). Profile: the argmax bursts after each
        # lm_head gather were the single largest drafter cost.
        # NOTE: the TARGET lm_head kept gather_output=True to dodge a
        # "distributed_argmax tracing issue" (see ``_sharded_sampler`` in model.py); we're testing whether
        # the drafter graph tolerates the sharded path. If it fails to trace, revert
        # to gather_output=True + local argmax.
        # Tied weight (lm_head.weight <- embed_tokens.weight) sliced by CPL's
        # shard_dim=0 loader. On CPU/standalone (tp_size==1) CPL degrades to a plain
        # local matmul and distributed argmax degrades to torch.argmax (equiv path).
        try:
            from vllm.distributed.parallel_state import get_tp_group

            self._tp_group = get_tp_group()
            _tp_device_group = self._tp_group.device_group
        except Exception:
            self._tp_group = None
            _tp_device_group = None
        self.lm_head = nxdi_nn.ColumnParallelLinear(
            self.hidden_size,
            self.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=False,
            tp_group=_tp_device_group,
        )
        # use_ordered_embeddings: HF and upstream vLLM pick the draft token from
        # a centroid-masked subset of the vocabulary (the top
        # centroid_intermediate_top_k of num_centroids clusters, 4096 of 262144
        # tokens for E4B), as a cheaper approximation of the full lm_head. This
        # port takes the argmax of the full tied lm_head instead (the exact
        # quantity the mask approximates), which needs no top-k or gather on
        # the device. The two agree whenever the full argmax falls in a
        # selected cluster. The centroid weights and token_ordering are not
        # loaded. A draft token changes only the acceptance, never the output.
        self.use_ordered_embeddings = config.use_ordered_embeddings

    @classmethod
    def from_configs(
        cls,
        config: PretrainedConfig = None,
        neuron_config: NeuronConfig | None = None,
        *,
        start_layer_idx: int | None = None,
        hf_config: PretrainedConfig = None,
    ):
        """Build the drafter.

        Two call conventions are supported:
        - Equivalence/standalone (positional): ``from_configs(hf_config,
          neuron_config)``.
        - Spec-decode proposer (keyword, mirrors
          ``Eagle3LlamaForCausalLM.from_configs``): ``from_configs(config=...,
          start_layer_idx=..., neuron_config=...)``. ``start_layer_idx`` (keyword
          only) is where the drafter's layers are namespaced in the KV-cache
          layer-name space (== target's num_hidden_layers), so the
          proposer/runner can address them distinctly from target layers.
        """
        cfg_src = config if config is not None else hf_config
        model_config = Gemma4AssistantConfig.from_configs(cfg_src, neuron_config)
        model = cls(model_config)
        model.start_layer_idx = start_layer_idx
        return model

    # -- Runtime (spec-decode) forward + KV-cache interface (M4) --------------

    def _draft_layer_names(self) -> list[str]:
        """KV-cache layer names for the drafter's own attention layers,
        namespaced after the target's layers (mirrors EagleProposer)."""
        base = self.start_layer_idx or 0
        return [f"layers.{base + i}.self_attn" for i in range(len(self.model.layers))]

    def _embed_backbone(
        self, input_ids: torch.Tensor, rank: torch.Tensor | None
    ) -> torch.Tensor:
        """Embed ``input_ids`` at backbone dim using the TARGET's embedding
        (shared by the proposer as ``self.input_embed``).

        When the target embedding is vocab-sharded (TP>1), inline the
        per-rank-window gather + all-reduce here instead of calling
        ``VocabDimShardedEmbedding.forward``: that module does
        ``input_mask.unsqueeze(-1).expand_as(local_output).contiguous()``, whose
        ``.contiguous()`` on an expanded view fails under the trace backend
        ("Expected self.is_contiguous()"). ``torch.where`` broadcasts the mask
        without the explicit expand, giving identical numerics.
        """
        emb = self.input_embed
        if not isinstance(emb, VocabDimShardedEmbedding):
            return emb(input_ids)

        if rank is None:
            vocab_start = emb.vocab_start_idx
            vocab_end = emb.vocab_end_idx
        else:
            vocab_start = rank * emb.vocab_size_per_rank
            vocab_end = (vocab_start + emb.vocab_size_per_rank).clamp(
                max=emb.vocab_size
            )
        input_mask = (input_ids >= vocab_start) & (input_ids < vocab_end)
        local_input = torch.where(input_mask, input_ids - vocab_start, 0)
        local_output = F.embedding(local_input, emb.weight)
        # Broadcast mask over the embedding dim (no expand_as/contiguous).
        local_output = torch.where(
            input_mask.unsqueeze(-1), local_output, torch.zeros_like(local_output)
        )
        if emb.tp_size == 1:
            return local_output
        # Tensor-parallel (single-token decode, no sequence scatter): sum the
        # per-rank partial embeddings so every rank holds the full vector. Use
        # vLLM's TP GroupCoordinator wrapper (routes to the Neuron collective);
        # raw torch.distributed.all_reduce has no "neuron" backend.
        from vllm.distributed.parallel_state import get_tp_group

        return get_tp_group().all_reduce(local_output)

    def _argmax_tokens(self, logits: torch.Tensor) -> torch.Tensor:
        """Greedy token pick from the drafter's VOCAB-SHARDED logits.

        With lm_head gather_output=False, ``logits`` is [bs, vocab/TP] on each
        rank. We use the shared distributed argmax (functional.argmax): each rank
        argmaxes its own shard, all-gathers the 2-element (max_val, local_idx)
        pair, and the helper applies the vocab-shard offset so the returned index
        is the GLOBAL token id in [0, vocab). This is 16x less reduce work than
        the old full-vocab local argmax and removes the full-logits all-gather.

        Upcast to float32 before the reduce: the NKI max-index kernel is unreliable
        on bf16 at larger buckets (returns an OOB sentinel like vocab_size even for
        a healthy row) — same reason the target's distributed argmax upcasts.

        tp_size==1 (CPU/standalone): the helper falls back to plain torch.argmax
        over the (then full) logits, so the equivalence path is preserved.
        """
        from vllm_neuron.functional.argmax import argmax as distributed_argmax

        logits = logits.float()
        if self._tp_group is None or self._tp_group.world_size == 1:
            return logits.argmax(dim=-1).to(torch.int32)
        # dim == gather_dim == -1: reduce over the sharded vocab dim; the helper
        # gathers the per-rank (val, idx) pairs and offsets idx by rank*shard.
        return distributed_argmax(
            logits,
            dim=-1,
            gather_dim=-1,
            process_group=self._tp_group.device_group,
        ).to(torch.int32)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,  # [T]
        positions: torch.Tensor,  # [T]
        initial_target_hidden_states: torch.Tensor,  # [T, backbone_hidden]
        attn_metadata: dict,
        sampling_positions: torch.Tensor,  # [bs] index into T
        rank: torch.Tensor | None = None,
        raw_sampled_token_ids: torch.Tensor | None = None,
        prev_sampled_token_ids: torch.Tensor | None = None,
        prev_num_draft_tokens: torch.Tensor | None = None,
        req_indices_per_token: torch.Tensor | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Spec-decode runtime forward. Mirrors ``Eagle3LlamaForCausalLM.forward``
        output contract ``(stacked_tokens, drafts_only, stacked_logits)``.

        Produces ``num_speculative_tokens`` (K) draft tokens via a constant-draft-
        position recurrent loop, unrolled by torch.compile into one NEFF (K is a
        compile-time constant). Unlike EAGLE3 (which owns a KV cache and advances
        slot_mapping each step), this drafter is KV-shared/read-only: all K steps
        predict from the SAME target position, and the recurrence is carried by
        feeding ``post_projection``'s backbone-dim hidden back in as the next
        step's ``initial_target_hidden_states`` (mirrors upstream Gemma4Proposer's
        ``constant_draft_positions=True``). K==1 runs the loop 0 times.

        Token embedding uses the TARGET's backbone-dim embedding (wired by the
        proposer as ``self.input_embed``), scaled by sqrt(backbone_hidden_size)
        — matching upstream vLLM ``Gemma4MTP.embed_input_ids``.
        """
        from vllm_neuron.model.llama3.eagle3_model import extract_accepted_tokens

        layer_names = self._draft_layer_names()

        # On-device accepted-token extraction + input_ids patch (reused verbatim
        # from EAGLE3). Also yields the bonus (last-accepted) token per request.
        if raw_sampled_token_ids is not None:
            input_ids, sampling_positions, bonus_token_ids = extract_accepted_tokens(
                input_ids,
                sampling_positions,
                raw_sampled_token_ids,
                self.vocab_size,
                self.num_speculative_tokens,
            )
        else:
            bonus_token_ids = None

        # --- Select the sampling positions BEFORE the layers, not after.
        #
        # ``forward_paged`` is ROW-INDEPENDENT: a row's attention takes Q from that row
        # and K/V from the TARGET's frozen cache (the drafter never attends its own
        # sibling rows, and has no k/v projection to put them anywhere), while the
        # norms, MLP and layer_scalar are pointwise. So
        # ``forward_paged(x, pos)[sampling_positions]`` is exactly
        # ``forward_paged(x[sampling_positions], pos[sampling_positions])`` -- and only
        # the sampling rows were ever consumed. The full-T pass was computing
        # ``T = B * (K+1)`` rows through 4 layers to use B of them.
        #
        # Three things this buys:
        #   1. (K+1)x less work in the initial pass -- embedding, pre_projection, q_proj,
        #      MLP and the attention score/PV matmuls all shrink to B rows.
        #   2. every one of the K passes now has the SAME shape (one token per request),
        #      so the initial pass and the recurrent steps are one graph shape.
        #   3. it holds the drafter at one token per request for any K, so every draft
        #      step shares one graph shape with the initial pass.
        #
        # The clamp keeps its original job -- guarding the indirect gathers against an
        # async-optimistic sampling_positions past the real token count (the Gemma4 MTP
        # + async ``nrta status=1006`` OOB) -- just against T instead of against the
        # post-forward row count, which is the same number.
        sampling_positions = torch.clamp(sampling_positions, max=input_ids.shape[0] - 1)
        if _MTP_HOIST_SAMPLING:
            input_ids = input_ids[sampling_positions]  # [bs]
            cur_positions = positions[sampling_positions]  # [bs], constant over steps
            initial_target_hidden_states = initial_target_hidden_states[
                sampling_positions
            ]  # [bs, backbone]
            row_select = None
        else:
            # VLLM_NEURON_GEMMA4_MTP_HOIST_SAMPLING=0: the original full-T initial pass, kept only
            # so the hoist's cost can be attributed. Select after the layers instead.
            cur_positions = positions[sampling_positions]
            row_select = sampling_positions

        token_embeds = self._embed_backbone(input_ids, rank) * self._embed_normalizer
        combined = torch.cat([token_embeds, initial_target_hidden_states], dim=-1)
        hidden = self.pre_projection(
            combined
        )  # [bs, hidden] (or [T, hidden] unhoisted)
        # Gather the target's paged KV ONCE for all K steps. Safe because the drafter is
        # KV-shared/read-only (it never writes the cache), attn_metadata is the same object
        # for every step, and all K drafts predict from the same target position -- so every
        # step would otherwise re-gather byte-identical data. Measured: the redundant
        # re-gathers are ~2.36 ms of the 5.14 ms drafter (46%). VLLM_NEURON_GEMMA4_MTP_HOIST_KV=0
        # restores the per-step gather for A/B.
        gathered_kv = (
            self.model.gather_shared_kv(attn_metadata, layer_names)
            if envs.VLLM_NEURON_GEMMA4_MTP_HOIST_KV == "1"
            else None
        )
        draft_hidden = self.model.forward_paged(
            hidden,
            cur_positions if row_select is None else positions,
            attn_metadata,
            layer_names,
            gathered_kv=gathered_kv,
        )  # [bs, hidden] (post-norm)
        if row_select is not None:
            draft_hidden = draft_hidden[row_select]  # [bs, hidden]

        logits = self.lm_head(draft_hidden)
        draft_token_ids = self._argmax_tokens(logits)  # [bs]

        all_draft = (
            [bonus_token_ids, draft_token_ids]
            if bonus_token_ids is not None
            else [draft_token_ids]
        )

        # --- Recurrent decode loop (K-1 more tokens), unrolled by torch.compile.
        # Constant position + backbone-hidden carry (no KV write; the drafter
        # reads the target's cache read-only). Runs 0 times when K == 1.
        for _ in range(self.num_speculative_tokens - 1):
            # Carry: last step's draft-dim hidden -> backbone dim for the concat.
            fed_back_hidden = self.post_projection(draft_hidden)  # [bs, backbone]
            step_embeds = (
                self._embed_backbone(draft_token_ids, rank) * self._embed_normalizer
            )  # [bs, backbone]
            step_combined = torch.cat([step_embeds, fed_back_hidden], dim=-1)
            step_hidden = self.pre_projection(step_combined)  # [bs, hidden]
            # Same attn_metadata (same target cache) and same positions: all K
            # drafts predict from the last target position.
            draft_hidden = self.model.forward_paged(
                step_hidden,
                cur_positions,
                attn_metadata,
                layer_names,
                gathered_kv=gathered_kv,
            )  # [bs, hidden]
            logits = self.lm_head(draft_hidden)
            draft_token_ids = self._argmax_tokens(logits)
            all_draft.append(draft_token_ids)

        # EAGLE3-shaped outputs: stacked_tokens [bs, 1+K] (bonus + drafts),
        # drafts_only [bs, K] (contiguous, for the rejection sampler).
        stacked_tokens = torch.stack(all_draft, dim=1)
        drafts_only = torch.stack(
            all_draft[1:] if bonus_token_ids is not None else all_draft, dim=1
        )
        return stacked_tokens, drafts_only, None

    def get_kv_spec(self):
        """The drafter declares NO KV cache of its own — it reads the target's
        cache (KV sharing). Returning an empty spec means the runner allocates
        no extra cache tensors for the drafter (see M5)."""
        from vllm_neuron.model.kv_cache import KVSpec

        return KVSpec(layers=[])

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]) -> None:
        """Alias the TARGET's paged KV cache into each drafter layer.

        Each drafter layer maps to the last non-KV-shared TARGET layer of the
        SAME attention type (mirrors upstream vLLM ``_setup_gemma4_kv_sharing``). The
        proposer populates ``self._kv_share_map`` (draft layer idx -> target
        layer name) before calling this. Read-only: the drafter never writes.
        """
        assert getattr(self, "_kv_share_map", None) is not None, (
            "bind_kv_cache requires _kv_share_map (set by the proposer)"
        )
        for i, layer in enumerate(self.model.layers):
            target_name = self._kv_share_map[i]
            if target_name not in kv_caches:
                raise RuntimeError(
                    f"KV-share target layer {target_name!r} not in kv_caches"
                )
            attn = layer.self_attn
            attn.kv_block_size = getattr(self, "_kv_share_block_sizes", {}).get(
                target_name
            )
            attn.k_cache = kv_caches[target_name][0]
            attn.v_cache = kv_caches[target_name][1]
            # fp8 dequant scales, if the (target) cache is quantized.
            scales = (
                self._kv_share_scales.get(target_name)
                if getattr(self, "_kv_share_scales", None)
                else None
            )
            if scales is not None:
                attn.k_scale_float, attn.v_scale_float = scales

    # -- Weight loading -------------------------------------------------------

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """Load the assistant checkpoint.

        Checkpoint keys (single-file model.safetensors, 48 keys):
          model.embed_tokens.weight
          model.layers.{i}.{input,post_attention,pre_feedforward,post_feedforward}_layernorm.weight
          model.layers.{i}.self_attn.{q_proj,o_proj}.weight, q_norm.weight
          model.layers.{i}.mlp.{gate,up,down}_proj.weight
          model.layers.{i}.layer_scalar
          model.norm.weight, pre_projection.weight, post_projection.weight
        lm_head is TIED to model.embed_tokens.weight (no separate key).
        """
        mappings: dict[str, str] = {}

        # TP world size / rank: on the device (worker) path attention layers carry
        # the sharded params (q_proj_weight/o_proj_weight) and per-rank shard
        # loaders; on the equivalence/standalone path world_size==1 and the layers
        # use plain nn.Linear (q_proj.weight/o_proj.weight).
        world_size = self.model.layers[0].self_attn.world_size
        rank = self.model.layers[0].self_attn.rank

        for i in range(len(self.model.layers)):
            p = f"model.layers.{i}"
            if world_size == 1:
                mappings[f"model.layers.{i}.self_attn.q_proj.weight"] = (
                    f"{p}.self_attn.q_proj.weight"
                )
                mappings[f"model.layers.{i}.self_attn.o_proj.weight"] = (
                    f"{p}.self_attn.o_proj.weight"
                )
            else:
                # Raw sharded params — the attached shard loaders slice per rank.
                mappings[f"model.layers.{i}.self_attn.q_proj_weight"] = (
                    f"{p}.self_attn.q_proj.weight"
                )
                mappings[f"model.layers.{i}.self_attn.o_proj_weight"] = (
                    f"{p}.self_attn.o_proj.weight"
                )
            mappings[f"model.layers.{i}.self_attn.q_norm.weight"] = (
                f"{p}.self_attn.q_norm.weight"
            )
            mappings[f"model.layers.{i}.input_layernorm.weight"] = (
                f"{p}.input_layernorm.weight"
            )
            mappings[f"model.layers.{i}.post_attention_layernorm.weight"] = (
                f"{p}.post_attention_layernorm.weight"
            )
            mappings[f"model.layers.{i}.pre_feedforward_layernorm.weight"] = (
                f"{p}.pre_feedforward_layernorm.weight"
            )
            mappings[f"model.layers.{i}.post_feedforward_layernorm.weight"] = (
                f"{p}.post_feedforward_layernorm.weight"
            )
            mappings[f"model.layers.{i}.mlp.gate_proj.weight"] = (
                f"{p}.mlp.gate_proj.weight"
            )
            mappings[f"model.layers.{i}.mlp.up_proj.weight"] = f"{p}.mlp.up_proj.weight"
            mappings[f"model.layers.{i}.mlp.down_proj.weight"] = (
                f"{p}.mlp.down_proj.weight"
            )
            mappings[f"model.layers.{i}.layer_scalar"] = f"{p}.layer_scalar"

        mappings["model.embed_tokens.weight"] = "model.embed_tokens.weight"
        mappings["model.norm.weight"] = "model.norm.weight"
        mappings["pre_projection.weight"] = "pre_projection.weight"
        mappings["post_projection.weight"] = "post_projection.weight"
        # Tied lm_head.
        mappings["lm_head.weight"] = "model.embed_tokens.weight"

        target_dtype = self.config.torch_dtype

        if torch.distributed.is_available() and torch.distributed.is_initialized():
            checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir)
            # Per-rank sharded load. The shard loaders attached to q_proj_weight /
            # o_proj_weight (and any replicated params, which get the identity
            # loader) slice this rank's portion. world_size==1 -> full load.
            load_result = checkpoint.load_sharded_pipelined(
                rank, world_size, self, mappings, device
            )
            rank_sharded = load_result.state_dict
        else:
            # Non-distributed (CPU equivalence / standalone) path: direct load via
            # safetensors. The pipelined loader needs a distributed key-value store.
            rank_sharded = self._load_weights_direct(
                checkpoint_path, mappings, device, cache_dir
            )

        for name, tensor in rank_sharded.items():
            if tensor.is_floating_point() and tensor.dtype != target_dtype:
                rank_sharded[name] = tensor.to(target_dtype)

        self.load_state_dict(rank_sharded, strict=False, assign=True)

    @staticmethod
    def _load_weights_direct(
        checkpoint_path: str,
        mappings: dict[str, str],
        device: torch.device,
        cache_dir: str | None,
    ) -> dict[str, torch.Tensor]:
        """Direct safetensors load (TP=1, no distributed store required)."""
        from safetensors import safe_open

        if not os.path.isdir(checkpoint_path):
            from huggingface_hub import snapshot_download

            checkpoint_path = snapshot_download(checkpoint_path, cache_dir=cache_dir)

        files = sorted(
            f for f in os.listdir(checkpoint_path) if f.endswith(".safetensors")
        )
        key_to_file: dict[str, str] = {}
        for f in files:
            with safe_open(os.path.join(checkpoint_path, f), framework="pt") as sf:
                for k in sf.keys():
                    key_to_file[k] = f

        state_dict: dict[str, torch.Tensor] = {}
        opened: dict[str, object] = {}
        try:
            for param_name, ckpt_key in mappings.items():
                assert isinstance(ckpt_key, str), (
                    "assistant load has no fused params; string keys only"
                )
                fname = key_to_file[ckpt_key]
                if fname not in opened:
                    opened[fname] = safe_open(
                        os.path.join(checkpoint_path, fname), framework="pt"
                    ).__enter__()
                state_dict[param_name] = opened[fname].get_tensor(ckpt_key).to(device)
        finally:
            for h in opened.values():
                h.__exit__(None, None, None)
        return state_dict
