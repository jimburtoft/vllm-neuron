# SPDX-License-Identifier: Apache-2.0
"""Qwen3-based DFlash drafter for block-parallel speculative decoding.

The drafter projects target auxiliary hidden states into its context KV cache,
then predicts a masked token block with non-causal attention. Its embedding and
LM head are aliased from the target model.
"""

import torch
import torch.nn as nn
from vllm.distributed.parallel_state import get_tp_group

from vllm_neuron.functional.attention.attention_decode_mask import (
    cache_kv_heads,
    gen_attention_decode_mask,
)
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.neuron_config import NeuronConfig
from vllm_neuron.model.qwen3.config import DFlashConfig
from vllm_neuron.model.qwen3.model import (
    Qwen3Attention,
    Qwen3MLP,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
)
from vllm_neuron.model.rope_utils import ScaledRotaryEmbedding, rope_type_of
import vllm_neuron.nn as neuron_nn
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.model.llama3.eagle3_model import to_target_hidden_layout
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    get_weight_loader,
    last_dim_padding_weight_loader,
    set_weight_loader,
)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _correct_target_positions_for_async(
    target_positions: torch.Tensor,
    prev_sampled_token_ids: torch.Tensor | None,
    prev_num_draft_tokens: torch.Tensor | None,
    req_indices_per_token: torch.Tensor | None,
    vocab_size: int,
) -> torch.Tensor:
    """Correct optimistic target positions using previous rejection results."""
    if (
        prev_sampled_token_ids is None
        or prev_num_draft_tokens is None
        or req_indices_per_token is None
    ):
        return target_positions

    prev_valid_mask = (prev_sampled_token_ids != -1) & (
        prev_sampled_token_ids < vocab_size
    )
    prev_valid_count = prev_valid_mask.sum(dim=1)
    prev_num_rejected = (1 + prev_num_draft_tokens) - prev_valid_count
    return target_positions - prev_num_rejected[req_indices_per_token]


def _current_seq_lens(
    bonus_pos: torch.Tensor,
    raw_sampled_token_ids: torch.Tensor,
    prev_sampled_token_ids: torch.Tensor | None,
    prev_num_draft_tokens: torch.Tensor | None,
    cur_num_draft_tokens: torch.Tensor | None,
    vocab_size: int,
    num_speculative_tokens: int,
    valid_per_req: torch.Tensor | None = None,
) -> torch.Tensor:
    """Derive sequence lengths after removing rejected draft positions."""
    seq_lens = bonus_pos + 1
    if raw_sampled_token_ids.shape[1] <= 1:
        return torch.clamp(seq_lens, min=0)

    if valid_per_req is None:
        valid_per_req = (
            (raw_sampled_token_ids != -1) & (raw_sampled_token_ids < vocab_size)
        ).sum(dim=1)
    num_accepted = torch.clamp(valid_per_req - 1, min=0)
    if cur_num_draft_tokens is not None:
        proposed = cur_num_draft_tokens
    elif prev_sampled_token_ids is None and prev_num_draft_tokens is not None:
        proposed = prev_num_draft_tokens
    else:
        proposed = torch.full_like(valid_per_req, num_speculative_tokens)
    num_rejected = torch.clamp(proposed - num_accepted, min=0)
    return torch.clamp(seq_lens - num_rejected, min=0)


def _paged_slots(
    positions: torch.Tensor,
    req_ids: torch.Tensor,
    kv_block_table: torch.Tensor,
    kv_block_size: int,
    kv_max_blocks_per_seq: int,
) -> torch.Tensor:
    """Map absolute positions to paged KV-cache slots for each request."""
    kv_block_table_flat = kv_block_table.contiguous().reshape(-1)
    kv_block_numbers = positions // kv_block_size
    kv_block_numbers = torch.clamp(kv_block_numbers, max=kv_max_blocks_per_seq - 1)
    flat_idx = req_ids * kv_max_blocks_per_seq + kv_block_numbers
    kv_block_ids = torch.index_select(kv_block_table_flat, 0, flat_idx)
    slot = kv_block_ids * kv_block_size + (positions % kv_block_size)
    slot = torch.where(kv_block_ids < 0, torch.full_like(slot, -1), slot)
    return slot.clamp(min=0)


def in_target_hidden_layout(
    loader: SafetensorsWeightLoader, dim: int, padded: int, pad_groups: int
) -> SafetensorsWeightLoader:
    """Wrap a loader whose output has a TAIL-padded hidden axis at ``dim``.

    With ``pad_groups == 1`` (tail pad) the loader is returned unchanged. With
    ``pad_groups > 1`` the padded axis is deinterleaved like the target's
    (``to_target_hidden_layout``): natural slot ``n`` moves to
    ``(n % g) * (padded // g) + n // g``.
    """
    if pad_groups == 1:
        return loader

    def transform(slices: list, rank: int) -> torch.Tensor:
        t = loader.load(slices, rank)
        d = dim % t.dim()
        assert t.shape[d] == padded, (t.shape, d, padded)
        t = t.movedim(d, -1)
        lead = t.shape[:-1]
        t = t.reshape(*lead, padded // pad_groups, pad_groups).transpose(-2, -1)
        return t.reshape(*lead, padded).movedim(-1, d).contiguous()

    return SafetensorsWeightLoader(transform=transform)


class _PaddedTailRMSNorm(nn.Module):
    """RMSNorm over a zero-padded hidden axis (target hidden layout).

    The variance is taken over the ``unpadded_size`` real elements only, so the
    result equals an RMSNorm over the real hidden size. The padded weight
    entries are zero, so the padded outputs stay zero.
    """

    def __init__(
        self, hidden_size: int, unpadded_size: int, eps: float, dtype, pad_groups: int = 1
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
        self.unpadded_size = unpadded_size
        self.variance_epsilon = eps
        set_weight_loader(
            self.weight,
            in_target_hidden_layout(
                last_dim_padding_weight_loader(hidden_size), -1, hidden_size, pad_groups
            ),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        # The padded entries are zero in every target layout (tail pad or the
        # deinterleaved pad of pad_groups > 1), so the sum over the whole axis
        # divided by the real size is the variance of the real entries.
        variance = x.pow(2).sum(-1, keepdim=True) / self.unpadded_size
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * x).to(input_dtype)


def _make_norm(config: DFlashConfig) -> nn.Module:
    """Hidden-size RMSNorm of the draft, padding-aware for a padded target."""
    if config.hidden_is_padded:
        return _PaddedTailRMSNorm(
            config.hidden_size,
            config.unpadded_hidden_size,
            config.rms_norm_eps,
            config.torch_dtype,
            config.target_hidden_pad_groups,
        )
    return Qwen3RMSNorm(config.hidden_size, config.rms_norm_eps, config.torch_dtype)


def _make_rotary(config: DFlashConfig) -> nn.Module:
    """Draft RoPE: plain Qwen3 RoPE, or the scaled RoPE of ``rope_scaling``."""
    if rope_type_of(config.rope_scaling) == "default":
        return Qwen3RotaryEmbedding(config)
    return ScaledRotaryEmbedding(
        config.head_dim,
        config.rope_theta,
        config.rope_scaling,
        config.max_position_embeddings,
    )


def _fc_padded_loader(
    n_features: int, unpadded: int, padded: int, num_shards: int, pad_groups: int = 1
) -> SafetensorsWeightLoader:
    """Load ``fc.weight [unpadded, n * unpadded]`` into ``[padded / tp, n * padded]``.

    Each of the ``n`` target features and the output rows are moved into the
    target's padded hidden layout (``to_target_hidden_layout``: tail pad, then
    deinterleave by ``pad_groups``), and the output rows are sharded over
    ``num_shards`` ranks.
    """

    def transform(slices: list, rank: int) -> torch.Tensor:
        w = slices[0][:]
        if tuple(w.shape) != (unpadded, n_features * unpadded):
            raise ValueError(
                f"DFlash fc weight has shape {tuple(w.shape)}, expected "
                f"({unpadded}, {n_features * unpadded})"
            )
        parts = [
            to_target_hidden_layout(c, unpadded, padded, pad_groups)
            for c in torch.split(w, unpadded, 1)
        ]
        w = torch.cat(parts, dim=1)  # [unpadded, n * padded]
        w = to_target_hidden_layout(w.t(), unpadded, padded, pad_groups).t()
        shard = padded // num_shards
        start = (rank % num_shards) * shard
        return w[start : start + shard]

    return SafetensorsWeightLoader(transform=transform)


# =============================================================================
# Decoder Layer
# =============================================================================


class DFlashQwen3DecoderLayer(nn.Module):
    def __init__(self, config: DFlashConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Qwen3Attention(config, layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = _make_norm(config)
        self.post_attention_layernorm = _make_norm(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: dict,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn.forward_decode(
            hidden_states=hidden_states,
            positions=None,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
            attention_mask=attention_mask,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states, is_prefill=False)
        hidden_states = residual + hidden_states
        return hidden_states


# =============================================================================
# Model Backbone
# =============================================================================


class DFlashQwen3Model(nn.Module):
    """DFlash drafter backbone with a target-owned token embedding."""

    def __init__(self, config: DFlashConfig, start_layer_idx: int = 0):
        super().__init__()
        self.config = config
        dtype = config.torch_dtype

        # Offset cache names past target layers while keeping checkpoint indices local.
        self.layers = nn.ModuleList(
            [
                DFlashQwen3DecoderLayer(config, start_layer_idx + i)
                for i in range(config.num_hidden_layers)
            ]
        )

        self.fc = neuron_nn.ColumnParallelLinear(
            len(config.target_layer_ids) * config.hidden_size,
            config.hidden_size,
            bias=False,
            gather_output=True,
            dtype=dtype,
            tp_group=get_tp_group().device_group,
        )
        if config.hidden_is_padded:
            tp = get_tp_group().world_size
            set_weight_loader(
                self.fc.weight,
                _fc_padded_loader(
                    len(config.target_layer_ids),
                    config.unpadded_hidden_size,
                    config.hidden_size,
                    tp,
                    config.target_hidden_pad_groups,
                ),
            )
        self.hidden_norm = _make_norm(config)
        self.norm = _make_norm(config)
        self.rotary_emb = _make_rotary(config)
        if config.hidden_is_padded and config.target_hidden_pad_groups > 1:
            self._apply_target_hidden_layout(config)

        # (sliding_window, causal) of each draft layer. A draft without
        # layer_types gives (None, False) for every layer: one non-causal
        # block mask over the full context.
        self.layer_attention = [
            config.layer_attention(i) for i in range(config.num_hidden_layers)
        ]
        for window, _ in self.layer_attention:
            # The mask applies the window to the context keys only. Inside the
            # block every query must reach the bonus token.
            if window is not None and window < config.block_size:
                raise ValueError(
                    f"DFlash sliding_window ({window}) must be at least the "
                    f"draft block size ({config.block_size})."
                )

        # The checkpoint omits this embedding; alias_target_head supplies its weight.
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=dtype,
            tp_group=get_tp_group().device_group,
        )

    def _apply_target_hidden_layout(self, config: DFlashConfig) -> None:
        """Put the hidden axis of every layer weight in a deinterleaved target layout.

        The shared Qwen3 loaders pad the hidden axis at the tail. A target with
        ``target_hidden_pad_groups > 1`` (MXFP4 GPT-OSS) deinterleaves it, so the
        draft's residual stream, which it shares with the target's embedding,
        LM head and hidden states, must use the same layout. Wrap the loaders
        of the weights with a hidden axis (norms and fc have their own).
        """
        g, Hp = config.target_hidden_pad_groups, config.hidden_size
        for layer in self.layers:
            a, m = layer.self_attn, layer.mlp
            for param, dim in (
                (a.qkv_proj_weight, 0),  # [H, q + 2kv]
                (a.o_proj_weight, 1),  # [q, H]
                (m.gate_proj_weight, 0),  # [H, I]
                (m.up_proj_weight, 0),
                (m.down_proj_weight, 1),  # [I, H]
            ):
                set_weight_loader(
                    param, in_target_hidden_layout(get_weight_loader(param), dim, Hp, g)
                )
            if a.o_proj_bias is not None:
                set_weight_loader(
                    a.o_proj_bias,
                    in_target_hidden_layout(get_weight_loader(a.o_proj_bias), 0, Hp, g),
                )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed the flattened draft block with the target's embedding table."""
        return self.embed_tokens(input_ids, scatter_tokens=False)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,  # [B*S_q] query-block token ids ([bonus, mask...])
        positions: torch.Tensor,  # [B*S_q] query-token positions
        attn_metadata: dict,
    ) -> torch.Tensor:
        """Run a draft block over context KV populated by the wrapper."""
        hidden_states = self.embed_input_ids(input_ids)
        cos, sin = self.rotary_emb(
            positions, device=hidden_states.device, dtype=hidden_states.dtype
        )

        # Build the masks on device. Layers with the same attention mode share
        # one mask; a draft without layer_types builds one non-causal mask for
        # all layers (the same graph as before per-layer modes existed). Tests
        # may provide a precomputed mask for all layers through attention
        # metadata.
        attn0 = self.layers[0].self_attn
        layer0_meta = attn_metadata[f"layers.{attn0.layer_idx}.self_attn"]
        fixed_mask = layer0_meta.get("attention_mask", None)
        layer_attention = getattr(
            self, "layer_attention", [(None, False)] * len(self.layers)
        )
        masks: dict[tuple, torch.Tensor] = {}
        for i, layer in enumerate(self.layers):
            if fixed_mask is not None:
                attention_mask = fixed_mask
            else:
                mode = layer_attention[i]
                # The draft layers can sit in several KV-cache groups; each
                # group has its own block table, of the same width for the
                # full-attention groups. One mask per mode and geometry.
                meta = attn_metadata[f"layers.{layer.self_attn.layer_idx}.self_attn"]
                key = (
                    mode,
                    meta["block_table_tensor"].shape[0],
                    int(meta["max_blocks_per_seq"]),
                    meta["block_size"],
                )
                if key not in masks:
                    masks[key] = self._build_block_mask(positions, meta, *mode)
                attention_mask = masks[key]
            hidden_states = layer(
                hidden_states, (cos, sin), attn_metadata, attention_mask
            )
        return self.norm(hidden_states)

    def _build_block_mask(
        self,
        positions: torch.Tensor,
        layer_meta: dict,
        sliding_window: int | None,
        causal: bool,
    ) -> torch.Tensor:
        """Build the decode mask of the query block for one attention mode.

        Every query token sees the context keys below the first block position
        (the sequence length). A sliding layer sees only the context keys in
        ``(p - sliding_window, p]`` of query position ``p``. A causal layer
        sees the block keys at or below its own position; a non-causal layer
        sees the full block.

        The default mode (full, non-causal) may use the NKI mask kernel, as
        before. The sliding and causal modes use the PyTorch build: the
        SOV-Transcribe DFlash bring-up measured about half the acceptance with
        the kernel-built mask at LNC=2 and 2-8 requests per step.
        """
        attn0 = self.layers[0].self_attn
        bs = layer_meta["block_table_tensor"].shape[0]
        block_size = layer_meta["block_size"]
        s_prior = layer_meta["max_blocks_per_seq"] * block_size
        s_active = positions.shape[0] // bs
        pos_ids = positions.view(1, bs * s_active).to(torch.float32)
        if sliding_window is None and not causal:
            return gen_attention_decode_mask(
                pos_ids=pos_ids,
                bs=bs,
                q_head=attn0.num_attention_heads_per_rank,
                s_active=s_active,
                s_prior=s_prior,
                block_len=block_size,
                kv_heads=cache_kv_heads(attn0.v_cache),
                is_causal=False,
            )
        start_pos = None
        if sliding_window is not None:
            start_pos = torch.clamp(pos_ids - (sliding_window - 1), min=0.0)
        return gen_attention_decode_mask(
            pos_ids=pos_ids,
            bs=bs,
            q_head=attn0.num_attention_heads_per_rank,
            s_active=s_active,
            s_prior=s_prior,
            start_pos=start_pos,
            block_len=block_size,
            kv_heads=cache_kv_heads(attn0.v_cache),
            is_causal=causal,
            use_kernel=False,
        )

    def _build_fused_kv_buffers(self) -> None:
        """Stack layer K/V weights (and biases) for one context projection matmul."""

        first_qkv_weight = self.layers[0].self_attn.qkv_proj_weight
        has_bias = self.layers[0].self_attn.qkv_proj_bias is not None
        if first_qkv_weight.is_meta:
            fused_kv_size = sum(2 * layer.self_attn.kv_size for layer in self.layers)
            self._fused_kv_weight = first_qkv_weight.new_empty(
                (fused_kv_size, first_qkv_weight.shape[0])
            )
            self._fused_kv_bias = (
                first_qkv_weight.new_empty((fused_kv_size,)) if has_bias else None
            )
            return

        kv_weights = []
        kv_biases = []
        for layer in self.layers:
            attn = layer.self_attn
            q_size, kv_size = attn.q_size, attn.kv_size

            qkv_cpu = attn.qkv_proj_weight.detach().cpu()
            k_w = qkv_cpu[:, q_size : q_size + kv_size]
            v_w = qkv_cpu[:, q_size + kv_size :]
            kv_weights.append(torch.cat([k_w.t(), v_w.t()], dim=0))
            if has_bias:
                kv_biases.append(attn.qkv_proj_bias.detach().cpu()[q_size:])

        device = first_qkv_weight.device
        self._fused_kv_weight = torch.cat(kv_weights, dim=0).to(device)
        self._fused_kv_bias = (
            torch.cat(kv_biases, dim=0).to(device) if has_bias else None
        )

    @torch.no_grad()
    def precompute_and_store_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor,
    ) -> None:
        """Project target auxiliary states into every draft layer's KV cache.

        Args:
            context_states: Concatenated target states ``[num_ctx, n_target * H]``.
            context_positions: Position per context token ``[num_ctx]``.
            context_slot_mapping: Paged-cache slot per token ``[num_ctx]``, or
                one such tensor per draft layer (draft layers in several
                KV-cache groups).
        """

        assert hasattr(self, "_fused_kv_weight"), (
            "call bind_kv_cache (which builds the fused KV weight) before precompute"
        )

        L = len(self.layers)
        attn0 = self.layers[0].self_attn
        if isinstance(context_slot_mapping, torch.Tensor):
            slots_per_layer = [context_slot_mapping] * L
        else:
            slots_per_layer = list(context_slot_mapping)
            assert len(slots_per_layer) == L, (
                f"one context slot mapping per draft layer: got "
                f"{len(slots_per_layer)} for {L} layers"
            )
        # The fused weight contains only this rank's KV heads.
        nkv, hd = attn0.num_key_value_heads_per_rank, attn0.head_dim
        num_ctx = context_states.shape[0]

        ctx = self.hidden_norm(self.fc(context_states))
        all_kv_flat = nn.functional.linear(
            ctx, self._fused_kv_weight, getattr(self, "_fused_kv_bias", None)
        )

        all_kv = all_kv_flat.view(num_ctx, L, 2, nkv, hd).permute(2, 1, 0, 3, 4)
        all_k = all_kv[0]
        all_v = all_kv[1]

        cos, sin = self.rotary_emb(
            context_positions, device=ctx.device, dtype=ctx.dtype
        )
        cos = cos[:, None, :]
        sin = sin[:, None, :]

        block_size = attn0.k_cache.shape[2]
        head_idx = torch.arange(nkv, device=ctx.device).repeat_interleave(num_ctx)
        put_idx: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            slots = slots_per_layer[i]
            if id(slots) not in put_idx:
                put_idx[id(slots)] = (
                    (slots // block_size).repeat(nkv),
                    (slots % block_size).repeat(nkv),
                )
            block_idx_put, pos_idx_put = put_idx[id(slots)]
            k = attn.k_norm(all_k[i])
            k = k * cos + _rotate_half(k) * sin
            v = all_v[i]

            k_flat = k.transpose(0, 1).reshape(-1, hd)
            v_flat = v.transpose(0, 1).reshape(-1, hd)

            attn.k_cache.index_put_(
                (block_idx_put, head_idx, pos_idx_put), k_flat.to(attn.k_cache.dtype)
            )
            attn.v_cache.index_put_(
                (block_idx_put, head_idx, pos_idx_put), v_flat.to(attn.v_cache.dtype)
            )


# =============================================================================
# CausalLM Wrapper
# =============================================================================


class DFlashQwen3ForCausalLM(nn.Module):
    """DFlash drafter with block forward and token selection."""

    # These checkpoint weights are supplied by the target after loading.
    has_own_embed_tokens = False
    has_own_lm_head = False

    def __init__(self, config: DFlashConfig, start_layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.model = DFlashQwen3Model(config, start_layer_idx=start_layer_idx)
        self.num_speculative_tokens = config.block_size - 1

        self.tp_group = get_tp_group()
        self.world_size = self.tp_group.world_size
        self.on_device_sampling_config = (
            config.neuron_config.on_device_sampling_config
            if config.neuron_config is not None
            else None
        )
        self._return_logits = (
            config.neuron_config is not None
            and config.neuron_config.debug_logits_dir is not None
        )

        # Keep logits sharded when the distributed sampler can consume them.
        self.lm_head = neuron_nn.ColumnParallelLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            dtype=config.torch_dtype,
            gather_output=self.on_device_sampling_config is None,
            tp_group=self.tp_group.device_group,
        )

        if self.on_device_sampling_config is not None:
            self.sampler = Sampler(
                self.on_device_sampling_config,
                process_group=self.tp_group.device_group,
            )

    @torch.no_grad()
    def forward(
        self,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        last_token_indices: torch.Tensor,
        attn_metadata: dict,
        raw_sampled_token_ids: torch.Tensor,
        prev_sampled_token_ids: torch.Tensor,
        prev_num_draft_tokens: torch.Tensor,
        req_indices_per_token: torch.Tensor,
        cur_num_draft_tokens: torch.Tensor,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        """Prepare and run one complete block-parallel proposal."""
        (
            input_ids,
            positions,
            draft_attn_metadata,
            keep_idx,
            context_positions,
            context_slot_mapping,
            bonus_token_ids,
        ) = self._prepare_proposal_inputs(
            target_positions=target_positions,
            target_hidden_states=target_hidden_states,
            last_token_indices=last_token_indices,
            attn_metadata=attn_metadata,
            raw_sampled_token_ids=raw_sampled_token_ids,
            prev_sampled_token_ids=prev_sampled_token_ids,
            prev_num_draft_tokens=prev_num_draft_tokens,
            req_indices_per_token=req_indices_per_token,
            cur_num_draft_tokens=cur_num_draft_tokens,
        )

        draft_token_ids, logits = self.propose_block(
            target_hidden_states,
            context_positions,
            context_slot_mapping,
            input_ids,
            positions,
            draft_attn_metadata,
            keep_idx,
        )

        batch_size = last_token_indices.shape[0]
        block_len = self.config.block_size
        num_drafts = self._num_verified_drafts()
        draft_token_ids = draft_token_ids.view(batch_size, block_len - 1).to(
            torch.int32
        )
        if num_drafts < block_len - 1:
            # The draft block keeps all block_len tokens, so the first
            # num_drafts drafts are the same tokens as at full width. The
            # target verifies only those.
            draft_token_ids = draft_token_ids[:, :num_drafts].contiguous()
            logits = logits.view(batch_size, block_len - 1, -1)[:, :num_drafts]
            logits = logits.reshape(batch_size * num_drafts, -1)
        draft_and_bonus_token_ids = torch.cat(
            [bonus_token_ids.view(batch_size, 1), draft_token_ids], dim=1
        )
        if self._return_logits:
            return draft_and_bonus_token_ids, draft_token_ids, logits
        return draft_and_bonus_token_ids, draft_token_ids

    @torch.no_grad()
    def propose_block(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        draft_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write the context KV, run one query block, and sample its drafts.

        Runs :meth:`write_context_kv` and then :meth:`propose_query_block`.

        Args:
            context_states: ``[C, n * H]`` target auxiliary hidden states.
            context_positions: ``[C]`` position of each context token.
            context_slot_mapping: ``[C]`` draft KV-cache slot of each context
                token. A token that must not write KV names the null slot.
            input_ids: ``[R * block_size]`` query-block token ids.
            positions: ``[R * block_size]`` query-token positions.
            attn_metadata: Per-layer metadata of the draft layers. Its
                ``slot_mapping`` holds the KV-write slots of the query tokens.
            draft_indices: ``[R * (block_size - 1)]`` query-token indices whose
                hidden states predict the drafts.

        Returns:
            ``(draft_token_ids, logits)``: the flat drafts in request order,
            and the logits they were sampled from.
        """
        self.write_context_kv(context_states, context_positions, context_slot_mapping)
        return self.propose_query_block(
            input_ids, positions, attn_metadata, draft_indices
        )

    @torch.no_grad()
    def write_context_kv(
        self,
        context_states: torch.Tensor,
        context_positions: torch.Tensor,
        context_slot_mapping: torch.Tensor,
    ) -> None:
        """Project target states into every draft layer's KV cache.

        Args:
            context_states: ``[C, n * H]`` target auxiliary hidden states.
            context_positions: ``[C]`` position of each context token.
            context_slot_mapping: ``[C]`` draft KV-cache slot of each context
                token. A token that must not write KV names the null slot.
        """
        self.model.precompute_and_store_context_kv(
            context_states, context_positions, context_slot_mapping
        )

    @torch.no_grad()
    def propose_query_block(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: dict,
        draft_indices: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one query block over the cached context and sample its drafts.

        Each request owns ``block_size`` consecutive query tokens
        ``[bonus, mask, ..., mask]``. The query tokens attend the context KV
        below their first position and each other.

        Args:
            input_ids: ``[R * block_size]`` query-block token ids.
            positions: ``[R * block_size]`` query-token positions.
            attn_metadata: Per-layer metadata of the draft layers. Its
                ``slot_mapping`` holds the KV-write slots of the query tokens.
            draft_indices: ``[R * (block_size - 1)]`` query-token indices whose
                hidden states predict the drafts.

        Returns:
            ``(draft_token_ids, logits)``: the flat drafts in request order,
            and the logits they were sampled from.
        """
        hidden_states = self.model(input_ids, positions, attn_metadata)
        drafts_hidden = torch.index_select(hidden_states, 0, draft_indices)
        logits = self.lm_head(drafts_hidden)
        return self._sample_draft_tokens(logits), logits

    def _prepare_proposal_inputs(
        self,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        last_token_indices: torch.Tensor,
        attn_metadata: dict,
        raw_sampled_token_ids: torch.Tensor,
        prev_sampled_token_ids: torch.Tensor,
        prev_num_draft_tokens: torch.Tensor,
        req_indices_per_token: torch.Tensor,
        cur_num_draft_tokens: torch.Tensor,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        dict,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Build proposal positions, slots, metadata, and query tokens on device."""
        batch_size = last_token_indices.shape[0]
        device = target_hidden_states.device
        block_len = self.config.block_size
        vocab_size = self.config.vocab_size

        valid_mask = (raw_sampled_token_ids != -1) & (
            raw_sampled_token_ids < vocab_size
        )
        valid_count = valid_mask.sum(dim=1)
        target_positions = _correct_target_positions_for_async(
            target_positions,
            prev_sampled_token_ids,
            prev_num_draft_tokens,
            req_indices_per_token,
            vocab_size,
        )

        bonus_pos = target_positions[last_token_indices]
        seq_lens = _current_seq_lens(
            bonus_pos,
            raw_sampled_token_ids,
            prev_sampled_token_ids,
            prev_num_draft_tokens,
            cur_num_draft_tokens,
            vocab_size,
            self.num_speculative_tokens,
            valid_per_req=valid_count,
        )
        block_offsets = torch.arange(block_len, device=device)
        block_positions = (seq_lens[:, None] + block_offsets[None, :]).reshape(-1)

        attn0 = self.model.layers[0].self_attn
        kv_block_size = attn0.k_cache.shape[2]

        # Recover each flattened target row's request id from the per-request
        # last-row boundaries, then map each token/row to its paged KV slot.
        num_ctx = target_hidden_states.shape[0]
        ctx_rows = torch.arange(num_ctx, device=device)
        ctx_req = (ctx_rows[:, None] > last_token_indices[None, :]).sum(dim=1)
        ctx_is_pad = ctx_req >= batch_size
        ctx_req = torch.clamp(ctx_req, max=batch_size - 1)
        block_req = torch.arange(batch_size * block_len, device=device) // block_len
        num_drafts = self._num_verified_drafts()

        # The draft layers can sit in several full-attention KV-cache groups
        # (a hybrid target splits a large draft over the groups of its full
        # layers). Each group has its own block table, so each gets its own
        # slots. The groups share one metadata dict per group.
        draft_attn_metadata: dict[str, dict] = {}
        context_slots_per_layer: list[torch.Tensor] = []
        per_group: dict[int, tuple[dict, torch.Tensor]] = {}
        for layer in self.model.layers:
            name = f"layers.{layer.self_attn.layer_idx}.self_attn"
            base_meta = attn_metadata[name]
            if id(base_meta) not in per_group:
                kv_block_table = base_meta["block_table_tensor"][0:batch_size].to(
                    torch.int32
                )
                kv_max_blocks_per_seq = int(base_meta["max_blocks_per_seq"])
                context_slot_mapping = _paged_slots(
                    target_positions,
                    ctx_req,
                    kv_block_table,
                    kv_block_size,
                    kv_max_blocks_per_seq,
                )
                context_slot_mapping = torch.where(
                    ctx_is_pad,
                    torch.zeros_like(context_slot_mapping),
                    context_slot_mapping,
                )
                block_slot_mapping = _paged_slots(
                    block_positions,
                    block_req,
                    kv_block_table,
                    kv_block_size,
                    kv_max_blocks_per_seq,
                )
                if num_drafts < block_len - 1:
                    # The scheduler reserves slots only for num_drafts + 1
                    # positions past the verify rows, and _paged_slots clamps a
                    # position past the block table to its last column, which
                    # can hold live KV near max_model_len. The KV of the query
                    # offsets above num_drafts is never read again (the next
                    # step writes the context KV of every position below its
                    # block first), so send it to the null slot.
                    keep_write = (block_offsets <= num_drafts).repeat(batch_size)
                    block_slot_mapping = torch.where(
                        keep_write,
                        block_slot_mapping,
                        torch.zeros_like(block_slot_mapping),
                    )
                per_layer = {
                    "slot_mapping": block_slot_mapping,
                    "block_size": kv_block_size,
                    "block_table_tensor": kv_block_table,
                    "max_blocks_per_seq": kv_max_blocks_per_seq,
                }
                per_group[id(base_meta)] = (per_layer, context_slot_mapping)
            per_layer, context_slot_mapping = per_group[id(base_meta)]
            draft_attn_metadata[name] = per_layer
            context_slots_per_layer.append(context_slot_mapping)
        context_slot_mapping = (
            context_slots_per_layer[0]
            if len(per_group) == 1
            else context_slots_per_layer
        )

        # Extract each request's last valid sampled token as the bonus token.
        last_valid_idx = torch.clamp(valid_count - 1, min=0)
        bonus_token_ids = (
            raw_sampled_token_ids.gather(1, last_valid_idx.unsqueeze(1).to(torch.long))
            .squeeze(1)
            .to(torch.int32)
        )
        bonus_token_ids = torch.where(
            valid_count > 0,
            bonus_token_ids,
            torch.zeros_like(bonus_token_ids),
        )

        # Build [bonus, mask, mask, ..., mask] block for each request, flattened.
        mask_token_ids = torch.full(
            (batch_size, block_len - 1),
            self.config.mask_token_id,
            dtype=bonus_token_ids.dtype,
            device=device,
        )
        input_ids = torch.cat(
            [bonus_token_ids.view(batch_size, 1), mask_token_ids], dim=1
        ).reshape(-1)

        # Used during sampling to select only draft positions from the block output.
        keep_offsets = torch.arange(1, block_len, device=device)
        keep_idx = (
            torch.arange(batch_size, device=device)[:, None] * block_len
            + keep_offsets[None, :]
        ).reshape(-1)

        return (
            input_ids,
            block_positions,
            draft_attn_metadata,
            keep_idx,
            target_positions,
            context_slot_mapping,
            bonus_token_ids,
        )

    def _num_verified_drafts(self) -> int:
        """Return the drafts per request that the target verifies.

        This is ``num_speculative_tokens``, which can be less than the
        checkpoint width ``block_size - 1``. The query block always has
        ``block_size`` tokens.

        Raises:
            ValueError: If the width is not in ``[1, block_size - 1]``.
        """
        num_drafts = int(self.num_speculative_tokens)
        block_len = self.config.block_size
        if not 1 <= num_drafts <= block_len - 1:
            raise ValueError(
                f"DFlash num_speculative_tokens ({num_drafts}) must be between 1 "
                f"and block_size - 1 ({block_len - 1})"
            )
        return num_drafts

    def _sample_draft_tokens(self, logits: torch.Tensor) -> torch.Tensor:
        if self.on_device_sampling_config is not None:
            return self.sampler(
                logits,
                tp_rank=self.tp_group.rank_in_group_tensor,
            ).to(torch.int32)
        return torch.argmax(logits, dim=-1).to(torch.int32)

    @classmethod
    def from_configs(
        cls,
        config,
        start_layer_idx: int = 0,
        neuron_config: NeuronConfig | None = None,
    ):
        return cls(
            DFlashConfig.from_configs(config, neuron_config),
            start_layer_idx=start_layer_idx,
        )

    def load_weights(
        self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None
    ) -> None:
        """
        Load the z-lab checkpoint with rank-sharded, fused-QKV mapping.
        """

        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        tp_rank = get_tensor_model_parallel_rank()
        tp_size = get_tensor_model_parallel_world_size()

        mappings = {}
        mappings["model.fc.weight"] = "fc.weight"
        mappings["model.hidden_norm.weight"] = "hidden_norm.weight"
        mappings["model.norm.weight"] = "norm.weight"

        for layer_id in range(len(self.model.layers)):
            ckpt_prefix = f"layers.{layer_id}"
            mappings[f"model.layers.{layer_id}.self_attn.qkv_proj_weight"] = [
                f"{ckpt_prefix}.self_attn.q_proj.weight",
                f"{ckpt_prefix}.self_attn.k_proj.weight",
                f"{ckpt_prefix}.self_attn.v_proj.weight",
            ]
            mappings[f"model.layers.{layer_id}.self_attn.o_proj_weight"] = (
                f"{ckpt_prefix}.self_attn.o_proj.weight"
            )
            if self.config.attention_bias:
                mappings[f"model.layers.{layer_id}.self_attn.qkv_proj_bias"] = [
                    f"{ckpt_prefix}.self_attn.q_proj.bias",
                    f"{ckpt_prefix}.self_attn.k_proj.bias",
                    f"{ckpt_prefix}.self_attn.v_proj.bias",
                ]
                mappings[f"model.layers.{layer_id}.self_attn.o_proj_bias"] = (
                    f"{ckpt_prefix}.self_attn.o_proj.bias"
                )

            mappings[f"model.layers.{layer_id}.self_attn.q_norm.weight"] = (
                f"{ckpt_prefix}.self_attn.q_norm.weight"
            )
            mappings[f"model.layers.{layer_id}.self_attn.k_norm.weight"] = (
                f"{ckpt_prefix}.self_attn.k_norm.weight"
            )

            mappings[f"model.layers.{layer_id}.mlp.gate_proj_weight"] = (
                f"{ckpt_prefix}.mlp.gate_proj.weight"
            )
            mappings[f"model.layers.{layer_id}.mlp.up_proj_weight"] = (
                f"{ckpt_prefix}.mlp.up_proj.weight"
            )
            mappings[f"model.layers.{layer_id}.mlp.down_proj_weight"] = (
                f"{ckpt_prefix}.mlp.down_proj.weight"
            )

            mappings[f"model.layers.{layer_id}.input_layernorm.weight"] = (
                f"{ckpt_prefix}.input_layernorm.weight"
            )
            mappings[f"model.layers.{layer_id}.post_attention_layernorm.weight"] = (
                f"{ckpt_prefix}.post_attention_layernorm.weight"
            )

        # Embedding and LM heads are shared with target.
        expected_absent = set()
        if not self.has_own_embed_tokens:
            expected_absent.add("model.embed_tokens.weight")
        if not self.has_own_lm_head:
            expected_absent.add("lm_head.weight")

        # Subclasses (DFlash 2) add their own weights.
        mappings.update(getattr(self, "_extra_mappings", {}))

        checkpoint = SafetensorsCheckpoint(checkpoint_path, cache_dir=cache_dir)
        rank_sharded = checkpoint.load_sharded_pipelined(
            tp_rank,
            tp_size,
            self,
            mappings,
            device,
            strict=False,
        ).state_dict
        missing, unexpected = self.load_state_dict(
            rank_sharded, strict=False, assign=True
        )
        real_missing = set(missing) - expected_absent
        assert not real_missing, f"unexpected missing weights: {sorted(real_missing)}"
        assert not unexpected, (
            f"unexpected weights in checkpoint: {sorted(set(unexpected))}"
        )

        with torch.no_grad():
            if not self.has_own_embed_tokens and self.model.embed_tokens.weight.is_meta:
                self.model.embed_tokens.weight = nn.Parameter(
                    torch.empty_like(self.model.embed_tokens.weight, device=device),
                    requires_grad=False,
                )
            if not self.has_own_lm_head and self.lm_head.weight.is_meta:
                self.lm_head.weight = nn.Parameter(
                    torch.empty_like(self.lm_head.weight, device=device),
                    requires_grad=False,
                )

    def alias_target_head(self, target_model: nn.Module) -> None:
        target_embed = target_model.model.embed_tokens
        target_lm_head = target_model.lm_head

        if not self.has_own_embed_tokens:
            dst = self.model.embed_tokens.weight
            src = target_embed.weight
            assert dst.shape == src.shape, (
                f"embed alias shape mismatch: draft {tuple(dst.shape)} != "
                f"target {tuple(src.shape)}"
            )
            self.model.embed_tokens.weight = target_embed.weight

        if not self.has_own_lm_head:
            # The draft borrows the target's lm_head weight, so it must use the
            # target's weight layout: "out_in" -> F.linear, "in_out" -> matmul.
            # The dense MXFP8 target stores lm_head as "in_out" (see
            # model_mxfp8.py); BF16 targets keep the default "out_in". Mirror the
            # target's layout before aliasing so the shapes match and the draft's
            # forward runs the matching matmul path.
            target_layout = getattr(target_lm_head, "weight_layout", "out_in")
            assert (
                self.lm_head.in_features == target_lm_head.in_features
                and self.lm_head.out_features == target_lm_head.out_features
            ), (
                "lm_head alias dim mismatch: draft "
                f"(in={self.lm_head.in_features}, out={self.lm_head.out_features}) "
                f"!= target (in={target_lm_head.in_features}, "
                f"out={target_lm_head.out_features})"
            )
            self.lm_head.weight_layout = target_layout
            self.lm_head.weight = target_lm_head.weight

    def get_kv_spec(self) -> KVSpec:
        layers = []
        for layer in self.model.layers:
            attn = layer.self_attn
            layer_name = f"layers.{attn.layer_idx}.self_attn"
            layers.append(
                LayerSpec(
                    name=layer_name,
                    num_kv_heads=attn.num_key_value_heads_per_rank,
                    head_size=attn.head_dim,
                    dtype=attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            )
        return KVSpec(layers=layers)

    def bind_kv_cache(self, kv_caches: dict[str, list[torch.Tensor]]):
        for layer in self.model.layers:
            attn = layer.self_attn
            layer_name = f"layers.{attn.layer_idx}.self_attn"
            if layer_name not in kv_caches:
                raise RuntimeError(f"KV cache for layer {layer_name} not initialized")
            attn.k_cache = kv_caches[layer_name][0]
            attn.v_cache = kv_caches[layer_name][1]

        self.model._build_fused_kv_buffers()
