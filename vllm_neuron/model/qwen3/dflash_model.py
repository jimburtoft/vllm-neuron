# SPDX-License-Identifier: Apache-2.0
"""Qwen3-based DFlash drafter for block-parallel speculative decoding.

The drafter projects target auxiliary hidden states into its context KV cache,
then predicts a masked token block with non-causal attention. Its embedding and
LM head are aliased from the target model.
"""

import os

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
from vllm_neuron import envs
from vllm_neuron.functional.argmax import sharded_greedy_argmax
import vllm_neuron.nn as neuron_nn
from vllm_neuron.nn.embedding import VocabDimShardedEmbedding
from vllm_neuron.nn.sampler import Sampler
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint
from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

_FP8_KV_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
# Task 059: sliding draft layers read only their window's block frame
# (VLLM_NEURON_DFLASH_SWA_TRIM=1); off by default.
_DFLASH_SWA_TRIM = os.environ.get("VLLM_NEURON_DFLASH_SWA_TRIM", "0") == "1"
# Task 059: LM head + argmax only on the verified draft rows (exact).
_DFLASH_TRIM_HEAD = os.environ.get("VLLM_NEURON_DFLASH_TRIM_HEAD", "0") == "1"
# Headroom over the analytic |K| / |V| bounds (bf16 rounding of the normed inputs).
_FP8_KV_BOUND_MARGIN = 1.125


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
    # A padded row can get a negative position (see spec_decode_correction); clamp it.
    return (target_positions - prev_num_rejected[req_indices_per_token]).clamp(min=0)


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


# =============================================================================
# Decoder Layer
# =============================================================================


class DFlashQwen3DecoderLayer(nn.Module):
    def __init__(self, config: DFlashConfig, layer_idx: int):
        super().__init__()
        self.self_attn = Qwen3Attention(config, layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )
        self.post_attention_layernorm = Qwen3RMSNorm(
            config.hidden_size, config.rms_norm_eps, config.torch_dtype
        )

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
        self.hidden_norm = Qwen3RMSNorm(config.hidden_size, config.rms_norm_eps, dtype)
        self.norm = Qwen3RMSNorm(config.hidden_size, config.rms_norm_eps, dtype)
        self.rotary_emb = Qwen3RotaryEmbedding(config)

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

        # Draft mask build options. They change only how the mask is built and
        # stored, not its values. By default each of the s_active active rows
        # is written with its own row write, which the traced graph lowers to
        # one full-mask select_scatter per row, in fp32.
        self._mask_options: dict = {}
        if envs.VLLM_NEURON_DFLASH_FAST_MASK:
            self._mask_options["single_overlay"] = True
        if envs.VLLM_NEURON_DFLASH_MASK_U8:
            self._mask_options["out_dtype"] = torch.uint8

        # The checkpoint omits this embedding; alias_target_head supplies its weight.
        self.embed_tokens = VocabDimShardedEmbedding(
            vocab_size=config.vocab_size,
            embed_dim=config.hidden_size,
            dtype=dtype,
            tp_group=get_tp_group().device_group,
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
        # one mask: a draft without layer_types builds one non-causal mask for
        # all layers. Tests may provide a precomputed mask for all layers
        # through attention metadata.
        # Build them with torch ops, not the gen_mask_tkg_hbm kernel. At LNC=2
        # with 2 to 8 requests per step, the kernel-built mask in this graph
        # roughly halves DFlash acceptance; the target output stays correct.
        # On its own the kernel returns the same mask as torch. The mask is
        # small, so the torch build adds no measurable time.
        attn0 = self.layers[0].self_attn
        layer0_meta = attn_metadata[f"layers.{attn0.layer_idx}.self_attn"]
        fixed_mask = layer0_meta.get("attention_mask", None)
        layer_attention = getattr(
            self, "layer_attention", [(None, False)] * len(self.layers)
        )
        masks: dict[tuple[int | None, bool], torch.Tensor] = {}
        trimmed: dict[int, tuple[dict, torch.Tensor]] = {}
        for i, layer in enumerate(self.layers):
            mode = layer_attention[i]
            layer_meta_all = attn_metadata
            if fixed_mask is not None:
                attention_mask = fixed_mask
            else:
                window = mode[0]
                meta = layer0_meta
                if window is not None and _DFLASH_SWA_TRIM:
                    # Task 059: a sliding layer reads only the frame of blocks
                    # that holds (p - window, p] of its queries, as the target's
                    # SWA decode does, instead of the full context bucket.
                    if window not in trimmed:
                        trimmed[window] = self._swa_trimmed_meta(layer0_meta, positions, window)
                    meta, offset = trimmed[window]
                    if offset is not None:
                        name = f"layers.{layer.self_attn.layer_idx}.self_attn"
                        layer_meta_all = dict(attn_metadata)
                        layer_meta_all[name] = dict(attn_metadata[name])
                        layer_meta_all[name]["block_table_tensor"] = meta["block_table_tensor"]
                        layer_meta_all[name]["max_blocks_per_seq"] = meta["max_blocks_per_seq"]
                if mode not in masks:
                    mask_pos = positions
                    if window is not None and _DFLASH_SWA_TRIM and trimmed[window][1] is not None:
                        bs = meta["block_table_tensor"].shape[0]
                        s_active = positions.shape[0] // bs
                        mask_pos = (
                            positions.view(bs, s_active) - trimmed[window][1].view(bs, 1)
                        ).reshape(-1)
                    masks[mode] = self._build_block_mask(mask_pos, meta, *mode)
                attention_mask = masks[mode]
            hidden_states = layer(
                hidden_states, (cos, sin), layer_meta_all, attention_mask
            )
        return self.norm(hidden_states)

    @staticmethod
    def _swa_frame_blocks(window: int, block_size: int, bs: int, s_active: int) -> int:
        """Blocks of the sliding-layer read frame (aligned as the target's SWA frame).

        The frame must hold every context key in (p - window, p] of every query of
        a request's block: window + s_active tokens past a block boundary. It is
        rounded up to P_MAX * LNC tokens, the alignment of attention_tkg's s_prior
        sharding (and to 2 * LNC * P_MAX tokens when bs does not split over LNC).
        """
        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        p_max, lnc = 128, get_logical_nc_config()
        need = -(-(window + s_active + block_size) // block_size)
        per_align = max(1, (p_max * lnc) // block_size)
        n = -(-need // per_align) * per_align
        if bs % lnc != 0:
            n = max(n, (2 * lnc * p_max) // block_size)
        return n

    def _swa_trimmed_meta(self, layer_meta: dict, positions: torch.Tensor, window: int):
        """(meta, offset): the layer metadata with the block table trimmed to the
        sliding frame, and the per-request token offset of the frame start.
        ``offset`` is None when the frame is not smaller than the context bucket."""
        bt = layer_meta["block_table_tensor"]
        bs = bt.shape[0]
        block_size = layer_meta["block_size"]
        max_blocks = int(layer_meta["max_blocks_per_seq"])
        s_active = positions.shape[0] // bs
        n = self._swa_frame_blocks(window, block_size, bs, s_active)
        if n >= max_blocks:
            return layer_meta, None
        last = positions.view(bs, s_active)[:, -1].to(torch.int64)
        start_block = torch.clamp(last // block_size - n + 1, min=0)
        idx = start_block.view(bs, 1) + torch.arange(n, device=bt.device, dtype=torch.int64).view(1, n)
        # Columns past the table hold positions above every query: masked.
        idx = idx.clamp(max=max_blocks - 1)
        table = torch.gather(bt, 1, idx).to(bt.dtype)
        meta = dict(layer_meta)
        meta["block_table_tensor"] = table
        meta["max_blocks_per_seq"] = n
        return meta, (start_block * block_size).to(positions.dtype)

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
        sees the block keys at or below its own position, a non-causal layer
        sees the full block.
        """
        attn0 = self.layers[0].self_attn
        bs = layer_meta["block_table_tensor"].shape[0]
        block_size = layer_meta["block_size"]
        s_prior = layer_meta["max_blocks_per_seq"] * block_size
        s_active = positions.shape[0] // bs
        pos_ids = positions.view(1, bs * s_active).to(torch.float32)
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
            **getattr(self, "_mask_options", {}),
        )

    def _build_fused_kv_buffers(self) -> None:
        """Stack layer K/V weights for one context projection matmul."""

        first_qkv_weight = self.layers[0].self_attn.qkv_proj_weight
        if first_qkv_weight.is_meta:
            fused_kv_size = sum(2 * layer.self_attn.kv_size for layer in self.layers)
            self._fused_kv_weight = first_qkv_weight.new_empty(
                (fused_kv_size, first_qkv_weight.shape[0])
            )
            return

        kv_weights = []
        for layer in self.layers:
            attn = layer.self_attn
            q_size, kv_size = attn.q_size, attn.kv_size

            qkv_cpu = attn.qkv_proj_weight.detach().cpu()
            k_w = qkv_cpu[:, q_size : q_size + kv_size]
            v_w = qkv_cpu[:, q_size + kv_size :]
            kv_weights.append(torch.cat([k_w.t(), v_w.t()], dim=0))

        self._fused_kv_weight = torch.cat(kv_weights, dim=0).to(first_qkv_weight.device)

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
            context_slot_mapping: Paged-cache slot per token ``[num_ctx]``.
        """

        assert hasattr(self, "_fused_kv_weight"), (
            "call bind_kv_cache (which builds the fused KV weight) before precompute"
        )

        L = len(self.layers)
        attn0 = self.layers[0].self_attn
        # The fused weight contains only this rank's KV heads.
        nkv, hd = attn0.num_key_value_heads_per_rank, attn0.head_dim
        num_ctx = context_states.shape[0]

        ctx = self.hidden_norm(self.fc(context_states))
        all_kv_flat = nn.functional.linear(ctx, self._fused_kv_weight)

        all_kv = all_kv_flat.view(num_ctx, L, 2, nkv, hd).permute(2, 1, 0, 3, 4)
        all_k = all_kv[0]
        all_v = all_kv[1]

        cos, sin = self.rotary_emb(
            context_positions, device=ctx.device, dtype=ctx.dtype
        )
        cos = cos[:, None, :]
        sin = sin[:, None, :]

        block_size = attn0.k_cache.shape[2]

        block_idx = context_slot_mapping // block_size
        pos_idx = context_slot_mapping % block_size
        head_idx = torch.arange(nkv, device=ctx.device).repeat_interleave(num_ctx)

        block_idx_put = block_idx.repeat(nkv)
        pos_idx_put = pos_idx.repeat(nkv)

        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            k = attn.k_norm(all_k[i])
            k = k * cos + _rotate_half(k) * sin
            v = all_v[i]

            k_flat = k.transpose(0, 1).reshape(-1, hd)
            v_flat = v.transpose(0, 1).reshape(-1, hd)
            if attn.k_scale is not None and attn.k_cache.dtype in _FP8_KV_DTYPES:
                # FP8 KV: quantize with the drafter's scales (set at KV bind).
                k_flat = (k_flat.to(torch.float32) * attn.k_scale).clamp(
                    -FP8_CLAMP_MAX, FP8_CLAMP_MAX
                )
                v_flat = (v_flat.to(torch.float32) * attn.v_scale).clamp(
                    -FP8_CLAMP_MAX, FP8_CLAMP_MAX
                )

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

        # Draft step options (env flags, read once here, off by default).
        self._sharded_argmax = envs.VLLM_NEURON_DFLASH_SHARDED_ARGMAX
        self._skip_block_kv_write = envs.VLLM_NEURON_DFLASH_SKIP_BLOCK_KV_WRITE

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
        verify_width: torch.Tensor | None = None,
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        """Prepare and run one complete block-parallel proposal.

        ``verify_width`` is an optional tensor whose length is the drafts to
        return in this call. It overrides ``num_speculative_tokens``. Its
        values are not read. None keeps ``num_speculative_tokens``.
        """
        num_drafts = self._num_verified_drafts(verify_width)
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
            # Only a per-call width is passed, so the default call is the same.
            **({} if verify_width is None else {"num_drafts": num_drafts}),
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
        if _DFLASH_TRIM_HEAD and num_drafts < block_len - 1:
            draft_token_ids = draft_token_ids.view(batch_size, num_drafts).to(torch.int32)
        else:
            draft_token_ids = draft_token_ids.view(batch_size, block_len - 1).to(
                torch.int32
            )
        if num_drafts < block_len - 1 and not _DFLASH_TRIM_HEAD:
            # The LM head and the sampler run on all block_len - 1 rows, as at
            # full width, so the kept drafts are the same tokens bit for bit.
            # The target verifies only the first num_drafts.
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
        num_drafts: int | None = None,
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
        first_layer_name = f"layers.{attn0.layer_idx}.self_attn"
        base_meta = attn_metadata[first_layer_name]
        kv_block_size = attn0.k_cache.shape[2]
        kv_block_table = base_meta["block_table_tensor"][0:batch_size].to(torch.int32)
        kv_max_blocks_per_seq = int(base_meta["max_blocks_per_seq"])

        # Recover each flattened target row's request id from the per-request
        # last-row boundaries, then map each token/row to its paged KV slot.
        num_ctx = target_hidden_states.shape[0]
        ctx_rows = torch.arange(num_ctx, device=device)
        ctx_req = (ctx_rows[:, None] > last_token_indices[None, :]).sum(dim=1)
        ctx_is_pad = ctx_req >= batch_size
        ctx_req = torch.clamp(ctx_req, max=batch_size - 1)
        context_slot_mapping = _paged_slots(
            target_positions,
            ctx_req,
            kv_block_table,
            kv_block_size,
            kv_max_blocks_per_seq,
        )
        context_slot_mapping = torch.where(
            ctx_is_pad, torch.zeros_like(context_slot_mapping), context_slot_mapping
        )

        block_req = torch.arange(batch_size * block_len, device=device) // block_len
        block_slot_mapping = _paged_slots(
            block_positions,
            block_req,
            kv_block_table,
            kv_block_size,
            kv_max_blocks_per_seq,
        )
        per_layer = {
            "slot_mapping": block_slot_mapping,
            "block_size": kv_block_size,
            "block_table_tensor": kv_block_table,
            "max_blocks_per_seq": kv_max_blocks_per_seq,
        }
        if getattr(self, "_skip_block_kv_write", False):
            # No step reads the K/V of the query block from the cache. This
            # step reads it as active tokens, and its prior mask stops below
            # the first block position. The next step writes the context K/V
            # of every position below its own block before its block runs, and
            # those positions include every accepted block position.
            per_layer["skip_kv_write"] = True
        draft_attn_metadata = {
            f"layers.{layer.self_attn.layer_idx}.self_attn": per_layer
            for layer in self.model.layers
        }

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

        if num_drafts is None:
            num_drafts = self._num_verified_drafts()
        if num_drafts < block_len - 1:
            # The target verifies only the first num_drafts drafts. The query
            # block keeps all block_len tokens, so the hidden states of the
            # kept rows are the same as at full width. The KV that the query
            # tokens write to the cache is not read again: the block reads its
            # own keys from the active tokens, and the next step writes the
            # context KV of every position below its block first. The
            # scheduler reserves slots only for num_drafts + 1 positions past
            # the verify rows, and _paged_slots clamps a position past the
            # block table to the last table column, which can hold live KV
            # near max_model_len. So send the writes of the offsets above
            # num_drafts to the null block (slot 0).
            keep_write = (block_offsets <= num_drafts).repeat(batch_size)
            block_slot_mapping = torch.where(
                keep_write, block_slot_mapping, torch.zeros_like(block_slot_mapping)
            )
            per_layer["slot_mapping"] = block_slot_mapping

        # Used during sampling to select only draft positions from the block output.
        # Task 059 (VLLM_NEURON_DFLASH_TRIM_HEAD=1): only the num_drafts verified
        # rows go through the LM head and argmax (both row-wise, so the kept
        # drafts are the same tokens); the rest of the block still runs.
        n_keep = num_drafts if (_DFLASH_TRIM_HEAD and num_drafts < block_len - 1) else block_len - 1
        keep_offsets = torch.arange(1, 1 + n_keep, device=device)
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

    def _num_verified_drafts(self, verify_width: torch.Tensor | None = None) -> int:
        """Return the drafts per request that the target verifies.

        This is ``num_speculative_tokens``, which can be less than the
        checkpoint width ``block_size - 1``, or the length of
        ``verify_width`` when it is given. The query block always has
        ``block_size`` tokens.

        Raises:
            ValueError: If the width is not in ``[1, block_size - 1]``.
        """
        if verify_width is not None:
            num_drafts = int(verify_width.shape[0])
        else:
            num_drafts = int(self.num_speculative_tokens)
        block_len = self.config.block_size
        if not 1 <= num_drafts <= block_len - 1:
            raise ValueError(
                f"DFlash num_speculative_tokens ({num_drafts}) must be between 1 "
                f"and block_size - 1 ({block_len - 1})"
            )
        return num_drafts

    def _sample_draft_tokens(self, logits: torch.Tensor) -> torch.Tensor:
        if (
            getattr(self, "_sharded_argmax", False)
            and self.on_device_sampling_config is not None
            and self.on_device_sampling_config.all_greedy
        ):
            # The same ids as the sampler's distributed argmax (lowest id on a
            # tie), without the fp32 copy of the logits, the second
            # lowest-index pass, and the second all-gather.
            return sharded_greedy_argmax(
                logits,
                self.tp_group.device_group if self.world_size > 1 else None,
            )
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
        self._setup_fp8_kv_scales()

    def _setup_fp8_kv_scales(self) -> None:
        """FP8 KV for the drafter: analytic per-layer scales, no calibration.

        The decode kernel needs ``k_scale`` / ``v_scale`` for an FP8 cache (it
        rejects an FP8 cache with bf16 active K/V), and the drafter checkpoint
        has no KV scales. Both come from the weights:

        * K is stored after the weighted RMSNorm (``k_norm``) and RoPE, so
          ``|k_i| < sqrt(d) * max|w_knorm|`` (RoPE rotates pairs).
        * V is ``x @ W_v`` for an RMS-normed input ``x = w * x_hat`` with
          ``||x_hat|| < sqrt(H)``: the context rows use ``hidden_norm``, the draft
          block rows use the layer's ``input_layernorm``. Cauchy-Schwarz gives
          ``|v_j| < sqrt(H) * max(||w_hn * W_v[:, j]||, ||w_ln * W_v[:, j]||)``.

        ``qscale = FP8_MAX / (margin * bound)``, reduced with MAX over the TP
        group (the scales are compile-time constants of a NEFF every rank shares).
        A non-FP8 cache leaves the scales unset. Ported from the muse-glimmer
        DFlash FP8 KV change (9497c5f, e2b542d).
        """
        layers = self.model.layers
        attn0 = layers[0].self_attn
        if attn0.k_cache is None or attn0.k_cache.dtype not in _FP8_KV_DTYPES:
            return
        if attn0.qkv_proj_weight.is_meta:  # CPU compile: weights not loaded
            raise NotImplementedError("DFlash drafter FP8 KV scales need the drafter weights")
        import math

        H = attn0.hidden_size
        w_hn = self.model.hidden_norm.weight.detach().cpu().float()
        bounds = []
        for layer in layers:
            a = layer.self_attn
            w_k = a.k_norm.weight.detach().cpu().float()
            k_bound = math.sqrt(a.head_dim) * float(w_k.abs().max())
            w_ln = layer.input_layernorm.weight.detach().cpu().float()
            qkv = a.qkv_proj_weight.detach().cpu().float()  # [H, q + 2 kv]
            w_v = qkv[:, a.q_size + a.kv_size :]
            v_col = torch.maximum(
                (w_hn[:, None] * w_v).norm(dim=0), (w_ln[:, None] * w_v).norm(dim=0)
            )
            bounds += [k_bound, math.sqrt(H) * float(v_col.max())]
        t = torch.tensor(bounds, dtype=torch.float32)
        tp = get_tp_group()
        if tp.world_size > 1:
            torch.distributed.all_reduce(
                t, op=torch.distributed.ReduceOp.MAX, group=tp.cpu_group
            )
        dev = attn0.k_cache.device
        for i, layer in enumerate(layers):
            a = layer.self_attn
            k_q = FP8_CLAMP_MAX / (_FP8_KV_BOUND_MARGIN * float(t[2 * i]))
            v_q = FP8_CLAMP_MAX / (_FP8_KV_BOUND_MARGIN * float(t[2 * i + 1]))
            a.k_scale = torch.full((1, 1), k_q, dtype=torch.float32).to(dev)
            a.v_scale = torch.full((1, 1), v_q, dtype=torch.float32).to(dev)
            a.k_scale_float = k_q
            a.v_scale_float = v_q
