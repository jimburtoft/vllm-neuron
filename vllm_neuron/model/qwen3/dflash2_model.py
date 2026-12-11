# SPDX-License-Identifier: Apache-2.0
"""DFlash 2 draft (``DFlash2DraftModel``): DFlash plus two-tap grouped convolutions around attention and MLP, and
a top-k candidate selector that walks one path through the block's per-position candidates.

Matches upstream vLLM ``model_executor/models/qwen3_dflash2.py`` (greedy drafts): the conv math is its CPU path
(``_grouped_conv``), the selector is ``CandidateSelector`` + the greedy ``_selector_walk_kernel`` (argmax at each
step over the row chosen by the previous step, starting from candidate 0 of the anchor row). The draft runs at the
plugin's greedy draft sampling, so the walk is argmax.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_neuron.model.qwen3.config import DFlashConfig
from vllm_neuron.model.qwen3.dflash_model import (
    DFlashQwen3DecoderLayer,
    DFlashQwen3ForCausalLM,
    DFlashQwen3Model,
)
from vllm_neuron.utils.weight_loader import (
    SafetensorsWeightLoader,
    set_weight_loader,
)


def grouped_conv(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
) -> torch.Tensor:
    """Two-tap (``taps``) causal convolution inside each block of ``block_size`` rows.

    ``hidden_states`` ``[T, C]`` (T = requests x block_size, block-major), ``delta`` ``[T, taps, G]`` per-token
    per-group coefficient deltas, ``base`` ``[taps, C]``. Row ``t`` gets ``sum_k (base[k] + delta[t, k]) *
    x[t - k]`` over taps ``k`` with ``t - k`` in the same block.
    """
    blocks = hidden_states.unflatten(-1, (num_groups, group_size))
    coefficients = base.view(1, taps, num_groups, group_size) + delta.unsqueeze(-1)
    output = coefficients[:, 0] * blocks
    position = torch.arange(hidden_states.shape[0], device=hidden_states.device) % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        output = output + coefficients[:, tap] * shifted * (position >= tap).view(-1, 1, 1).to(blocks.dtype)
    return output.flatten(-2)


class DFlashGroupedConv(nn.Module):
    """``attention_conv`` / ``mlp_conv``: ``prepare`` before the sublayer, ``finish`` after it."""

    def __init__(self, hidden_size: int, taps: int, group_size: int, block_size: int, dtype: torch.dtype):
        super().__init__()
        if hidden_size % group_size:
            raise ValueError(f"conv_group_size={group_size} must divide hidden_size={hidden_size}.")
        self.block_size = block_size
        self.taps = taps
        self.group_size = group_size
        self.num_groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(torch.zeros(2, taps, hidden_size, dtype=dtype), requires_grad=False)
        # nn.Linear layout [out, in], replicated on every rank.
        self.kernel_projection_weight = nn.Parameter(
            torch.zeros(2 * taps * self.num_groups, hidden_size, dtype=dtype), requires_grad=False
        )

    def _convolve(self, x: torch.Tensor, delta: torch.Tensor, side: int) -> torch.Tensor:
        return grouped_conv(
            x, delta, self.base_kernel[side], self.block_size, self.num_groups, self.group_size, self.taps
        )

    def prepare(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = F.linear(hidden_states, self.kernel_projection_weight).reshape(
            hidden_states.shape[0], 2, self.taps, self.num_groups
        )
        return self._convolve(hidden_states, coefficients[:, 0], 0), coefficients[:, 1]

    def finish(self, hidden_states: torch.Tensor, coefficients: torch.Tensor) -> torch.Tensor:
        return self._convolve(hidden_states, coefficients, 1)


class DFlash2Qwen3DecoderLayer(DFlashQwen3DecoderLayer):
    def __init__(self, config: DFlashConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        d = config.dflash_config or {}
        if config.hidden_is_padded:
            raise NotImplementedError("DFlash 2 drafts with a padded target hidden size are not supported.")
        args = dict(
            hidden_size=config.hidden_size,
            taps=int(d["conv_kernel_size"]),
            group_size=int(d["conv_group_size"]),
            block_size=config.block_size,
            dtype=config.torch_dtype,
        )
        self.attention_conv = DFlashGroupedConv(**args)
        self.mlp_conv = DFlashGroupedConv(**args)

    def forward(self, hidden_states, position_embeddings, attn_metadata, attention_mask):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, coefficients = self.attention_conv.prepare(hidden_states)
        hidden_states = self.self_attn.forward_decode(
            hidden_states=hidden_states,
            positions=None,
            position_embeddings=position_embeddings,
            attn_metadata=attn_metadata,
            attention_mask=attention_mask,
        )
        hidden_states = self.attention_conv.finish(hidden_states, coefficients)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states, coefficients = self.mlp_conv.prepare(hidden_states)
        hidden_states = self.mlp(hidden_states, is_prefill=False)
        hidden_states = self.mlp_conv.finish(hidden_states, coefficients)
        return residual + hidden_states


class CandidateSelector(nn.Module):
    """Low-rank bigram edge scores over the per-position top-k candidates."""

    def __init__(self, hidden_size: int, vocab_size: int, rank: int, top_k: int, dtype: torch.dtype):
        super().__init__()
        self.top_k = top_k
        self.predecessor_codebook = nn.Parameter(torch.zeros(vocab_size, rank, dtype=dtype), requires_grad=False)
        self.successor_codebook = nn.Parameter(torch.zeros(vocab_size, rank, dtype=dtype), requires_grad=False)
        self.hidden_projection_weight = nn.Parameter(torch.zeros(rank, hidden_size, dtype=dtype), requires_grad=False)

    def scores(self, candidate_ids, unary_logits, hidden_states, anchor_token_ids) -> torch.Tensor:
        """``[R, L, k(prev), k(cur)]`` edge scores (upstream ``_score_edges``)."""
        hidden = F.linear(hidden_states, self.hidden_projection_weight)  # [R, L, r]
        successors = self.successor_codebook[candidate_ids]  # [R, L, k, r]
        predecessor_ids = torch.cat(
            (anchor_token_ids[:, None, None].expand(-1, 1, self.top_k), candidate_ids[:, :-1]), dim=1
        )
        predecessors = self.predecessor_codebook[predecessor_ids]  # [R, L, k, r]
        return unary_logits[:, :, None].float() + torch.einsum(
            "blpr,blcr->blpc", (predecessors * hidden[:, :, None]).float(), successors.float()
        )


def greedy_walk(scores: torch.Tensor, candidate_ids: torch.Tensor) -> torch.Tensor:
    """Greedy path through ``scores [R, L, k, k]``: step 0 uses row 0, step l uses the row of step l-1's pick.

    Same as upstream ``_selector_walk_kernel`` at temperature 0 (lowest index on a tie).
    """
    R, L, k, _ = scores.shape
    prev = torch.zeros(R, dtype=torch.int64, device=scores.device)
    tokens = []
    for step in range(L):
        row = torch.gather(scores[:, step], 1, prev.view(R, 1, 1).expand(R, 1, k)).squeeze(1)  # [R, k]
        idx = torch.argmax(row, dim=-1)
        tokens.append(torch.gather(candidate_ids[:, step], 1, idx.view(R, 1)).squeeze(1))
        prev = idx
    return torch.stack(tokens, dim=1)


class DFlash2Qwen3Model(DFlashQwen3Model):
    def __init__(self, config: DFlashConfig, start_layer_idx: int = 0):
        super().__init__(config, start_layer_idx=start_layer_idx)
        self.layers = nn.ModuleList(
            [DFlash2Qwen3DecoderLayer(config, start_layer_idx + i) for i in range(config.num_hidden_layers)]
        )
        d = config.dflash_config or {}
        self.input_embedding_scale = float(d.get("input_embedding_scale", 1.0))
        self.candidate_selector = CandidateSelector(
            config.hidden_size, config.vocab_size, int(d["selector_rank"]), int(d["selector_top_k"]),
            config.torch_dtype,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        e = super().embed_input_ids(input_ids)
        return e * self.input_embedding_scale if self.input_embedding_scale != 1.0 else e


class DFlash2Qwen3ForCausalLM(DFlashQwen3ForCausalLM):
    """DFlash 2 draft: DFlash block forward, then top-k candidates + selector walk instead of argmax."""

    def __init__(self, config: DFlashConfig, start_layer_idx: int = 0):
        nn.Module.__init__(self)
        DFlashQwen3ForCausalLM.__init__(self, config, start_layer_idx=start_layer_idx)
        self.model = DFlash2Qwen3Model(config, start_layer_idx=start_layer_idx)
        d = config.dflash_config or {}
        self.output_multiplier = float(d.get("output_multiplier", 1.0) or 1.0)
        softcap = float(d.get("final_logit_softcapping") or 0.0)
        self.softcap = softcap if softcap > 0 else None
        if d.get("selector_softcap_mode") not in (None, "after_correction") or d.get("projector_type"):
            raise NotImplementedError(
                f"DFlash 2 options not supported: selector_softcap_mode={d.get('selector_softcap_mode')!r}, "
                f"projector_type={d.get('projector_type')!r}"
            )
        if d.get("attention_sink_bias") or d.get("attention_value_scale"):
            raise NotImplementedError("DFlash 2 attention_sink_bias / attention_value_scale are not supported.")
        self._init_selector_loaders()

    def _init_selector_loaders(self) -> None:
        # Codebooks and the selector projection are replicated (no TP shard).
        sel = self.model.candidate_selector
        for p in (sel.predecessor_codebook, sel.successor_codebook, sel.hidden_projection_weight):
            set_weight_loader(p, SafetensorsWeightLoader())

    def propose_query_block(self, input_ids, positions, attn_metadata, draft_indices):
        """Run the block, take the top-k candidates per position, and walk the selector."""
        hidden_states = self.model(input_ids, positions, attn_metadata)
        drafts_hidden = torch.index_select(hidden_states, 0, draft_indices)
        logits = self.lm_head(drafts_hidden)
        if self.world_size > 1 and self.on_device_sampling_config is not None:
            # The draft LM head keeps logits vocab-sharded for the sampler; gather for top-k.
            logits = self.tp_group.all_gather(logits, dim=-1)
        k = self.model.candidate_selector.top_k
        values, ids = torch.topk(logits.float(), k, dim=-1)
        if self.output_multiplier != 1.0:
            values = values * self.output_multiplier
        if self.softcap is not None:
            values = torch.tanh(values / self.softcap) * self.softcap
        block_len = self.config.block_size
        num_rows = draft_indices.shape[0] // (block_len - 1)
        L = block_len - 1
        ids = ids.view(num_rows, L, k)
        values = values.view(num_rows, L, k)
        anchor = input_ids.view(num_rows, block_len)[:, 0].to(torch.int64)
        scores = self.model.candidate_selector.scores(
            ids, values, drafts_hidden.view(num_rows, L, -1), anchor
        )
        tokens = greedy_walk(scores, ids).reshape(-1).to(torch.int32)
        return tokens, logits

    def load_weights(self, checkpoint_path, device, cache_dir=None):
        """DFlash weights plus the conv and selector weights."""
        extra = {}
        for i in range(len(self.model.layers)):
            for conv in ("attention_conv", "mlp_conv"):
                extra[f"model.layers.{i}.{conv}.base_kernel"] = f"layers.{i}.{conv}.base_kernel"
                extra[f"model.layers.{i}.{conv}.kernel_projection_weight"] = (
                    f"layers.{i}.{conv}.kernel_projection.weight"
                )
        extra["model.candidate_selector.predecessor_codebook"] = "candidate_selector.predecessor_codebook"
        extra["model.candidate_selector.successor_codebook"] = "candidate_selector.successor_codebook"
        extra["model.candidate_selector.hidden_projection_weight"] = "candidate_selector.hidden_projection.weight"
        self._extra_mappings = extra
        return super().load_weights(checkpoint_path, device, cache_dir)
