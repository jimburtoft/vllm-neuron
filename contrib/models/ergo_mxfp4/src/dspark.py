# SPDX-License-Identifier: Apache-2.0
"""DSpark draft for Ergo (``Amazon-FMR/Ergo-dspark``), served through vllm-neuron's DFlash V1 speculator.

vllm-neuron 0.32 serves ``dflash`` (and ``eagle3``) speculative decoding on the V1 model runner, not ``dspark``.
DSpark is DFlash with three differences, all inside the draft model, so this class keeps the DFlash proposer
interface and changes only the draft computation:

1. **Anchor sampling** (upstream vLLM ``DSparkSpeculator``, ``sample_from_anchor=True``): the query block
   ``[anchor, mask x (N-1)]`` predicts N drafts from positions 0..N-1, so the anchor's own output is draft 1. DFlash
   samples N-1 drafts from the mask positions 1..N-1 of an N-token block. Serve with ``num_speculative_tokens =
   block_size - 1`` (the DFlash width check): the draft runs a ``block_size - 1`` query block and returns its
   ``block_size - 1`` drafts.
2. **Sequential Markov head**: ``logits_i = lm_head(h_i) + markov_w2(markov_w1[prev])`` with prev = the anchor, then
   draft i-1 (greedy). ``markov_w1`` [V, r] and ``markov_w2`` [V, r] (r = 256) are replicated per rank (2 x 128 MB
   BF16 for Ergo's 262144-token vocabulary).
3. **Causal sliding attention** (all ``layer_types`` are ``sliding_attention``; vLLM's rule makes a sliding draft
   layer causal): the query block attends causally among itself (DFlash: bidirectional).

The draft shares the target's embedding (Ergo's is fp32; the draft computes in BF16) and LM head (Ergo stores it
``in_out``). The confidence head (adaptive verification) is not used.

Invoke with ``--speculative-config '{"method": "dflash", "model": "Amazon-FMR/Ergo-dspark",
"num_speculative_tokens": 7}'``: vLLM maps the draft's ``DSparkDraftModel`` architecture to
``DFlashDSparkDraftModel``, which the plugin registers to this class.
"""

import torch
import torch.nn as nn

from vllm_neuron.functional.attention.attention_decode_mask import cache_kv_heads, gen_attention_decode_mask
from vllm_neuron.model.kv_cache import KVSpec
from vllm_neuron.model.qwen3.dflash_model import DFlashQwen3ForCausalLM, DFlashQwen3Model

ARCHITECTURE = "DFlashDSparkDraftModel"


class DSparkQwen3Model(DFlashQwen3Model):
    """DFlash backbone with causal query-block attention."""

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Target's (fp32) embedding rows, rounded to the draft dtype (BF16)."""
        return self.embed_tokens(input_ids, scatter_tokens=False).to(self.config.torch_dtype)

    @torch.no_grad()
    def forward(self, input_ids, positions, attn_metadata):
        hidden_states = self.embed_input_ids(input_ids)
        cos, sin = self.rotary_emb(positions, device=hidden_states.device, dtype=hidden_states.dtype)
        attn0 = self.layers[0].self_attn
        layer0_meta = attn_metadata[f"layers.{attn0.layer_idx}.self_attn"]
        attention_mask = layer0_meta.get("attention_mask", None)
        if attention_mask is None:
            bs = layer0_meta["block_table_tensor"].shape[0]
            block_size = layer0_meta["block_size"]
            s_prior = layer0_meta["max_blocks_per_seq"] * block_size
            s_active = positions.shape[0] // bs
            attention_mask = gen_attention_decode_mask(
                pos_ids=positions.view(1, bs * s_active).to(torch.float32),
                bs=bs,
                q_head=attn0.num_attention_heads_per_rank,
                s_active=s_active,
                s_prior=s_prior,
                block_len=block_size,
                kv_heads=cache_kv_heads(attn0.v_cache),
                is_causal=True,  # DSpark: causal sliding draft layers
            )
        for layer in self.layers:
            hidden_states = layer(hidden_states, (cos, sin), attn_metadata, attention_mask)
        return self.norm(hidden_states)


class ErgoDSparkDraft(DFlashQwen3ForCausalLM):
    """DSpark draft (anchor sampling + Markov head + causal block) behind the DFlash proposer interface."""

    def __init__(self, config, start_layer_idx: int = 0):
        super().__init__(config, start_layer_idx=start_layer_idx)
        self.model = DSparkQwen3Model(config, start_layer_idx=start_layer_idx)
        # Markov head weights are created by load_weights (the DFlash loader asserts that every registered parameter
        # it does not map is either loaded or the target's embedding / LM head).
        self.markov_w1 = None
        self.markov_w2 = None

    @classmethod
    def from_configs(cls, config, start_layer_idx: int = 0, neuron_config=None):
        from vllm_neuron.model.qwen3.config import DFlashConfig

        cfg = DFlashConfig.from_configs(config, neuron_config)
        nested = (getattr(config, "dflash_config", None) or {}) if not isinstance(config, dict) else \
            (config.get("dflash_config") or {})
        rank = nested.get("markov_rank", getattr(config, "markov_rank", None) if not isinstance(config, dict)
                          else config.get("markov_rank"))
        cfg.markov_rank = int(rank or 256)
        return cls(cfg, start_layer_idx=start_layer_idx)

    # -- draft computation ---------------------------------------------------------------------------------------------
    def _head_logits(self, h: torch.Tensor) -> torch.Tensor:
        """[R, H] -> logits as the target LM head returns them: vocab-sharded [R, V/TP] with on-device sampling
        (the distributed sampler consumes them), full [R, V] otherwise."""
        head = self._target_lm_head[0] if getattr(self, "_target_lm_head", None) else self.lm_head
        return head(h).float()

    def _markov_bias(self, prev_ids: torch.Tensor, width: int) -> torch.Tensor:
        """[R] previous token ids -> [R, width] transition bias for the vocabulary slice the logits hold (this
        rank's shard when ``width`` < V)."""
        e = torch.nn.functional.embedding(prev_ids.to(torch.long).clamp(0, self.config.vocab_size - 1),
                                          self.markov_w1)  # [R, r]
        w2 = self.markov_w2 if width == self.markov_w2.shape[0] else self._markov_w2_shard
        return torch.nn.functional.linear(e, w2).float()  # [R, width]

    def _pick(self, logits: torch.Tensor) -> torch.Tensor:
        """Greedy token from (possibly vocab-sharded) logits: the distributed sampler (as DFlash), or argmax."""
        if logits.shape[-1] != self.config.vocab_size and self.on_device_sampling_config is not None:
            return self._sample_draft_tokens(logits)
        return torch.argmax(logits, dim=-1).to(torch.int32)

    @torch.no_grad()
    def propose_query_block(self, input_ids, positions, attn_metadata, draft_indices):
        """``draft_indices`` (from the DFlash proposer) select block positions 1..N-1; DSpark samples positions
        0..N-2 of the same block (the anchor predicts draft 1), then applies the Markov head sequentially."""
        import os

        if os.environ.get("ERGO_DSPARK_BISECT") == "dflash":  # debug: the stock DFlash sampling
            return super().propose_query_block(input_ids, positions, attn_metadata, draft_indices)
        hidden_states = self.model(input_ids, positions, attn_metadata)
        bl = self.config.block_size
        nd = self.num_speculative_tokens  # drafts per request (= block_size - 1)
        R = input_ids.shape[0] // bl
        sel = (torch.arange(R, device=input_ids.device)[:, None] * bl
               + torch.arange(nd, device=input_ids.device)[None, :]).reshape(-1)  # positions 0..N-2
        h = torch.index_select(hidden_states, 0, sel)  # [R * nd, H]
        base = self._head_logits(h)
        W = base.shape[-1]
        base = base.view(R, nd, W)
        prev = input_ids.view(R, bl)[:, 0]  # the anchor (bonus) token
        no_markov = os.environ.get("ERGO_DSPARK_BISECT") == "nomarkov"
        drafts, logits_all = [], []
        for i in range(nd):
            li = base[:, i] if no_markov else base[:, i] + self._markov_bias(prev, W)
            d = self._pick(li)
            drafts.append(d)
            logits_all.append(li)
            prev = d
        draft_ids = torch.stack(drafts, 1).reshape(-1)
        return draft_ids, torch.stack(logits_all, 1).reshape(R * nd, W)

    # -- weights -------------------------------------------------------------------------------------------------------
    def load_weights(self, checkpoint_path: str, device: torch.device, cache_dir: str | None = None) -> None:
        super().load_weights(checkpoint_path, device, cache_dir)
        with torch.no_grad():
            w1 = w2 = None
            if True:
                from safetensors import safe_open
                import glob
                import os

                path = checkpoint_path
                if not os.path.isdir(path):
                    from huggingface_hub import snapshot_download

                    path = snapshot_download(path, cache_dir=cache_dir, allow_patterns=["*.safetensors", "*.json"])
                for f in glob.glob(os.path.join(path, "*.safetensors")):
                    with safe_open(f, "pt") as sf:
                        if "markov_head.markov_w1.weight" in sf.keys():
                            w1 = sf.get_tensor("markov_head.markov_w1.weight")
                            w2 = sf.get_tensor("markov_head.markov_w2.weight")
            assert w1 is not None and w2 is not None, "DSpark checkpoint has no markov_head weights"
            self.markov_w1 = nn.Parameter(w1.to(self.config.torch_dtype).to(device), requires_grad=False)
            self.markov_w2 = nn.Parameter(w2.to(self.config.torch_dtype).to(device), requires_grad=False)
            ws = self.tp_group.world_size
            vs = w2.shape[0] // ws
            rk = self.tp_group.rank_in_group
            self._markov_w2_shard = nn.Parameter(
                w2[rk * vs:(rk + 1) * vs].to(self.config.torch_dtype).contiguous().to(device), requires_grad=False)

    def alias_target_head(self, target_model: nn.Module) -> None:
        """Share the target's embedding (as a BF16 copy when Ergo's table is fp32) and LM head module."""
        w = target_model.model.embed_tokens.weight
        if w.dtype != self.config.torch_dtype:
            # The draft's embedding module is BF16: give it a BF16 copy of Ergo's fp32 table (one vocab shard,
            # ~134 MB/rank at TP64), converted on the host (a device-side dtype copy fails here). Aliasing the fp32
            # tensor into the BF16 module reads it with the wrong element size on device (out-of-bound DMA).
            w = nn.Parameter(w.detach().cpu().to(self.config.torch_dtype).to(w.device), requires_grad=False)
        self.model.embed_tokens.weight = w
        # Ergo's LM head is its own module (fp32 logits, weight stored transposed [H, V/TP] by default): share the
        # module, not just the weight, so the draft runs the same matmul.
        self._target_lm_head = [target_model.lm_head]  # list: do not register as a submodule (no double params)

    def bind_kv_cache(self, kv_caches):
        """Bind the draft KV, and with an FP8 cache give every draft attention unit K/V scales (the checkpoint has
        none): the decode kernel quantizes the new K/V in-kernel only when scales are passed."""
        super().bind_kv_cache(kv_caches)
        for layer in self.model.layers:
            attn = layer.self_attn
            if attn.k_cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                attn.k_scale = torch.ones(1, 1, dtype=torch.bfloat16, device=attn.k_cache.device)
                attn.v_scale = torch.ones(1, 1, dtype=torch.bfloat16, device=attn.k_cache.device)
                attn.k_scale_float = attn.v_scale_float = 1.0

    def get_kv_spec(self) -> KVSpec:
        """Full-attention draft KV (the inherited DFlash spec). The checkpoint's window (32768) exceeds every
        context this contrib serves, so a full layer is identical and stays in the target's full-attention KV
        group (the V1 DFlash proposer needs one group). Refuse a context the window would cut."""
        sw = getattr(self.config, "sliding_window", None)
        mml = getattr(getattr(self.config, "neuron_config", None), "max_model_len", None)
        if sw is not None and mml is not None and mml > sw:
            raise ValueError(f"DSpark draft window {sw} < max_model_len {mml}: sliding draft KV is not implemented")
        return super().get_kv_spec()
