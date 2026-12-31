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
   draft i-1 (greedy). ``markov_w1`` [V, r] (r = 256, 128 MB BF16 for Ergo's 262144-token vocabulary) is replicated
   per rank; ``markov_w2`` [V, r] keeps only this rank's vocab rows when the logits are vocab-sharded.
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

from .gemma3_base.model import _put_k
from vllm_neuron.model.qwen3.dflash_model import DFlashQwen3ForCausalLM, DFlashQwen3Model

ARCHITECTURE = "DFlashDSparkDraftModel"


def _fp8_v_scales(sf, num_layers: int, headroom: float = 6.0) -> list:
    """Per-layer FP8 V quantization scale from the checkpoint: V = W_v @ (norm_w * x_hat) with unit-RMS x_hat, so
    channel j has std ~ ||W_v[j] * norm_w||. Scale the largest channel's ``headroom``-sigma value to the FP8 clamp,
    over both inputs a V sees (context: ``hidden_norm``; query block: the layer's ``input_layernorm``). Rounded to a
    power of two (exact in BF16 and in the folded output projection)."""
    import math

    from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

    hn = sf.get_tensor("hidden_norm.weight").float()
    out = []
    for i in range(num_layers):
        w = sf.get_tensor(f"layers.{i}.self_attn.v_proj.weight").float()
        ln = sf.get_tensor(f"layers.{i}.input_layernorm.weight").float()
        std = max((w * hn[None, :]).norm(dim=1).max().item(), (w * ln[None, :]).norm(dim=1).max().item())
        s = float(FP8_CLAMP_MAX) / (headroom * std)
        out.append(min(1.0, 2.0 ** math.floor(math.log2(s))))
    return out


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

    @torch.no_grad()
    def precompute_and_store_context_kv(self, context_states, context_positions, context_slot_mapping) -> None:
        """DFlash context-KV write, plus FP8 quantize-on-write with the layer's K/V scales and clamp (the stock write
        casts unscaled; the DSpark V projections reach 1e4+, far past the FP8 range)."""
        attn0 = self.layers[0].self_attn
        if attn0.k_cache.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
            return super().precompute_and_store_context_kv(context_states, context_positions, context_slot_mapping)
        from vllm_neuron.model.qwen3.dflash_model import _rotate_half
        from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

        L = len(self.layers)
        nkv, hd = attn0.num_key_value_heads_per_rank, attn0.head_dim
        num_ctx = context_states.shape[0]
        ctx = self.hidden_norm(self.fc(context_states))
        all_kv = nn.functional.linear(ctx, self._fused_kv_weight).view(num_ctx, L, 2, nkv, hd).permute(2, 1, 0, 3, 4)
        cos, sin = self.rotary_emb(context_positions, device=ctx.device, dtype=ctx.dtype)
        cos, sin = cos[:, None, :], sin[:, None, :]
        block_size = attn0.v_cache.shape[2]  # V is never packed (packed K: [nb, h, block // 2, d, 2])
        block_idx = context_slot_mapping // block_size
        pos_idx = context_slot_mapping % block_size
        head_idx = torch.arange(nkv, device=ctx.device).repeat_interleave(num_ctx)
        block_idx_put, pos_idx_put = block_idx.repeat(nkv), pos_idx.repeat(nkv)
        m = float(FP8_CLAMP_MAX)
        for i, layer in enumerate(self.layers):
            attn = layer.self_attn
            k = attn.k_norm(all_kv[0][i])
            k = k * cos + _rotate_half(k) * sin
            k_flat = (k.transpose(0, 1).reshape(-1, hd) * attn.k_scale).clamp(-m, m).to(attn.k_cache.dtype)
            v_flat = (all_kv[1][i].transpose(0, 1).reshape(-1, hd) * attn.v_scale).clamp(-m, m).to(attn.v_cache.dtype)
            _put_k(attn.k_cache, (block_idx_put, head_idx, pos_idx_put), k_flat)
            attn.v_cache.index_put_((block_idx_put, head_idx, pos_idx_put), v_flat)


class ErgoDSparkDraft(DFlashQwen3ForCausalLM):
    """DSpark draft (anchor sampling + Markov head + causal block) behind the DFlash proposer interface."""

    def __init__(self, config, start_layer_idx: int = 0):
        super().__init__(config, start_layer_idx=start_layer_idx)
        self.model = DSparkQwen3Model(config, start_layer_idx=start_layer_idx)
        # Markov head weights are created by load_weights (the DFlash loader asserts that every registered parameter
        # it does not map is either loaded or the target's embedding / LM head).
        self.markov_w1 = None
        self.markov_w2 = None

    def _prepare_proposal_inputs(self, *args, **kwargs):
        """The DFlash proposer reads the KV block size from ``k_cache.shape[2]``, which is block // 2 for a packed
        FP8 K cache: present the layer-0 K as a [nb, h, block, d] view while it builds the slot mappings."""
        attn0 = self.model.layers[0].self_attn
        packed = attn0.k_cache
        if packed is None or packed.dim() != 5:
            return super()._prepare_proposal_inputs(*args, **kwargs)
        attn0.k_cache = attn0.v_cache  # same [nb, h, block, d] shape; only .shape is read
        try:
            return super()._prepare_proposal_inputs(*args, **kwargs)
        finally:
            attn0.k_cache = packed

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
        w2 = self.markov_w2 if width == self.config.vocab_size else self._markov_w2_shard
        assert w2 is not None and w2.shape[0] == width, "Markov head: logits width matches neither V nor the shard"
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
                        keys = set(sf.keys())
                        if "markov_head.markov_w1.weight" in keys:
                            w1 = sf.get_tensor("markov_head.markov_w1.weight")
                            w2 = sf.get_tensor("markov_head.markov_w2.weight")
                        if "hidden_norm.weight" in keys:
                            self._v_scales = _fp8_v_scales(sf, len(self.model.layers))
            assert w1 is not None and w2 is not None, "DSpark checkpoint has no markov_head weights"
            self.markov_w1 = nn.Parameter(w1.to(self.config.torch_dtype).to(device), requires_grad=False)
            ws = self.tp_group.world_size
            # With on-device sampling at TP > 1 the logits are vocab shards and only this rank's markov_w2 rows are
            # used: do not keep the full [V, r] replica (128 MB per rank for Ergo).
            sharded_only = ws > 1 and self.on_device_sampling_config is not None
            self.markov_w2 = None if sharded_only else nn.Parameter(
                w2.to(self.config.torch_dtype).to(device), requires_grad=False)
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
        for i, layer in enumerate(self.model.layers):
            attn = layer.self_attn
            if attn.k_cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
                # K is RMS-normalized (|k| ~ 10): unit scale. V is not and reaches 1e4-1e5 (past e4m3's range), so
                # each layer gets a checkpoint-derived scale, identical on every rank (one shared NEFF).
                vs = float(getattr(self, "_v_scales", None)[i]) if getattr(self, "_v_scales", None) else 1.0
                attn.k_scale = torch.ones(1, 1, dtype=torch.bfloat16, device=attn.k_cache.device)
                attn.v_scale = torch.full((1, 1), vs, dtype=torch.bfloat16, device=attn.k_cache.device)
                attn.k_scale_float = 1.0
                attn.v_scale_float = vs  # a power of two: exact in BF16, so the host value matches the tensor
            if attn.k_cache.dim() == 5:
                _packed_draft_decode(attn)

    def get_kv_spec(self) -> KVSpec:
        """Full-attention draft KV (the inherited DFlash spec). The checkpoint's window (32768) exceeds every
        context this contrib serves, so a full layer is identical and stays in the target's full-attention KV
        group (the V1 DFlash proposer needs one group). Refuse a context the window would cut."""
        sw = getattr(self.config, "sliding_window", None)
        mml = getattr(getattr(self.config, "neuron_config", None), "max_model_len", None)
        if sw is not None and mml is not None and mml > sw:
            raise ValueError(f"DSpark draft window {sw} < max_model_len {mml}: sliding draft KV is not implemented")
        return super().get_kv_spec()


def _packed_draft_decode(attn) -> None:
    """Packed FP8 K cache (``fp8_packed_kv``) for a DFlash/Qwen3 draft attention unit (1 KV head per rank): the
    stock decode kernel reads the packed cache and writes the new K/V itself (``fp8_packed=True``,
    ``update_cache=True``), as Ergo's target decode does. A bucket that cannot stay paired
    (``packed_fp8_viable_for_bucket``) falls back to an un-swizzled K copy + single-lane write back."""
    import vllm_neuron.functional as NF
    from vllm_neuron.functional.attention.attention_decode import _unswizzle_packed_k, packed_fp8_viable_for_bucket

    orig = type(attn).forward_decode

    def forward_decode(self, hidden_states, positions, position_embeddings, attn_metadata, attention_mask, **kw):
        layer_name = f"layers.{self.layer_idx}.self_attn"
        md = attn_metadata[layer_name]
        slot = md["slot_mapping"]
        bsz = md["block_size"]
        block_table = md["block_table_tensor"]
        B = block_table.shape[0]
        tokens, hidden = hidden_states.shape
        S = tokens // B
        S_ctx = md["max_blocks_per_seq"] * bsz
        nkh = self.num_key_value_heads_per_rank
        viable = nkh == 1 and attention_mask is not None and packed_fp8_viable_for_bucket(
            block_len=bsz, bs=B, q_head=self.num_attention_heads_per_rank, s_active=S, s_prior=S_ctx,
            kv_heads=NF.cache_kv_heads(self.v_cache))
        if not viable:
            packed = self.k_cache
            flat = _unswizzle_packed_k(packed)
            self.k_cache = flat
            try:
                out = orig(self, hidden_states, positions, position_embeddings, attn_metadata, attention_mask, **kw)
            finally:
                self.k_cache = packed
            b = (slot // bsz).repeat(nkh)
            p = (slot % bsz).repeat(nkh)
            h = torch.arange(nkh, device=slot.device).repeat_interleave(slot.shape[0])
            _put_k(packed, (b, h, p), flat[(b, h, p)])
            return out
        hs = hidden_states.to(self.dtype)
        X = hs.view(B, S, hidden)
        cos, sin = position_embeddings
        half_d = self.head_dim // 2
        cos_k = cos[:, :half_d].view(B, S, half_d).permute(2, 0, 1).contiguous().to(self.dtype)
        sin_k = sin[:, :half_d].view(B, S, half_d).permute(2, 0, 1).contiguous().to(self.dtype)
        # The NKI kernel's in-kernel FP8 quantize takes [128, 1] scales (the torch fallback broadcasts [1, 1]).
        from .gemma3_base.model import _cpu_mode as _cpu

        ks = self.k_scale if _cpu() else self.k_scale.float().expand(128, 1).contiguous()
        vs = self.v_scale if _cpu() else self.v_scale.float().expand(128, 1).contiguous()
        res = NF.attention_decode(
            X=X, X_hidden_dim_actual=self.hidden_size, rmsnorm_X_enabled=False, W_qkv=self.qkv_proj_weight,
            bias_qkv=None, rmsnorm_QK_pre_rope_enabled=True, rmsnorm_QK_pre_rope_eps=self.q_norm.variance_epsilon,
            rmsnorm_QK_pre_rope_W_Q=self.q_norm.weight.view(1, -1), rmsnorm_QK_pre_rope_W_K=self.k_norm.weight.view(1, -1),
            rmsnorm_QK_post_rope_enabled=False, cos=cos_k, sin=sin_k, rope_contiguous_layout=True,
            K_cache_transposed=False, active_blocks_table=block_table.to(torch.int32), K_cache=self.k_cache,
            V_cache=self.v_cache, attention_mask=attention_mask, softmax_scale=self.scaling / self.k_scale_float,
            sink=None, update_cache=False, fp8_packed=True,
            W_out=self.o_proj_weight / self.v_scale_float, bias_out=None, transposed_out=False, out_in_sb=False,
            k_scale=ks, v_scale=vs, attention_dp=1, attention_dp_group=None, attention_dp_rank=0,
            kv_needs_a2a=False,
        )
        # External K/V write (the in-kernel packed K write splits a pair's two tokens over two DMA passes, which
        # races when both lanes of a pair are in one query block, as in the 8-token draft block).
        out, K_new, V_new = res
        from vllm_neuron.model.kv_cache import paged_slot_indices

        bi, pi = paged_slot_indices(slot, bsz, self.v_cache.shape[0])  # padding -> null block 0
        k_flat = K_new.permute(1, 2, 0).reshape(B * S, self.head_dim)
        v_flat = V_new.transpose(0, 1).reshape(B * S, self.head_dim)
        hi = torch.zeros_like(bi)
        _put_k(self.k_cache, (bi, hi, pi), k_flat.to(self.k_cache.dtype))
        self.v_cache.index_put_((bi, hi, pi), v_flat.to(self.v_cache.dtype))
        if self.world_size > 1:
            self.tp_group.all_reduce(out)
        return out

    attn.forward_decode = forward_decode.__get__(attn, type(attn))
