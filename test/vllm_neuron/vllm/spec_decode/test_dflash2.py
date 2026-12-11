# SPDX-License-Identifier: Apache-2.0
"""DFlash 2 draft (DFlash2DraftModel) on CPU vs a reference of the upstream vLLM qwen3_dflash2 math.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest test/vllm_neuron/vllm/spec_decode/test_dflash2.py
"""

import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from test.vllm_neuron.vllm.spec_decode.test_dflash_general import _hf_rope
from test.vllm_neuron.vllm.spec_decode.test_dflash_layer_attention import (  # noqa: F401
    _rms,
    _rot,
    single_rank_tp,
)

pytestmark = [pytest.mark.fast]


def ref_conv(x, delta, base, block, groups, gsize, taps):
    """Upstream _grouped_conv (CPU path), written out per row."""
    T, C = x.shape
    out = torch.zeros_like(x)
    for t in range(T):
        p = t % block
        for k in range(taps):
            if p - k < 0:
                continue
            coef = base[k] + delta[t, k].repeat_interleave(gsize)
            out[t] += coef * x[t - k]
    return out


def ref_block(w, cfg, d2, noise, ctx, topk, block):
    eps = cfg.rms_norm_eps
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    taps, gsize = d2["conv_kernel_size"], d2["conv_group_size"]
    H = cfg.hidden_size
    G = H // gsize
    C, S = ctx.shape[0], noise.shape[0]
    ctx_h = _rms(F.linear(ctx, w["fc.weight"]), w["hidden_norm.weight"], eps)
    cos, sin = _hf_rope(cfg, torch.arange(C + S, dtype=torch.float32))

    def conv(x, name, side, coefs=None):
        if coefs is None:
            c = F.linear(x, w[name + ".kernel_projection.weight"]).reshape(S, 2, taps, G)
            return ref_conv(x, c[:, 0], w[name + ".base_kernel"][0], block, G, gsize, taps), c[:, 1]
        return ref_conv(x, coefs, w[name + ".base_kernel"][1], block, G, gsize, taps)

    h = noise
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        res = h
        x = _rms(h, w[p + "input_layernorm.weight"], eps)
        x, cf = conv(x, p + "attention_conv", 0)
        kvx = torch.cat([ctx_h, x], dim=0)
        q = F.linear(x, w[p + "self_attn.q_proj.weight"]).view(S, nh, hd)
        k = F.linear(kvx, w[p + "self_attn.k_proj.weight"]).view(C + S, nkv, hd)
        v = F.linear(kvx, w[p + "self_attn.v_proj.weight"]).view(C + S, nkv, hd)
        q = _rms(q, w[p + "self_attn.q_norm.weight"], eps)
        k = _rms(k, w[p + "self_attn.k_norm.weight"], eps)
        q = q * cos[-S:, None] + _rot(q) * sin[-S:, None]
        k = k * cos[:, None] + _rot(k) * sin[:, None]
        k = k.repeat_interleave(nh // nkv, 1)
        v = v.repeat_interleave(nh // nkv, 1)
        probs = (torch.einsum("shd,thd->hst", q, k) * hd**-0.5).softmax(-1)
        o = F.linear(torch.einsum("hst,thd->shd", probs, v).reshape(S, nh * hd), w[p + "self_attn.o_proj.weight"])
        h = res + conv(o, p + "attention_conv", 1, cf)
        res = h
        x = _rms(h, w[p + "post_attention_layernorm.weight"], eps)
        x, cf = conv(x, p + "mlp_conv", 0)
        m = F.linear(F.silu(F.linear(x, w[p + "mlp.gate_proj.weight"])) * F.linear(x, w[p + "mlp.up_proj.weight"]),
                     w[p + "mlp.down_proj.weight"])
        h = res + conv(m, p + "mlp_conv", 1, cf)
    return _rms(h, w["norm.weight"], eps)


def ref_select(hidden, logits, anchor, w, topk):
    """Upstream get_top_k_tokens + _score_edges + greedy _selector_walk_kernel, one request."""
    vals, ids = torch.topk(logits.float(), topk, dim=-1)  # [L, k]
    hp = F.linear(hidden, w["candidate_selector.hidden_projection.weight"])  # [L, r]
    pred_ids = torch.cat([torch.full((1, topk), anchor), ids[:-1]], 0)
    pred = w["candidate_selector.predecessor_codebook"][pred_ids]  # [L, k, r]
    succ = w["candidate_selector.successor_codebook"][ids]
    scores = vals[:, None, :] + torch.einsum("lpr,lcr->lpc", pred * hp[:, None], succ)
    prev, toks = 0, []
    for l in range(ids.shape[0]):
        j = int(torch.argmax(scores[l, prev]))
        toks.append(int(ids[l, j]))
        prev = j
    return toks


def test_dflash2_draft_matches_reference(single_rank_tp, tmp_path):
    _run_dflash2_case(str(tmp_path), torch.device("cpu"), torch.float32, atol=2e-4)


def _run_dflash2_case(tmp_path, dev, dtype, atol):
    from safetensors.torch import save_file

    from vllm_neuron.model.neuron_config import NeuronConfig
    from vllm_neuron.model.qwen3.config import DFlashConfig
    from vllm_neuron.model.qwen3.dflash2_model import DFlash2Qwen3ForCausalLM

    gen = torch.Generator().manual_seed(11)
    H, I, L, nh, nkv, hd, V, block, topk, rank = 64, 128, 2, 4, 2, 16, 256, 5, 4, 8
    d2 = {"conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": rank, "selector_top_k": topk,
          "mask_token_id": 3, "target_layer_ids": [0, 1], "block_size": block}

    def r(*s, sc=0.1):
        return torch.randn(*s, generator=gen) * sc

    w = {"fc.weight": r(H, 2 * H), "hidden_norm.weight": 1 + r(H), "norm.weight": 1 + r(H),
         "candidate_selector.hidden_projection.weight": r(rank, H, sc=0.3),
         "candidate_selector.predecessor_codebook": r(V, rank, sc=0.5),
         "candidate_selector.successor_codebook": r(V, rank, sc=0.5)}
    for i in range(L):
        p = f"layers.{i}."
        w.update({p + "self_attn.q_proj.weight": r(nh * hd, H), p + "self_attn.k_proj.weight": r(nkv * hd, H),
                  p + "self_attn.v_proj.weight": r(nkv * hd, H), p + "self_attn.o_proj.weight": r(H, nh * hd),
                  p + "self_attn.q_norm.weight": 1 + r(hd), p + "self_attn.k_norm.weight": 1 + r(hd),
                  p + "mlp.gate_proj.weight": r(I, H), p + "mlp.up_proj.weight": r(I, H),
                  p + "mlp.down_proj.weight": r(H, I), p + "input_layernorm.weight": 1 + r(H),
                  p + "post_attention_layernorm.weight": 1 + r(H)})
        for c in ("attention_conv", "mlp_conv"):
            w[p + c + ".base_kernel"] = 1 + r(2, 2, H, sc=0.2)
            w[p + c + ".kernel_projection.weight"] = r(2 * 2 * (H // 16), H, sc=0.05)
    cfg_json = {"architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "vocab_size": V, "hidden_size": H,
                "intermediate_size": I, "num_hidden_layers": L, "num_attention_heads": nh,
                "num_key_value_heads": nkv, "head_dim": hd, "rope_theta": 10000.0, "rms_norm_eps": 1e-6,
                "max_position_embeddings": 4096, "dflash_config": d2,
                "torch_dtype": "float32" if dtype == torch.float32 else "bfloat16"}
    w = {k: v.to(dtype) for k, v in w.items()}
    path = os.path.join(tmp_path, "d2")
    os.makedirs(path)
    save_file({k: v.contiguous() for k, v in w.items()}, os.path.join(path, "model.safetensors"))
    json.dump(cfg_json, open(os.path.join(path, "config.json"), "w"))

    with torch.device("meta"):
        model = DFlash2Qwen3ForCausalLM.from_configs(dict(cfg_json), start_layer_idx=30,
                                                     neuron_config=NeuronConfig(on_device_sampling_config=None))
    model.num_speculative_tokens = block - 1
    model.load_weights(path, dev)
    model = model.to(dev).eval()
    embed = (torch.randn(V, H, generator=gen) * 0.5).to(dtype)
    head = (torch.randn(V, H, generator=gen) * 0.3).to(dtype)
    model.model.embed_tokens.weight = torch.nn.Parameter(embed.to(dev), requires_grad=False)
    model.lm_head.weight = torch.nn.Parameter(head.to(dev), requires_grad=False)
    model._return_logits = True
    blk = 32 if dev.type == "cpu" else 128
    kv = {s.name: [torch.zeros(16, s.num_kv_heads, blk, s.head_size, dtype=dtype, device=dev),
                   torch.zeros(16, s.num_kv_heads, blk, s.head_size, dtype=dtype, device=dev)]
          for s in model.get_kv_spec().layers}
    model.bind_kv_cache(kv)
    ctx_len = 40
    ctx = (torch.randn(ctx_len, 2 * H, generator=gen)).to(dtype)
    meta = {f"layers.{30 + i}.self_attn": {"slot_mapping": None, "block_size": blk,
                                           "block_table_tensor": torch.tensor([[3, 9, 1, 12]],
                                                                              dtype=torch.int32, device=dev),
                                           "max_blocks_per_seq": 4} for i in range(L)}

    def fwd(tp, th, lti, raw):
        return model(target_positions=tp, target_hidden_states=th, last_token_indices=lti, attn_metadata=meta,
                     raw_sampled_token_ids=raw, prev_sampled_token_ids=None, prev_num_draft_tokens=None,
                     req_indices_per_token=None, cur_num_draft_tokens=None)

    run = fwd
    if dev.type != "cpu":
        from vllm_neuron import envs

        torch._dynamo.reset()
        run = torch.compile(fwd, backend=envs.get_compile_backend_name(), fullgraph=True)
    with torch.no_grad():
        _, drafts, logits = run(torch.arange(ctx_len, device=dev), ctx.to(dev), torch.tensor([ctx_len - 1], device=dev),
                                torch.tensor([[17]], dtype=torch.int32, device=dev))
    logits, drafts = logits.cpu().float(), drafts.cpu()
    cfg = DFlashConfig.from_configs(dict(cfg_json))
    ids = torch.tensor([17] + [3] * (block - 1))
    wf = {k: v.float() for k, v in w.items()}
    h = ref_block(wf, cfg, d2, embed[ids].float(), ctx.float(), topk, block)
    ref_logits = F.linear(h[1:], head.float())
    rel = ((logits - ref_logits).abs().max() / ref_logits.abs().max()).item()
    assert rel < atol, rel
    toks = ref_select(h[1:], logits, 17, wf, topk)  # walk on the model's own logits (bf16 near-ties)
    assert drafts.view(-1).tolist() == toks, (drafts.view(-1).tolist(), toks)
    # The selector changes the path vs plain argmax on this random draft (the test is not vacuous).
    assert toks != logits.argmax(-1).tolist()
    return rel


if __name__ == "__main__":
    import tempfile

    from test.vllm_neuron.vllm.spec_decode.device_dflash_general import init_tp

    init_tp()
    rel = _run_dflash2_case(tempfile.mkdtemp(), torch.device("neuron:0"), torch.bfloat16, atol=0.03)
    print(f"DFLASH2_DEVICE_OK rel_max_err={rel:.4f}")


def test_block_size_from_k_when_absent():
    from vllm_neuron.vllm.spec_decode.dflash import resolve_dflash_block_size, validate_dflash_config

    hf = SimpleNamespace(dflash_config={"selector_top_k": 16})
    assert resolve_dflash_block_size(hf, 7) == 8 and hf.dflash_config["block_size"] == 8
    validate_dflash_config(7, 16, hf)
