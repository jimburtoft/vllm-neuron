# SPDX-License-Identifier: Apache-2.0
"""Build a tiny random Ergo checkpoint in the MXFP4 release layout (``Amazon-FMR/Ergo``), for CPU tests.

The tensor names, shapes and dtypes follow the release: BF16 attention / dense / shared-expert weights, FP32 norms,
routed experts as packed E2M1 nibbles (``up_proj`` [E, I, H/2] uint8, ``down_proj`` [E, H, I/2]) with UE8M0 scales
(``*_scale`` [E, out, in/32] uint8). Every value is random; the shapes come from the arguments.

    python tools/make_tiny_checkpoint.py --out /tmp/ergo-tiny --hidden 1024 --experts 8 --top-k 2
"""

import argparse
import json
import os

import torch
from safetensors.torch import save_file


def build(out, hidden=1024, layers=2, experts=8, top_k=2, inter=1024, moe_inter=4096, heads=8, kv_heads=4,
          head_dim=128, vocab=4096, seed=0, global_every=2):
    g = torch.Generator().manual_seed(seed)

    def rnd(*shape, dtype=torch.bfloat16, scale=0.02):
        return (torch.randn(*shape, generator=g) * scale).to(dtype)

    def ones(*shape):
        return (1.0 + 0.01 * torch.randn(*shape, generator=g)).float()

    def mx(e, n, k):
        codes = torch.randint(0, 256, (e, n, k // 2), generator=g, dtype=torch.uint8)
        scales = torch.randint(118, 124, (e, n, k // 32), generator=g, dtype=torch.uint8)
        return codes, scales

    t = {"tok_embeddings.weight": rnd(vocab, hidden, dtype=torch.float32), "norm.weight": ones(hidden),
         "output.weight": rnd(vocab, hidden)}
    qkv = (heads + 2 * kv_heads) * head_dim
    for i in range(layers):
        p = f"layers.{i}."
        t[p + "attention.wqkv.weight"] = rnd(qkv, hidden)
        t[p + "attention.wo.weight"] = rnd(hidden, heads * head_dim)
        t[p + "attention.q_norm.weight"] = ones(head_dim)
        t[p + "attention.k_norm.weight"] = ones(head_dim)
        for n in ("attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"):
            t[p + n + ".weight"] = ones(hidden)
        t[p + "post_attention_residual.scale"] = ones(hidden)
        t[p + "post_ffn_residual.scale"] = ones(hidden)
        if i == 0:
            t[p + "feed_forward.up.weight"] = rnd(inter, hidden)
            t[p + "feed_forward.down.weight"] = rnd(hidden, inter)
        else:
            f = p + "feed_forward."
            t[f + "gate_kernel"] = rnd(hidden, experts, scale=0.5)
            t[f + "router_bias"] = torch.zeros(experts)
            t[f + "up_proj"], t[f + "up_proj_scale"] = mx(experts, moe_inter, hidden)
            t[f + "down_proj"], t[f + "down_proj_scale"] = mx(experts, hidden, moe_inter)
            t[f + "expert_output_norm.scale"] = ones(experts, hidden)
            t[f + "shared_up_proj"] = rnd(inter, hidden)
            t[f + "shared_down_proj"] = rnd(hidden, inter)
            t[f + "shared_expert_output_norm.scale"] = ones(hidden)
    os.makedirs(out, exist_ok=True)
    save_file({k: v.contiguous() for k, v in t.items()}, os.path.join(out, "model.safetensors"))
    cfg = {
        "architectures": ["ErgoForCausalLM"], "model_type": "ergo", "dtype": "float32", "bos_token_id": 2,
        "eos_token_id": 1, "pad_token_id": 0, "hidden_size": hidden, "num_hidden_layers": layers,
        "num_attention_heads": heads, "num_key_value_heads": kv_heads, "head_dim": head_dim, "vocab_size": vocab,
        "first_dense_intermediate_size": inter, "intermediate_size": moe_inter, "moe_intermediate_size": moe_inter,
        "shared_intermediate_size": inter, "num_dense_blocks": 1, "num_experts": experts,
        "num_experts_per_tok": top_k, "moe_expert_output_rms_norm": True, "moe_latent_size": 0,
        "moe_routed_scaling_factor": 2.8284271247461903, "moe_routing_method": "sigmoid_topk",
        "moe_load_balance_strategy": "deepseek", "global_attention_every_n_layers": global_every, "global_attention_scale": None,
        "layer_types": ["sliding_attention" if (j + 1) % global_every else "full_attention" for j in range(layers)],
        "mlp_layer_types": ["dense"] + ["sparse"] * (layers - 1), "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-12, "sliding_window": 512, "tie_word_embeddings": False, "use_cache": True,
        "rope_parameters": {"full_attention": None,
                            "sliding_attention": {"rope_theta": 1000000.0, "rope_type": "default"}},
        "ergo_experts_mxfp4": True,
    }
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--vocab", type=int, default=4096)
    a = ap.parse_args()
    print(build(a.out, hidden=a.hidden, layers=a.layers, experts=a.experts, top_k=a.top_k, vocab=a.vocab))


if __name__ == "__main__":
    main()


def build_dspark(out, target_dir, layers=2, seed=1):
    """Tiny random DSpark draft (``DSparkDraftModel`` layout of ``Amazon-FMR/Ergo-dspark``) for the tiny target."""
    g = torch.Generator().manual_seed(seed)
    tc = json.load(open(os.path.join(target_dir, "config.json")))
    H, V = tc["hidden_size"], tc["vocab_size"]
    nh, nkv, d = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
    ff = 2 * H
    taps = [0, tc["num_hidden_layers"] - 1][: tc["num_hidden_layers"]]

    def rnd(*shape, scale=0.02):
        return (torch.randn(*shape, generator=g) * scale).to(torch.bfloat16)

    t = {"fc.weight": rnd(H, len(taps) * H), "hidden_norm.weight": torch.ones(H, dtype=torch.bfloat16),
         "norm.weight": torch.ones(H, dtype=torch.bfloat16),
         "markov_head.markov_w1.weight": rnd(V, 256, scale=0.5), "markov_head.markov_w2.weight": rnd(V, 256, scale=0.5),
         "confidence_head.proj.weight": rnd(1, H + 256), "confidence_head.proj.bias": torch.zeros(1, dtype=torch.bfloat16)}
    for i in range(layers):
        p = f"layers.{i}."
        t[p + "self_attn.q_proj.weight"] = rnd(nh * d, H)
        t[p + "self_attn.k_proj.weight"] = rnd(nkv * d, H)
        t[p + "self_attn.v_proj.weight"] = rnd(nkv * d, H)
        t[p + "self_attn.o_proj.weight"] = rnd(H, nh * d)
        t[p + "self_attn.q_norm.weight"] = torch.ones(d, dtype=torch.bfloat16)
        t[p + "self_attn.k_norm.weight"] = torch.ones(d, dtype=torch.bfloat16)
        t[p + "mlp.gate_proj.weight"] = rnd(ff, H)
        t[p + "mlp.up_proj.weight"] = rnd(ff, H)
        t[p + "mlp.down_proj.weight"] = rnd(H, ff)
        t[p + "input_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
        t[p + "post_attention_layernorm.weight"] = torch.ones(H, dtype=torch.bfloat16)
    os.makedirs(out, exist_ok=True)
    save_file({k: v.contiguous() for k, v in t.items()}, os.path.join(out, "model.safetensors"))
    cfg = {"architectures": ["DSparkDraftModel"], "model_type": "qwen3", "block_size": 8, "dtype": "bfloat16",
           "dflash_config": {"markov_rank": 256, "mask_token_id": 4, "target_layer_ids": taps,
                             "markov_head_type": "vanilla", "projector_type": "dspark", "enable_confidence_head": True},
           "markov_rank": 256, "head_dim": d, "hidden_act": "silu", "hidden_size": H, "intermediate_size": ff,
           "layer_types": ["sliding_attention"] * layers, "max_position_embeddings": 1048576,
           "num_attention_heads": nh, "num_hidden_layers": layers, "num_key_value_heads": nkv,
           "num_target_layers": tc["num_hidden_layers"], "rms_norm_eps": 1e-12,
           "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"}, "rope_theta": 1000000,
           "sliding_window": 32768, "use_sliding_window": True, "tie_word_embeddings": False, "vocab_size": V,
           "draft_vocab_size": V, "bos_token_id": 2, "eos_token_id": 1, "pad_token_id": 0}
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    return out
