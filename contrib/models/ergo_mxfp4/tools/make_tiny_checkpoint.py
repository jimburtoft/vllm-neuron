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
          head_dim=128, vocab=4096, seed=0):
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
        "moe_load_balance_strategy": "deepseek", "global_attention_every_n_layers": 2, "global_attention_scale": None,
        "layer_types": ["sliding_attention" if (j + 1) % 2 else "full_attention" for j in range(layers)],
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
