# SPDX-License-Identifier: Apache-2.0
"""On-device check of the general DFlash draft block (Trainium): sliding / causal draft layers, bias, YaRN /
llama3 / linear RoPE, padded and deinterleaved target hidden, partial K. Each case builds a tiny random draft
in the z-lab checkpoint format, loads it with the Neuron loader, runs one proposal on a NeuronCore through
torch.compile (the decode-attention NKI kernel path), and compares the logits with the HF-math reference on CPU.

Run on a trn2 host (one core, TP=1):
    NEURON_RT_VISIBLE_CORES=0 NEURON_RT_ROOT_COMM_ID=localhost:61239 \
    PYTHONPATH=<tree> python test/vllm_neuron/vllm/spec_decode/device_dflash_general.py
"""

import json
import os
import socket
import sys
import tempfile
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from test.vllm_neuron.vllm.spec_decode.test_dflash_general import _ref_block_attn  # noqa: E402

SWA, FULL = "sliding_attention", "full_attention"
YARN = {"rope_type": "yarn", "factor": 8.0, "beta_fast": 32.0, "beta_slow": 1.0,
        "original_max_position_embeddings": 128, "truncate": False}
LLAMA3 = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
          "original_max_position_embeddings": 128}
LINEAR = {"rope_type": "linear", "factor": 2.0}

CASES = [
    # name, hd, layer_types, window, bias, rope, padded(H, Hp, groups), K
    ("full_hd128", 128, [FULL, FULL], None, False, None, None, 3),
    ("swa_causal_hd128", 128, [SWA, SWA, FULL], 96, False, None, None, 3),
    ("gptoss_hd64", 64, [FULL, FULL], None, True, YARN, (192, 256, 1), 3),
    ("gptoss_hd64_k1", 64, [FULL, FULL], None, True, YARN, (192, 256, 1), 1),
    ("gptoss_hd64_groups4", 64, [FULL, FULL], None, True, YARN, (192, 256, 4), 3),
    ("llama3_hd128", 128, [FULL, FULL], None, False, LLAMA3, None, 3),
    ("linear_hd64", 64, [FULL, FULL], None, False, LINEAR, None, 3),
    ("swa_hd64_bias", 64, [SWA, FULL], 96, True, YARN, None, 3),
    ("gptoss_two_kv_groups", 64, [FULL, FULL, FULL, FULL], None, True, YARN, (192, 256, 1), 3),
]


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def init_tp():
    import torch.distributed as dist
    from vllm.distributed import parallel_state as ps

    if not dist.is_initialized():
        ps.init_distributed_environment(world_size=1, rank=0, local_rank=0,
                                        distributed_init_method=f"tcp://127.0.0.1:{_free_port()}", backend="gloo")
    if not ps.model_parallel_is_initialized():
        from vllm.config import VllmConfig, set_current_vllm_config

        with set_current_vllm_config(VllmConfig()):
            ps.initialize_model_parallel(1, 1, backend="gloo")
    from vllm_neuron.parallel.neuron_parallel_state import stamp_spmd_rank_tensors

    return stamp_spmd_rank_tensors("cpu")


def build_weights(gen, H, I, L, nh, nkv, hd, bias, n=2):
    def r(*shape, s=0.05):
        return torch.randn(*shape, generator=gen) * s

    w = {"fc.weight": r(H, n * H), "hidden_norm.weight": 1 + r(H), "norm.weight": 1 + r(H)}
    for i in range(L):
        p = f"layers.{i}."
        w[p + "self_attn.q_proj.weight"] = r(nh * hd, H)
        w[p + "self_attn.k_proj.weight"] = r(nkv * hd, H)
        w[p + "self_attn.v_proj.weight"] = r(nkv * hd, H)
        w[p + "self_attn.o_proj.weight"] = r(H, nh * hd)
        if bias:
            w[p + "self_attn.q_proj.bias"] = r(nh * hd, s=0.3)
            w[p + "self_attn.k_proj.bias"] = r(nkv * hd, s=0.3)
            w[p + "self_attn.v_proj.bias"] = r(nkv * hd, s=0.3)
            w[p + "self_attn.o_proj.bias"] = r(H, s=0.3)
        w[p + "self_attn.q_norm.weight"] = 1 + r(hd)
        w[p + "self_attn.k_norm.weight"] = 1 + r(hd)
        w[p + "mlp.gate_proj.weight"] = r(I, H)
        w[p + "mlp.up_proj.weight"] = r(I, H)
        w[p + "mlp.down_proj.weight"] = r(H, I)
        w[p + "input_layernorm.weight"] = 1 + r(H)
        w[p + "post_attention_layernorm.weight"] = 1 + r(H)
    return {k: v.to(torch.bfloat16) for k, v in w.items()}


def run_case(name, hd, layer_types, window, bias, rope, padded, K):
    from safetensors.torch import save_file

    from vllm_neuron import envs
    from vllm_neuron.model.llama3.eagle3_model import to_target_hidden_layout
    from vllm_neuron.model.neuron_config import NeuronConfig
    from vllm_neuron.model.qwen3.config import DFlashConfig
    from vllm_neuron.model.qwen3.dflash_model import DFlashQwen3ForCausalLM
    from vllm_neuron.vllm.spec_decode.dflash import prepare_draft_hidden_layout

    gen = torch.Generator().manual_seed(hash(name) % 1000)
    H, Hp, groups = padded if padded else (256, 256, 1)
    L, nh, nkv, I, V, block = len(layer_types), 4, 2, 512, 512, 4
    w = build_weights(gen, H, I, L, nh, nkv, hd, bias)
    cfg_json = {
        "architectures": ["DFlashDraftModel"], "model_type": "qwen3", "vocab_size": V, "hidden_size": H,
        "intermediate_size": I, "num_hidden_layers": L, "num_attention_heads": nh, "num_key_value_heads": nkv,
        "head_dim": hd, "attention_bias": bias, "rope_theta": 10000.0, "rope_scaling": rope,
        "max_position_embeddings": 4096, "rms_norm_eps": 1e-6, "block_size": block,
        "layer_types": layer_types, "sliding_window": window,
        "dflash_config": {"mask_token_id": 3, "target_layer_ids": [0, 1]}, "torch_dtype": "bfloat16",
    }
    tmp = tempfile.mkdtemp()
    save_file({k: v.contiguous() for k, v in w.items()}, os.path.join(tmp, "model.safetensors"))
    json.dump(cfg_json, open(os.path.join(tmp, "config.json"), "w"))

    hf = SimpleNamespace(**cfg_json)
    prepare_draft_hidden_layout(hf, Hp if padded else None, groups)
    d = dict(cfg_json, hidden_size=hf.hidden_size, unpadded_hidden_size=hf.unpadded_hidden_size,
             target_hidden_pad_groups=hf.target_hidden_pad_groups)
    dev = torch.device(os.environ.get("DFLASH_TEST_DEVICE", "neuron:0"))
    with torch.device("meta"):
        model = DFlashQwen3ForCausalLM.from_configs(d, start_layer_idx=30,
                                                    neuron_config=NeuronConfig(on_device_sampling_config=None))
    model.num_speculative_tokens = K
    model.load_weights(tmp, dev)
    model = model.to(dev).eval()

    def lay(x):
        return to_target_hidden_layout(x, H, Hp, groups) if padded else x

    embed = (torch.randn(V, H, generator=gen) * 0.5).to(torch.bfloat16)
    head = (torch.randn(V, H, generator=gen) * 0.1).to(torch.bfloat16)
    model.model.embed_tokens.weight = torch.nn.Parameter(lay(embed).to(dev), requires_grad=False)
    model.lm_head.weight = torch.nn.Parameter(lay(head).to(dev), requires_grad=False)
    model._return_logits = True

    kv_block, max_blocks, num_blocks = 128, 4, 8
    kv = {}
    for spec in model.get_kv_spec().layers:
        shape = (num_blocks, spec.num_kv_heads, kv_block, spec.head_size)
        kv[spec.name] = [torch.zeros(shape, dtype=torch.bfloat16, device=dev),
                         torch.zeros(shape, dtype=torch.bfloat16, device=dev)]
    model.bind_kv_cache(kv)
    ctx_len = 300
    ctx = (torch.randn(ctx_len, 2 * H, generator=gen)).to(torch.bfloat16)
    ctx_in = torch.cat([lay(c) for c in torch.split(ctx, H, 1)], 1) if padded else ctx
    tables = [[5, 2, 7, 1]]
    if "two_kv_groups" in name:
        tables.append([3, 6, 4, 0])  # a second group: its own blocks, layers alternate
    metas = [{"slot_mapping": None, "block_size": kv_block, "kv_group": g,
              "block_table_tensor": torch.tensor([t], dtype=torch.int32, device=dev),
              "max_blocks_per_seq": max_blocks} for g, t in enumerate(tables)]
    meta = {f"layers.{30 + i}.self_attn": metas[i % len(metas)] for i in range(L)}

    def fwd(target_positions, target_hidden_states, last_token_indices, raw):
        return model(target_positions=target_positions, target_hidden_states=target_hidden_states,
                     last_token_indices=last_token_indices, attn_metadata=meta,
                     raw_sampled_token_ids=raw, prev_sampled_token_ids=None, prev_num_draft_tokens=None,
                     req_indices_per_token=None, cur_num_draft_tokens=None)

    torch._dynamo.reset()
    run = fwd if dev.type == "cpu" else torch.compile(fwd, backend=envs.get_compile_backend_name(), fullgraph=True)
    with torch.no_grad():
        _, drafts, logits = run(torch.arange(ctx_len, device=dev), ctx_in.to(dev),
                                torch.tensor([ctx_len - 1], device=dev),
                                torch.tensor([[17]], dtype=torch.int32, device=dev))
    logits = logits.cpu().float()
    cfg = DFlashConfig.from_configs(dict(cfg_json))
    ids = torch.tensor([17] + [3] * (block - 1))
    ref_h = _ref_block_attn({k: v.float() for k, v in w.items()}, cfg, embed[ids].float(), ctx.float())
    ref = F.linear(ref_h[1:], head.float())[:K]
    rel = ((logits - ref).abs().max() / ref.abs().max()).item()
    agree = (logits.argmax(-1) == ref.argmax(-1)).float().mean().item()
    ok = rel < 0.03
    print(f"{name:24s} rel_max_err={rel:.4f} argmax_agree={agree:.2f} {'OK' if ok else 'FAIL'}", flush=True)
    return ok


if __name__ == "__main__":
    init_tp()
    only = sys.argv[1:] or [c[0] for c in CASES]
    results = [run_case(*c) for c in CASES if c[0] in only]
    print("DEVICE_ALL_OK" if all(results) else "DEVICE_FAILED", flush=True)
