#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Layer-streamed HF fp32 teacher-forced scorer for Ergo checkpoints too big to load at once.

Needs transformers >= 5.25 (``transformers.models.ergo``), in a separate CPU venv: vLLM 0.32 pins an older one.

Builds one HF ``ErgoDecoderLayer`` at a time in fp32, loads its weights from the native
checkpoint (renamed as transformers' conversion mapping does), runs every sequence through it,
frees it. Final norm + LM head in fp32. For each case, sequence = prompt + candidate continuation
(vLLM ids from a vllm_check.py result, and/or the HF greedy ids from the ref file); reports the
per-step gap max_logit - logit[candidate].

  python hf_teacher_forced.py --model /nvme/ergo-mx --ref prompts.json --res res.json --out tf.json --bf16
"""
import argparse
import json
import os
import re
import time

import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.ergo import modeling_ergo as me

RENAMES = [
    (r"^attention_norm\.", "input_layernorm."),
    (r"^post_attention_norm\.", "post_attention_layernorm."),
    (r"^ffn_norm\.", "pre_feedforward_layernorm."),
    (r"^post_ffn_norm\.", "post_feedforward_layernorm."),
    (r"^post_attention_residual\.scale$", "attention_residual_gate.weight"),
    (r"^post_ffn_residual\.scale$", "feedforward_residual_gate.weight"),
    (r"^attention\.wqkv\.", "self_attn.qkv_proj."),
    (r"^attention\.wo\.", "self_attn.o_proj."),
    (r"^attention\.q_norm\.", "self_attn.q_norm."),
    (r"^attention\.k_norm\.", "self_attn.k_norm."),
    (r"^feed_forward\.up\.", "mlp.up_proj."),
    (r"^feed_forward\.down\.", "mlp.down_proj."),
    (r"^feed_forward\.router_bias$", "mlp.gate.e_score_correction_bias"),
    (r"^feed_forward\.up_proj$", "mlp.experts.up_proj"),
    (r"^feed_forward\.down_proj$", "mlp.experts.down_proj"),
    (r"^feed_forward\.expert_output_norm\.scale$", "mlp.experts.post_expert_norm.weight"),
    (r"^feed_forward\.shared_expert_output_norm\.scale$", "mlp.shared_experts.norm.weight"),
]
TRANSPOSE = {
    "feed_forward.gate_kernel": "mlp.gate.linear.weight",
    "feed_forward.shared_up_proj": "mlp.shared_experts.up_proj.weight",
    "feed_forward.shared_down_proj": "mlp.shared_experts.down_proj.weight",
}


E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


PAIR = torch.stack([E2M1[torch.arange(256) & 15], E2M1[torch.arange(256) >> 4]], -1)  # [256, 2]


def mx_dequant_t(q, sc, dtype=torch.float32):
    """uint8 [E, out, in/2] + uint8 [E, out, in/32] -> dtype [E, in, out] (transposed), one expert at a time."""
    E, O, half = q.shape
    out = torch.empty(E, half * 2, O, dtype=dtype)
    scale_t = torch.exp2(torch.arange(256, dtype=torch.float32) - 127.0)
    for e in range(E):
        v = PAIR[q[e].long()].reshape(O, sc.shape[-1], 32) * scale_t[sc[e].long()].unsqueeze(-1)
        out[e] = v.reshape(O, half * 2).t().to(dtype)
    return out


def layer_state(model_dir, wmap, i, keep=None):
    pre = f"layers.{i}."
    files = sorted({f for k, f in wmap.items() if k.startswith(pre)})
    if REMOTE:
        t = _PREFETCH.pop(i, None)
        if t is not None:
            t.join()
        files = [_remote_layer_file(i, model_dir)]
        _prefetch(i, model_dir, NLAYERS)
    sd = {}
    raw = {}
    for f in files:
        with safe_open(f if REMOTE else f"{model_dir}/{f}", "pt") as s:
            for k in s.keys():
                if not k.startswith(pre):
                    continue
                loc = k[len(pre):]
                t = s.get_tensor(k)
                if t.dtype == torch.uint8:
                    t = t.clone()
                    raw[loc] = t
                    continue
                t = t.float()
                if loc in TRANSPOSE:
                    sd[TRANSPOSE[loc]] = t.t().contiguous()
                    continue
                new = loc
                for a, b in RENAMES:
                    new2 = re.sub(a, b, new)
                    if new2 != new:
                        new = new2
                        break
                else:
                    raise KeyError(f"unmapped {k}")
                sd[new] = t
    if raw:
        # MXFP4 experts stored (out, in): up [E, I, H/2] -> HF [E, H, I]; down [E, H, I/2] -> HF [E, I, H]
        for name in ("up_proj", "down_proj"):
            sd[f"mlp.experts.{name}"] = mx_dequant_t(raw.pop(f"feed_forward.{name}"), raw.pop(f"feed_forward.{name}_scale"),
                                                     EXPERT_DTYPE)
    if keep is not None and "mlp.experts.up_proj" in sd:
        idx = torch.tensor(keep)
        for k in ("mlp.experts.up_proj", "mlp.experts.down_proj", "mlp.experts.post_expert_norm.weight",
                  "mlp.gate.e_score_correction_bias", "mlp.gate.linear.weight"):
            sd[k] = sd[k].index_select(0, idx).contiguous()
    return sd


NLAYERS = 64
EXPERT_DTYPE = torch.float32
BF16_LAYERS = False
REMOTE = None  # HF repo id when streaming the full release layer by layer


_PREFETCH = {}


def _prefetch(i, tmpdir, n_layers, ahead=3):
    """Start background downloads of layers i+1..i+ahead."""
    import threading
    for j in range(i + 1, min(n_layers, i + 1 + ahead)):
        if j not in _PREFETCH:
            t = threading.Thread(target=_remote_layer_file, args=(j, tmpdir), daemon=True)
            t.start()
            _PREFETCH[j] = t


def _remote_layer_file(i, tmpdir):
    """Download the release shard that holds layer i (one layer per shard) to tmpdir; return its path."""
    import subprocess
    shard = f"model-{i + 2:05d}-of-00065.safetensors"
    dst = os.path.join(tmpdir, shard)
    if not os.path.exists(dst):
        url = f"https://huggingface.co/{REMOTE}/resolve/main/{shard}"
        for t in range(20):
            r = subprocess.run(["curl", "-sfL", "--retry", "10", "-o", dst + ".part", url])
            if r.returncode == 0:
                os.replace(dst + ".part", dst)
                break
            time.sleep(30)
    return dst


def get(model_dir, wmap, key):
    with safe_open(f"{model_dir}/{wmap[key]}", "pt") as s:
        return s.get_tensor(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--res", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--texts", default=None, help="json {name: [token ids]} -> report NLL / PPL per text")
    ap.add_argument("--keep", default=None, help="json {layer: [local expert positions]} subset of the checkpoint experts")
    ap.add_argument("--no-cont", action="store_true", help="skip continuation scoring (texts only)")
    ap.add_argument("--bf16", action="store_true", help="HF bf16 semantics (fp32 norms/gates/router/embeds, bf16 matmuls); needed for 256 experts in RAM")
    ap.add_argument("--remote", default=None, help="stream full release from HF (e.g. Amazon-FMR/Ergo); --model is a tmp dir with config/tokenizer + index + head shard")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    global REMOTE, EXPERT_DTYPE, BF16_LAYERS, NLAYERS
    REMOTE = a.remote
    if a.bf16:
        EXPERT_DTYPE, BF16_LAYERS = torch.bfloat16, True
    cfg = AutoConfig.from_pretrained(a.model)
    NLAYERS = cfg.num_hidden_layers
    keep = {int(k): v for k, v in json.load(open(a.keep)).items()} if a.keep else None
    if keep is not None:
        ne = len(next(iter(keep.values())))
        cfg.num_experts = ne
        cfg.num_experts_per_tok = min(cfg.num_experts_per_tok, ne)
    cfg._attn_implementation = "eager"
    if hasattr(cfg, "_experts_implementation"):
        cfg._experts_implementation = "eager"
    wmap = json.load(open(f"{a.model}/model.safetensors.index.json"))["weight_map"]
    ref = json.load(open(a.ref)) if a.ref else {"cases": []}
    res = json.load(open(a.res)) if a.res else None

    seqs = []  # (case, kind, prompt_len, ids)
    texts = json.load(open(a.texts)) if a.texts else {}
    for name, ids in texts.items():
        seqs.append((name, "text", 1, ids))
    for ci, c in enumerate([] if a.no_cont else ref["cases"]):
        if c.get("greedy_ids"):
            seqs.append((ci, "hf_bf16", len(c["prompt_ids"]), c["prompt_ids"] + c["greedy_ids"]))
        if res:
            seqs.append((ci, "vllm", len(c["prompt_ids"]), c["prompt_ids"] + res["cases"][ci]["vllm_ids"]))

    emb = get(a.model, wmap, "tok_embeddings.weight").float()
    hs = [emb[torch.tensor(ids)].unsqueeze(0) for *_, ids in seqs]
    del emb
    rot = me.ErgoRotaryEmbedding(cfg)
    W = cfg.sliding_window
    t0 = time.time()
    for i in range(cfg.num_hidden_layers):
        lt = cfg.layer_types[i]
        with torch.device("meta"):
            layer = me.ErgoDecoderLayer(cfg, i)
        sd = layer_state(a.model, wmap, i, keep.get(i) if keep else None)
        layer.load_state_dict(sd, strict=False, assign=True)
        missing = [k for k, p in layer.state_dict().items() if p.is_meta]
        if missing:
            raise RuntimeError(f"layer {i}: params not loaded {missing}")
        if BF16_LAYERS:
            keep32 = list(getattr(me.ErgoPreTrainedModel, "_keep_in_fp32_modules_strict", []) or [])
            for n, p in layer.named_parameters():
                want = torch.float32 if any(k in n for k in keep32) else torch.bfloat16
                if p.dtype != want:
                    p.data = p.data.to(want)
            for n, b in layer.named_buffers():
                if b.is_floating_point() and b.dtype != torch.float32:
                    b.data = b.data.float()
            layer = layer.eval()
        else:
            layer = layer.float().eval()
        with torch.no_grad():
            for j, (_, _, _, ids) in enumerate(seqs):
                T = len(ids)
                q = torch.arange(T)[:, None]
                kk = torch.arange(T)[None, :]
                ok = kk <= q
                if lt == "sliding_attention":
                    ok = ok & (kk > q - W)
                mask = torch.where(ok, 0.0, float("-inf"))[None, None]
                pe = rot(hs[j], torch.arange(T)[None], "sliding_attention") if lt == "sliding_attention" else None
                hs[j] = layer(hs[j], position_embeddings=pe, attention_mask=mask)
        del layer, sd
        if REMOTE:
            os.remove(_remote_layer_file(i, a.model))
        print(f"layer {i} ({lt}) done {time.time() - t0:.0f}s", flush=True)

    norm_w = get(a.model, wmap, "norm.weight").float()
    lm = get(a.model, wmap, "output.weight").float()
    out = {}
    with torch.no_grad():
        for j, (ci, kind, P, ids) in enumerate(seqs):
            h = torch.nn.functional.rms_norm(hs[j][0], (hs[j].shape[-1],), norm_w, cfg.rms_norm_eps)
            lg = h[P - 1 : len(ids) - 1] @ lm.t()
            cont = ids[P:]
            if kind == "text":
                lp = torch.log_softmax(lg, -1)
                nll = -lp[torch.arange(len(cont)), torch.tensor(cont)]
                out.setdefault("ppl", {})[ci] = {"tokens": len(cont), "nll": round(float(nll.mean()), 4),
                                                 "ppl": round(float(nll.mean().exp()), 3),
                                                 "top1_acc": round(float((lg.argmax(-1) == torch.tensor(cont)).float().mean()), 4)}
                continue
            gaps = [float(lg[t].max() - lg[t, tok]) for t, tok in enumerate(cont)]
            rec = out.setdefault(ci, {"case": ci})
            rec[f"{kind}_gaps"] = gaps
            rec[kind] = {"max": round(max(gaps), 4), "mean": round(sum(gaps) / len(gaps), 5),
                         "nonzero": sum(g > 0 for g in gaps), "n": len(gaps)}
            rec[f"{kind}_top1_fp32"] = [int(x) for x in lg.argmax(-1)[:8]]
    ppl = out.pop("ppl", None)
    for ci in sorted(out):
        print(json.dumps({k: v for k, v in out[ci].items() if not k.endswith("_gaps")}), flush=True)
    if ppl:
        print("PPL", json.dumps(ppl), flush=True)
    json.dump({"cases": [out[k] for k in sorted(out)], "ppl": ppl}, open(a.out, "w"))


if __name__ == "__main__":
    main()
