#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure ReLU^2 activation sparsity of Ergo's routed experts (input of the down projection).

Runs the HF reference layer by layer (``hf_teacher_forced.py``'s streaming loader) over a set of token sequences and,
for every MoE layer, records which of the I = 4096 intermediate channels are nonzero for each route (token, expert).
Reports, per layer:

- ``zero``: fraction of exact zeros in h = relu(x @ up)^2 over all routes;
- ``g8_zero``: fraction of 8-channel groups (the trn2 x8 dequant lane) that are all zero, per route;
- ``slice_union_rows`` / ``slice_union_g8`` at several decode batch sizes B: the batch is B distinct tokens drawn at
  random from all positions of all sequences; for each expert, the union of active channels over its routes in the batch, inside each
  TP rank's contiguous I-slice (``--itp`` slices, I / itp channels), averaged over (expert, slice) that are touched.
  This is the fraction of down-projection rows (or 8-row groups) a gathered kernel would still read.

  python relu2_sparsity.py --model /nvme/ergo-mx --texts texts.json --out sparsity.json --itp 4 --batches 1,4,16,64
"""
import argparse
import json
import time

import torch

import hf_teacher_forced as tf
from transformers import AutoConfig
from transformers.models.ergo import modeling_ergo as me

CAP = {}


def _hook_experts():
    orig = me.ErgoExpertProjections.forward

    def fwd(self, hidden_states, top_k_index, top_k_weights):
        idx = top_k_index.squeeze(-1)
        act = torch.zeros(hidden_states.shape[0], self.up_proj.shape[-1], dtype=torch.bool)
        for e in idx.unique():
            if e < self.num_experts:
                m = idx == e
                act[m] = (hidden_states[m].float() @ self.up_proj[e].float()) > 0
        CAP["act"] = act  # [routes, I]: route r = token r // k, slot r % k
        CAP["ids"] = idx.clone()
        return orig(self, hidden_states, top_k_index, top_k_weights)

    me.ErgoExpertProjections.forward = fwd


def layer_stats(acts, ids, k, n_seq, T, itp, batches, n_batches=64, seed=0):
    """acts [n_seq, T*k, I] bool, ids [n_seq, T*k]. A decode batch of size B = B distinct tokens drawn at random from
    the pool of all (sequence, position) tokens (as concurrent requests at different positions); n_batches draws."""
    I = acts.shape[-1]
    out = {"zero": 1.0 - acts.float().mean().item()}
    g8 = acts.view(*acts.shape[:-1], I // 8, 8).any(-1)
    out["g8_zero"] = 1.0 - g8.float().mean().item()
    Is = I // itp
    A = acts.reshape(n_seq * T, k, I)
    E = ids.reshape(n_seq * T, k)
    gen = torch.Generator().manual_seed(seed)
    for B in batches:
        B_ = min(B, n_seq * T)
        rows, grp, nr = [], [], []
        for _ in range(n_batches):
            tok = torch.randperm(n_seq * T, generator=gen)[:B_]
            a = A[tok].reshape(B_ * k, I)
            e = E[tok].reshape(B_ * k)
            for ex in e.unique():
                m = e == ex
                u = a[m].any(0)
                nr.append(int(m.sum()))
                us = u.view(itp, Is)
                rows.extend(us.float().mean(1).tolist())
                grp.extend(us.view(itp, Is // 8, 8).any(-1).float().mean(1).tolist())
        out[f"B{B}"] = {"slice_union_rows": sum(rows) / len(rows), "slice_union_g8": sum(grp) / len(grp),
                        "routes_per_expert": sum(nr) / len(nr)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--texts", required=True, help="json {name: [token ids]}, equal-length sequences preferred")
    ap.add_argument("--out", required=True)
    ap.add_argument("--itp", type=int, default=4)
    ap.add_argument("--batches", default="1,2,4,8,16,32,64")
    ap.add_argument("--skip-first", type=int, default=16, help="positions excluded from the statistics (prompt start)")
    ap.add_argument("--layers", default=None, help="comma list of layers to report (all MoE layers by default)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--bf16", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.bf16:
        tf.EXPERT_DTYPE, tf.BF16_LAYERS = torch.bfloat16, True
    cfg = AutoConfig.from_pretrained(a.model)
    cfg._attn_implementation = "eager"
    if hasattr(cfg, "_experts_implementation"):
        cfg._experts_implementation = "eager"
    tf.NLAYERS = cfg.num_hidden_layers
    wmap = json.load(open(f"{a.model}/model.safetensors.index.json"))["weight_map"]
    texts = json.load(open(a.texts))
    T = min(len(v) for v in texts.values())
    seqs = [v[:T] for v in texts.values()]
    n_seq = len(seqs)
    batches = [int(b) for b in a.batches.split(",")]
    want = None if a.layers is None else {int(x) for x in a.layers.split(",")}
    _hook_experts()

    emb = tf.get(a.model, wmap, "tok_embeddings.weight").float()
    hs = [emb[torch.tensor(ids)].unsqueeze(0) for ids in seqs]
    del emb
    rot = me.ErgoRotaryEmbedding(cfg)
    W = cfg.sliding_window
    res = {"T": T, "n_seq": n_seq, "itp": a.itp, "skip_first": a.skip_first, "layers": {}}
    t0 = time.time()
    for i in range(cfg.num_hidden_layers):
        lt = cfg.layer_types[i]
        with torch.device("meta"):
            layer = me.ErgoDecoderLayer(cfg, i)
        sd = tf.layer_state(a.model, wmap, i)
        layer.load_state_dict(sd, strict=False, assign=True)
        layer = layer.float().eval() if not tf.BF16_LAYERS else layer.eval()
        moe = cfg.mlp_layer_types[i] != "dense"
        acts, ids = [], []
        with torch.no_grad():
            for j in range(n_seq):
                q = torch.arange(T)[:, None]
                kk = torch.arange(T)[None, :]
                ok = kk <= q
                if lt == "sliding_attention":
                    ok = ok & (kk > q - W)
                mask = torch.where(ok, 0.0, float("-inf"))[None, None]
                pe = rot(hs[j], torch.arange(T)[None], "sliding_attention") if lt == "sliding_attention" else None
                hs[j] = layer(hs[j], position_embeddings=pe, attention_mask=mask)
                if moe:
                    acts.append(CAP.pop("act"))
                    ids.append(CAP.pop("ids"))
        if moe and (want is None or i in want):
            k = cfg.num_experts_per_tok
            A = torch.stack(acts)[:, a.skip_first * k:]
            Id = torch.stack(ids)[:, a.skip_first * k:]
            st = layer_stats(A, Id, k, n_seq, T - a.skip_first, a.itp, batches)
            res["layers"][i] = st
            print(f"layer {i}: zero {st['zero']:.3f} g8_zero {st['g8_zero']:.3f} " + " ".join(
                f"B{b}: rows {st[f'B{b}']['slice_union_rows']:.3f} g8 {st[f'B{b}']['slice_union_g8']:.3f} "
                f"r/e {st[f'B{b}']['routes_per_expert']:.1f}" for b in batches) + f"  {time.time() - t0:.0f}s",
                flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
        del layer, sd
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
