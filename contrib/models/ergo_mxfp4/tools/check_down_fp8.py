#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check that each (layer, rank) slice of Ergo's routed down projection is exact in float8_e5m2 under ONE power-of-two
scale (the gathered-down kernel's weight format).

For EP group g (16 experts) and I-slice j (I / itp channels) of every MoE layer: W = e2m1(code) * 2^(scale - 127),
s = ceil(log2(max|W| / 57344)), exact iff (W * 2^-s) round-trips through float8_e5m2. Prints the inexact fraction per
layer (worst rank) and the dynamic range in binades.

  python check_down_fp8.py --model /nvme/ergo-mx --epg 16 --itp 4 [--layers 1,2,32] [--ranks 0,17]
"""
import argparse
import json
import math

import torch
from safetensors import safe_open

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def dequant(q, s):
    """q u8 [E, H, I/2] (low nibble = even input), s u8 [E, H, I/32] -> fp32 [E, I, H] (row = input channel)."""
    E, H, half = q.shape
    v = torch.stack([E2M1[(q & 15).long()], E2M1[(q >> 4).long()]], -1).reshape(E, H, half * 2)
    v = v * torch.exp2(s.float() - 127.0).repeat_interleave(32, -1)
    return v.transpose(1, 2).contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--epg", type=int, default=16)
    ap.add_argument("--itp", type=int, default=4)
    ap.add_argument("--layers", default=None)
    ap.add_argument("--ranks", default=None, help="TP ranks to check (default all 64)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    wmap = json.load(open(f"{a.model}/model.safetensors.index.json"))["weight_map"]
    cfg = json.load(open(f"{a.model}/config.json"))
    L = cfg["num_hidden_layers"]
    layers = [int(x) for x in a.layers.split(",")] if a.layers else list(range(1, L))
    world = a.epg * a.itp
    ranks = [int(x) for x in a.ranks.split(",")] if a.ranks else list(range(world))
    res = {}
    for li in layers:
        kq, ks = f"layers.{li}.feed_forward.down_proj", f"layers.{li}.feed_forward.down_proj_scale"
        if kq not in wmap:
            continue
        with safe_open(f"{a.model}/{wmap[kq]}", "pt") as f:
            q = f.get_tensor(kq)
        with safe_open(f"{a.model}/{wmap[ks]}", "pt") as f:
            s = f.get_tensor(ks)
        E, H, half = q.shape
        I = half * 2
        El, Is = E // a.epg, I // a.itp
        worst, span_max, n_bad_tot = 0.0, 0.0, 0
        for r in ranks:
            g, j = r // a.itp, r % a.itp
            W = dequant(q[g * El:(g + 1) * El, :, j * Is // 2:(j + 1) * Is // 2],
                        s[g * El:(g + 1) * El, :, j * Is // 32:(j + 1) * Is // 32])  # [El, Is, H]
            mx = W.abs().max().item()
            sh = math.ceil(math.log2(mx / 57344.0))
            Wt = W * 2.0 ** (-sh)
            back = Wt.to(torch.float8_e5m2).float() * 2.0 ** sh
            nz = W != 0
            bad = (back != W) & nz
            frac = bad.sum().item() / max(1, nz.sum().item())
            mn = W.abs()[nz].min().item()
            span = math.log2(mx / mn)
            worst = max(worst, frac)
            span_max = max(span_max, span)
            n_bad_tot += int(bad.sum().item())
        res[li] = {"worst_inexact_frac": worst, "max_span_binades": span_max, "n_inexact": n_bad_tot}
        print(f"layer {li}: worst rank inexact {worst:.3e}  span {span_max:.1f} binades  inexact elems {n_bad_tot}",
              flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
