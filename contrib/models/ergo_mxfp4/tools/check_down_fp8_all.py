"""repack_down_fp8 (one power-of-two scale per expert, e5m2) on every routed expert of every MoE layer: exact?"""
import json, sys, time
import torch
from safetensors import safe_open
import importlib.util, types
for m in ("nki", "nki.isa", "nki.language"):  # the repack helper is pure torch; stub the NKI imports
    sys.modules.setdefault(m, types.ModuleType(m))
sys.modules["nki"].jit = lambda f=None, **k: f
spec = importlib.util.spec_from_file_location("mx_expert", __file__.rsplit("/", 2)[0] + "/src/kernels/mx_expert.py")
K = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K)
model = sys.argv[1]
wmap = json.load(open(f"{model}/model.safetensors.index.json"))["weight_map"]
bad, t0 = [], time.time()
for li in range(1, 64):
    kq, ks = f"layers.{li}.feed_forward.down_proj", f"layers.{li}.feed_forward.down_proj_scale"
    with safe_open(f"{model}/{wmap[kq]}", "pt") as f:
        q = f.get_tensor(kq)
    with safe_open(f"{model}/{wmap[ks]}", "pt") as f:
        s = f.get_tensor(ks)
    for e0 in range(0, q.shape[0], 16):
        try:
            K.repack_down_fp8(q[e0:e0 + 16], s[e0:e0 + 16])
        except ValueError:
            for e in range(e0, e0 + 16):
                try:
                    K.repack_down_fp8(q[e:e + 1], s[e:e + 1])
                except ValueError:
                    bad.append((li, e))
    print(f"layer {li} ok so far, bad {len(bad)}  {time.time() - t0:.0f}s", flush=True)
print("INEXACT", bad)
