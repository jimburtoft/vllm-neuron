"""On-device compile + timing of mx_moe_pairs_hs_f32 vs mx_moe_slots_hs_bf16 at the Ergo shape (one logical core).
Single process, NEURON_RT_VISIBLE_CORES=0."""
import os, sys, time, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "kernels"))
import mx_expert as K
import vllm_neuron  # noqa
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.envs import get_compile_backend_name
H, I, T, El, NS = 8192, 1024, 128, 16, 4
g = torch.Generator().manual_seed(0)
uq = torch.randint(0, 256, (El, I, H // 2), generator=g, dtype=torch.uint8); us = torch.randint(118, 124, (El, I, H // 32), generator=g, dtype=torch.uint8)
dq = torch.randint(0, 256, (El, H, I // 2), generator=g, dtype=torch.uint8); ds = torch.randint(118, 124, (El, H, I // 32), generator=g, dtype=torch.uint8)
ur, uf = K.repack_x8(uq, us); dr, df = K.repack_x8(dq, ds)
x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16)
rowe = torch.randint(0, El, (T, 1), generator=g).float()
mask = torch.ones(El, dtype=torch.bool)
ids, cnt = K.split_routed(mask, 2)
dev = "neuron:0"

def timeit(name, fn, args):
    def _c(*a, _f=fn):
        return _f(*a)
    _c.__name__ = name
    f = torch.compile(_c, backend=get_compile_backend_name(), dynamic=False)
    ins = [a.to(dev) for a in args]
    o = f(*ins); o = o if isinstance(o, torch.Tensor) else o[0]; r = o.cpu()
    ts = []
    for _ in range(8):
        t0 = time.time(); o = f(*ins); o = o if isinstance(o, torch.Tensor) else o[0]; o.reshape(-1)[0:1].cpu(); ts.append(time.time() - t0)
    print(f"{name}: {sorted(ts)[4]*1e3:.2f} ms/call", flush=True)
    return r

offs_p = K.pair_offsets(ids, ur, uf, dr, df, H, mask.sum())
yp = timeit("pairs", wrap_nki(K.mx_moe_pairs_hs_f32)[2], (x, rowe, ur, uf, dr, df, offs_p, cnt, torch.zeros(NS, 1, dtype=torch.int32)))
offs_s = K.routed_offsets_slots_hs(ids, ids, ur, uf, dr, df, T, H, NS)
ys = timeit("slots_hs", wrap_nki(K.mx_moe_slots_hs_bf16)[2], (x, ur, uf, dr, df, offs_s, cnt, torch.zeros(El, 1, dtype=torch.int32), torch.zeros(NS, 1, dtype=torch.int32)))
# correctness: pair row t = slots output of expert rowe[t] at row t
yp = yp.float().sum(0)  # [NS, T, Hs]
ys = ys.float()  # [NS, El, T, Hs]
want = torch.stack([ys[:, int(rowe[t, 0]), t] for t in range(T)], 1)  # [NS, T, Hs]
print("rel vs slots", float((yp - want).norm() / want.norm()))
