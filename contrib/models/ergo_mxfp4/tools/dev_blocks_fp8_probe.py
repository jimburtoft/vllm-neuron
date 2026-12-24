"""Device: mx_moe_blocks_fp8_hs_bf16 vs mx_moe_blocks_hs_bf16 (prefill token-grouped blocks), one logical core."""
import os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "kernels"))
import mx_expert as K
import vllm_neuron  # noqa
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.envs import get_compile_backend_name
H, I, NS = 8192, 1024, 4
El = int(sys.argv[1]) if len(sys.argv) > 1 else 16
NB = int(sys.argv[2]) if len(sys.argv) > 2 else 20
g = torch.Generator().manual_seed(0)
uq = torch.randint(0, 256, (El, I, H // 2), generator=g, dtype=torch.uint8); us = torch.randint(118, 124, (El, I, H // 32), generator=g, dtype=torch.uint8)
dq = torch.randint(0, 256, (El, H, I // 2), generator=g, dtype=torch.uint8); ds = torch.randint(118, 124, (El, H, I // 32), generator=g, dtype=torch.uint8)
ur, uf = K.repack_x8(uq, us); dr, df = K.repack_x8(dq, ds); w8, f8 = K.repack_down_fp8(dq, ds)
xg = (torch.randn(NB * 128, H, generator=g) * 0.5).to(torch.bfloat16)
nprog = 2; EH = (NB + 1) // 2
ids = torch.zeros(nprog, EH, dtype=torch.long); blocks = torch.zeros(nprog, EH, dtype=torch.long); cnt = torch.zeros(nprog, 1, dtype=torch.int32)
for b in range(NB):
    p, i = b % nprog, b // nprog; ids[p, i], blocks[p, i] = b % El, b; cnt[p, 0] += 1
o1 = K.block_offsets(ids, blocks, ur, uf, dr, df, H, NS); o2 = K.block_offsets_fp8(ids, blocks, ur, uf, w8, f8, H, NS)
hs = torch.zeros(NS, 1, dtype=torch.int32); dev = "neuron:0"
def timeit(name, fn, args):
    def _c(*a, _f=fn):
        return _f(*a)
    _c.__name__ = name
    f = torch.compile(_c, backend=get_compile_backend_name(), dynamic=False)
    ins = [a.to(dev) for a in args]
    o = f(*ins); o = o if isinstance(o, torch.Tensor) else o[0]; r = o.cpu()
    ts = []
    for _ in range(6):
        t0 = time.time(); o = f(*ins); o = o if isinstance(o, torch.Tensor) else o[0]; o.reshape(-1)[0:1].cpu(); ts.append(time.time() - t0)
    print(f"{name}: {sorted(ts)[3]*1e3:.3f} ms/call ({NB} blocks)", flush=True)
    return r
a = timeit("blocks_x8", wrap_nki(K.mx_moe_blocks_hs_bf16)[2], (xg, ur, uf, dr, df, o1, cnt, hs))
b = timeit("blocks_fp8", wrap_nki(K.mx_moe_blocks_fp8_hs_bf16)[2], (xg, ur, uf, w8, f8, o2, cnt, hs))
print("rel", float((a.float() - b.float()).norm() / a.float().norm()))
