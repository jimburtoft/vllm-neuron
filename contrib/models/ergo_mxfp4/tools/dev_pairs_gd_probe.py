"""Device timing + accuracy: mx_moe_pairs_gd_hs_f32 (gathered fp8 down) vs mx_moe_pairs_hs_f32 at the Ergo rank shape.

  NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182 NEURON_RT_VISIBLE_CORES=0 NEURON_LOGICAL_NC_CONFIG=2 \
    python dev_pairs_gd_probe.py [experts=16] [rows=128] [active_frac=0.12]
Active channels are set as in test_pairs_gd_kernel.py (inactive up rows driven negative)."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "kernels"))
import mx_expert as K  # noqa: E402
import vllm_neuron  # noqa: E402,F401
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki  # noqa: E402
from vllm_neuron.envs import get_compile_backend_name  # noqa: E402

El = int(sys.argv[1]) if len(sys.argv) > 1 else 16
T = int(sys.argv[2]) if len(sys.argv) > 2 else 128
frac = float(sys.argv[3]) if len(sys.argv) > 3 else 0.12
H, I, NS = 8192, 1024, 4
g = torch.Generator().manual_seed(0)
uq = torch.randint(0, 256, (El, I, H // 2), generator=g, dtype=torch.uint8)
us = torch.randint(118, 124, (El, I, H // 32), generator=g, dtype=torch.uint8)
for e in range(El):
    act = torch.rand(I, generator=g) < frac
    uq[e, ~act, :16] = 0xFF
    us[e, ~act, 0] = 127 + 4
x = torch.randn(T, H, generator=g) * 0.05
x[:, :32] = 1.0
if os.environ.get("XNAN"):
    x[0, 100] = float("nan")
x = x.to(torch.bfloat16)
dq = torch.randint(0, 256, (El, H, I // 2), generator=g, dtype=torch.uint8)
ds = torch.randint(118, 124, (El, H, I // 32), generator=g, dtype=torch.uint8)
ur, uf = K.repack_x8(uq, us)
dr, df = K.repack_x8(dq, ds)
w8, f8 = K.repack_down_fp8(dq, ds)
# MODE (env): all = every row routed round-robin over El experts; pad = only NR_ROWS rows routed (others padding,
# El), experts with no row and padding entries (row-mask id -1) present -> zero active rows for those entries
mode = os.environ.get("MODE", "all")
if mode == "all":
    rowe = (torch.arange(T) % El).float().unsqueeze(1)
    mask = torch.ones(El, dtype=torch.bool)
else:
    nr = int(os.environ.get("NR_ROWS", "1"))
    rowe = torch.full((T, 1), float(El))
    rowe[:nr, 0] = torch.arange(nr).float() % El
    mask = torch.zeros(El, dtype=torch.bool)
    mask[rowe[rowe < El].long().unique()] = True
ids, cnt = K.split_routed(mask, 2)
offs = K.pair_offsets(ids, ur, uf, dr, df, H, mask.sum())
offs8 = K.pair_offsets(ids, ur, uf, w8, f8, H, mask.sum())
print("mode", mode, "cnt", cnt.reshape(-1).tolist(), "ids", ids.tolist(), "mid", offs8[..., 5].tolist(), flush=True)
hspec = torch.zeros(NS, 1, dtype=torch.int32)
dev = "neuron:0"


def timeit(name, fn, args):
    def _c(*a, _f=fn):
        return _f(*a)
    _c.__name__ = name
    f = torch.compile(_c, backend=get_compile_backend_name(), dynamic=False)
    ins = [a.to(dev) for a in args]
    o = f(*ins)
    o = o if isinstance(o, torch.Tensor) else o[0]
    r = o.cpu()
    ts = []
    for _ in range(10):
        t0 = time.time()
        o = f(*ins)
        o = o if isinstance(o, torch.Tensor) else o[0]
        o.reshape(-1)[0:1].cpu()
        ts.append(time.time() - t0)
    ms = sorted(ts)[5] * 1e3
    print(f"{name}: {ms:.3f} ms/call ({El} experts, {T} rows, active ~{frac:.2f}) -> {ms * 2e3 / El:.1f} us/expert",
          flush=True)
    return r


yb = timeit("pairs_x8", wrap_nki(K.mx_moe_pairs_hs_f32)[2], (x, rowe, ur, uf, dr, df, offs, cnt, hspec))
ka, kb = wrap_nki(K.mx_moe_pairs_up_hT)[2], wrap_nki(K.mx_moe_gd_items_hs_f32)[2]


def two(x_, rowe_, ur_, uf_, w8_, f8_, offs_, cnt_, hspec_, ids_):
    hT = ka(x_, rowe_, ur_, uf_, offs_, cnt_, K.gd_row_base(2, ids_.shape[1], uf_.shape[2], x_.shape[0], x_.device))
    hT = hT if isinstance(hT, torch.Tensor) else hT[0]
    wi, hi, fi, ic = K.gd_items(hT, ids_, cnt_, ur_.shape[0] and uf_.shape[2], x_.shape[1], 2)
    return kb(hT, w8_, f8_, wi, hi, fi, ic, hspec_)


yg = timeit("pairs_gd2", two, (x, rowe, ur, uf, w8, f8, offs8, cnt, hspec, ids.to(torch.int32)))
a, b = yb.float().sum(0), yg.float().sum(0)
print("rel gd vs x8", float((a - b).norm() / a.norm()))

# component timing
rb = K.gd_row_base(2, ids.shape[1], I, T)
_ = timeit("A_up_hT", ka, (x, rowe, ur, uf, offs8, cnt, rb))
hT_cpu = K.ref_moe_pairs_up_hT(x, rowe, ur, uf, ids, cnt, offs8)
wi, hi, fi, ic = K.gd_items(hT_cpu, ids.to(torch.int32), cnt, I, H, 2)
print("items per program", ic.reshape(-1).tolist(), flush=True)
_ = timeit("B_items", kb, (hT_cpu, w8, f8, wi, hi, fi, ic, hspec))
_ = timeit("glue_gd_items", lambda h, i_, c_: K.gd_items(h, i_, c_, I, H, 2)[0], (hT_cpu, ids.to(torch.int32), cnt))
