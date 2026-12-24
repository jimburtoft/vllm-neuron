"""mx_moe_pairs_gd_hs_f32 (NKI simulator) vs its torch twin and vs mx_moe_pairs_hs_f32's math.

  python test_pairs_gd_kernel.py H I T El NS [active_frac]
Up-projection columns outside a random ``active_frac`` subset get a large negative bias via the input (a constant
column of x times a negative weight row), so h is exactly zero there -- the ReLU^2 sparsity the kernel exploits."""
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "kernels"))
import mx_expert as K  # noqa: E402

H, I, T, El, NS = (int(a) for a in sys.argv[1:6])
frac = float(sys.argv[6]) if len(sys.argv) > 6 else 0.1
g = torch.Generator().manual_seed(0)
uq = torch.randint(0, 256, (El, I, H // 2), generator=g, dtype=torch.uint8)
us = torch.randint(118, 124, (El, I, H // 32), generator=g, dtype=torch.uint8)
# sparsity: per expert, inactive channels get all-negative up weights against a positive input column block
# (e2m1 code 15 = -6, 7 = +6). x[:, :32] = +1, the rest small; active channels keep their random rows.
for e in range(El):
    act = torch.rand(I, generator=g) < frac
    uq[e, ~act, :16] = 0xFF  # 32 most-negative codes on input channels 0..31
    us[e, ~act, 0] = 127 + 4  # x16 scale on that block
x = (torch.randn(T, H, generator=g) * 0.05)
x[:, :32] = 1.0
x = x.to(torch.bfloat16)
dq = torch.randint(0, 256, (El, H, I // 2), generator=g, dtype=torch.uint8)
ds = torch.randint(118, 124, (El, H, I // 32), generator=g, dtype=torch.uint8)
ur, uf = K.repack_x8(uq, us)
dr, df = K.repack_x8(dq, ds)
w8, f8 = K.repack_down_fp8(dq, ds)
rowe = torch.randint(0, El + 1, (T, 1), generator=g).float()  # El = padding row
mask = torch.zeros(El, dtype=torch.bool)
mask[rowe[rowe < El].long().unique()] = True
ids, cnt = K.split_routed(mask, 2)
offs = K.pair_offsets(ids, ur, uf, w8, f8, H, mask.sum())
hspec = torch.zeros(NS, 1, dtype=torch.int32)

# reference sparsity actually achieved
for e in range(min(El, 3)):
    m = (rowe.reshape(-1) == e)
    if m.any():
        h = torch.relu(x.float()[m] @ K._ref_deq_x8(ur[e], uf[e]))
        print(f"expert {e}: rows {int(m.sum())}, active channels {int((h > 0).any(0).sum())}/{I}")

# fp8 down == x8 down (exact format)
for e in range(El):
    assert torch.equal(w8[e].float() * f8[e].float(), K._ref_deq_x8(dr[e], df[e])), e
print("fp8 down weights == x8 records: exact")

import ml_dtypes  # noqa: E402
import nki  # noqa: E402

t0 = time.time()
args = (x.float().numpy().astype(ml_dtypes.bfloat16), rowe.numpy(), ur.numpy(), uf.numpy(),
        w8.view(torch.uint8).numpy().view(ml_dtypes.float8_e5m2), f8.numpy(), offs.numpy(), cnt.numpy(), hspec.numpy())
y = np.asarray(nki.simulate(K.mx_moe_pairs_gd_hs_f32[2])(*args))
y = torch.from_numpy(y.astype(np.float32))
print("sim s", round(time.time() - t0, 1))
ref = K.ref_moe_pairs_gd(x, rowe, ur, uf, w8, f8, ids, cnt, NS, offs)
old = K.ref_x8_moe_pairs_hs(x, rowe, ur, uf, dr, df, ids, cnt, NS, offs)
ys, rs, os_ = y.sum(0), ref.sum(0), old.sum(0)
rel = float((ys - rs).norm() / rs.norm())
rel_old = float((rs - os_).norm() / os_.norm())
print("rel sim vs twin", rel, "| twin vs x8 twin", rel_old)
pad = (rowe.reshape(-1) >= El)
ypad = ys.permute(1, 0, 2).reshape(T, H)[pad]
print("pad rows max", float(ypad.abs().max()) if pad.any() else 0.0)
print("PASS" if rel < 1e-2 and rel_old < 1e-3 else "FAIL")
