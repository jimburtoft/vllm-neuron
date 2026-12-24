"""Two-kernel gathered down (sim): mx_moe_pairs_up_hT -> gd_items (torch) -> mx_moe_gd_items_hs_f32, vs the x8 pair
twin.  python test_gd2_kernels.py H I T El NS [active_frac]"""
import os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "kernels"))
import mx_expert as K
H, I, T, El, NS = (int(a) for a in sys.argv[1:6])
frac = float(sys.argv[6]) if len(sys.argv) > 6 else 0.1
g = torch.Generator().manual_seed(0)
uq = torch.randint(0, 256, (El, I, H // 2), generator=g, dtype=torch.uint8)
us = torch.randint(118, 124, (El, I, H // 32), generator=g, dtype=torch.uint8)
for e in range(El):
    act = torch.rand(I, generator=g) < frac
    uq[e, ~act, :16] = 0xFF
    us[e, ~act, 0] = 127 + 4
x = torch.randn(T, H, generator=g) * 0.05
x[:, :32] = 1.0
x = x.to(torch.bfloat16)
dq = torch.randint(0, 256, (El, H, I // 2), generator=g, dtype=torch.uint8)
ds = torch.randint(118, 124, (El, H, I // 32), generator=g, dtype=torch.uint8)
ur, uf = K.repack_x8(uq, us); dr, df = K.repack_x8(dq, ds); w8, f8 = K.repack_down_fp8(dq, ds)
rowe = torch.randint(0, El + 1, (T, 1), generator=g).float()
mask = torch.zeros(El, dtype=torch.bool); mask[rowe[rowe < El].long().unique()] = True
ids, cnt = K.split_routed(mask, 2)
offs = K.pair_offsets(ids, ur, uf, w8, f8, H, mask.sum())
hspec = torch.zeros(NS, 1, dtype=torch.int32)
import ml_dtypes, nki
bf = lambda t: t.float().numpy().astype(ml_dtypes.bfloat16)
t0 = time.time()
hT = np.asarray(nki.simulate(K.mx_moe_pairs_up_hT[2])(bf(x), rowe.numpy(), ur.numpy(), uf.numpy(), offs.numpy(), cnt.numpy(), K.gd_row_base(2, ids.shape[1], I, T).numpy()))
hT = torch.from_numpy(hT.astype(np.float32)).to(torch.bfloat16)
ref_hT = K.ref_moe_pairs_up_hT(x, rowe, ur, uf, ids, cnt, offs)
EH = ids.shape[1]
ok = torch.arange(EH).unsqueeze(0) < cnt.long()
mrows = ok.reshape(-1).repeat_interleave(I + 1)
print("hT sim vs twin max", float((hT.float() - ref_hT.float())[mrows].abs().max()))
wi, hi, fi, ic = K.gd_items(hT, ids, cnt, I, H, 2)
print("items per program", ic.reshape(-1).tolist(), "of", wi.shape[1])
y = np.asarray(nki.simulate(K.mx_moe_gd_items_hs_f32[2])(
    bf(hT), w8.view(torch.uint8).numpy().view(ml_dtypes.float8_e5m2), f8.numpy(), wi.numpy(), hi.numpy(), fi.numpy(),
    ic.numpy(), hspec.numpy()))
y = torch.from_numpy(y.astype(np.float32)).sum(0)
print("sim s", round(time.time() - t0, 1))
old = K.ref_x8_moe_pairs_hs(x, rowe, ur, uf, dr, df, ids, cnt, NS, offs).sum(0)
twin = K.ref_moe_gd_items(hT, w8, f8, wi, hi, fi, ic, NS).sum(0)
r1 = float((y - old).norm() / old.norm()); r2 = float((twin - old).norm() / old.norm())
print("rel sim vs x8 twin", r1, "| items twin vs x8 twin", r2)
print("PASS" if r1 < 1e-2 and r2 < 1e-2 else "FAIL")
