"""mx_moe_pairs_hs_f32 (sim): per-program partials summed == per-row reference (each pair row its own expert)."""
import os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "kernels"))
import mx_expert as K
H, I, T, El, NS = (int(a) for a in sys.argv[1:6])
g = torch.Generator().manual_seed(0)
uq = torch.randint(0, 256, (El, I, H // 2), generator=g, dtype=torch.uint8); us = torch.randint(118, 124, (El, I, H // 32), generator=g, dtype=torch.uint8)
dq = torch.randint(0, 256, (El, H, I // 2), generator=g, dtype=torch.uint8); ds = torch.randint(118, 124, (El, H, I // 32), generator=g, dtype=torch.uint8)
ur, uf = K.repack_x8(uq, us); dr, df = K.repack_x8(dq, ds)
x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16)
rowe = torch.randint(0, El + 1, (T, 1), generator=g).float()  # El = padding row
mask = torch.zeros(El, dtype=torch.bool); mask[rowe[rowe < El].long().unique()] = True
ids, cnt = K.split_routed(mask, 2)
offs = K.pair_offsets(ids, ur, uf, dr, df, H, mask.sum())
hspec = torch.zeros(NS, 1, dtype=torch.int32)
import nki, ml_dtypes
t0 = time.time()
y = np.asarray(nki.simulate(K.mx_moe_pairs_hs_f32[2])(x.float().numpy().astype(ml_dtypes.bfloat16), rowe.numpy(), ur.numpy(),
                                                   uf.numpy(), dr.numpy(), df.numpy(), offs.numpy(), cnt.numpy(), hspec.numpy()))
y = torch.from_numpy(y.astype(np.float32)).sum(0)  # [NS, T, Hs]
y = y.permute(1, 0, 2).reshape(T, H)
print("sim s", round(time.time() - t0, 1))
worst = 0.0
for t in range(T):
    e = int(rowe[t, 0])
    if e >= El:
        assert float(y[t].abs().max()) == 0.0, ("pad row not zero", t)
        continue
    want = K.ref_x8_expert(x[t:t + 1], ur[e], uf[e], dr[e], df[e]).float()[0]
    worst = max(worst, float((y[t] - want).norm() / want.norm()))
ref = K.ref_x8_moe_pairs_hs(x, rowe, ur, uf, dr, df, ids, cnt, NS, offs).sum(0).permute(1, 0, 2).reshape(T, H)
print("worst rel vs per-row", worst, "| twin vs sim", float((ref - y).abs().max()))
print("PASS" if worst < 2e-2 else "FAIL")
