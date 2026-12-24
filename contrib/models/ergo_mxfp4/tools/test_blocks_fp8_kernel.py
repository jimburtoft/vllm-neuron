"""mx_moe_blocks_fp8_hs_bf16 (NKI simulator) vs its twin and vs the x8 blocks twin.  python ... H I NB El NS"""
import os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "kernels"))
import mx_expert as K
H, I, NB, El, NS = (int(a) for a in sys.argv[1:6])
g = torch.Generator().manual_seed(0)
uq = torch.randint(0, 256, (El, I, H // 2), generator=g, dtype=torch.uint8)
us = torch.randint(118, 124, (El, I, H // 32), generator=g, dtype=torch.uint8)
dq = torch.randint(0, 256, (El, H, I // 2), generator=g, dtype=torch.uint8)
ds = torch.randint(118, 124, (El, H, I // 32), generator=g, dtype=torch.uint8)
ur, uf = K.repack_x8(uq, us); dr, df = K.repack_x8(dq, ds); w8, f8 = K.repack_down_fp8(dq, ds)
xg = (torch.randn(NB * 128, H, generator=g) * 0.5).to(torch.bfloat16)
# block b runs expert b % El; programs take blocks round-robin (as block_lists)
nprog = 2
EH = (NB + nprog - 1) // nprog
ids = torch.zeros(nprog, EH, dtype=torch.long); blocks = torch.zeros(nprog, EH, dtype=torch.long)
cnt = torch.zeros(nprog, 1, dtype=torch.int32)
for b in range(NB):
    p, i = b % nprog, b // nprog
    ids[p, i], blocks[p, i] = b % El, b
    cnt[p, 0] += 1
offs = K.block_offsets_fp8(ids, blocks, ur, uf, w8, f8, H, NS)
hspec = torch.zeros(NS, 1, dtype=torch.int32)
import ml_dtypes, nki
t0 = time.time()
y = np.asarray(nki.simulate(K.mx_moe_blocks_fp8_hs_bf16[2])(
    xg.float().numpy().astype(ml_dtypes.bfloat16), ur.numpy(), uf.numpy(),
    w8.view(torch.uint8).numpy().view(ml_dtypes.float8_e5m2), f8.numpy(), offs.numpy(), cnt.numpy(), hspec.numpy()))
y = torch.from_numpy(y.astype(np.float32))
print("sim s", round(time.time() - t0, 1))
ref = K.ref_moe_blocks_fp8_hs(xg, ur, uf, w8, f8, ids, blocks, cnt, NS).float()
old = K.ref_x8_moe_blocks_hs(xg, ur, uf, dr, df, ids, blocks, cnt, NS).float()
r1 = float((y - ref).norm() / ref.norm()); r2 = float((ref - old).norm() / old.norm())
print("rel sim vs twin", r1, "| twin vs x8 twin", r2)
print("PASS" if r1 < 1e-2 and r2 < 1e-2 else "FAIL")
