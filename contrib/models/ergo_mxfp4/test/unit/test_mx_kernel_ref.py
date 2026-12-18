# SPDX-License-Identifier: Apache-2.0
"""MX expert record repack and its torch twin against a direct MXFP4 dequant (CPU).

The x8 records apply the per-column 2^offset after the matmul, so fp32 sums round in a different order: allow
bf16 rounding of the output (relative L2 < 1e-3)."""
import os

import torch

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _deq(q, s):
    """Release layout q [N, K/2] (low nibble = even k), s [N, K/32] -> W [N, K] fp32."""
    lut = torch.tensor(E2M1)
    codes = torch.stack([q & 15, q >> 4], -1).reshape(q.shape[0], -1).long()
    v = lut[codes]
    return v * torch.exp2(s.float() - 127).repeat_interleave(32, dim=1)


def test_repack_x8_expert_matches_dequant():
    from ergo_mxfp4_neuron.kernels import mx_expert as K

    g = torch.Generator().manual_seed(0)
    H, I, T = 1024, 1024, 3
    uq = torch.randint(0, 256, (I, H // 2), generator=g, dtype=torch.uint8)
    us = torch.randint(118, 124, (I, H // 32), generator=g, dtype=torch.uint8)
    dq = torch.randint(0, 256, (H, I // 2), generator=g, dtype=torch.uint8)
    ds = torch.randint(118, 124, (H, I // 32), generator=g, dtype=torch.uint8)
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16)
    ur, uf = K.repack_x8(uq, us)
    dr, df = K.repack_x8(dq, ds)
    got = K.ref_x8_expert(x, ur, uf, dr, df).float()
    h = torch.relu(x.float() @ _deq(uq, us).t()) ** 2
    want = (h.to(torch.bfloat16).float() @ _deq(dq, ds).t()).to(torch.bfloat16).float()
    rel = float((got - want).norm() / want.norm())
    assert rel < 1e-3, rel
