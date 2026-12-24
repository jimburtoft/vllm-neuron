"""On-device split of the pair-kernel time into its up and down projections (one logical core, LNC2 programs).

Variants of mx_expert._moe_pairs_impl: full, up only (down skipped), down only (up skipped: h = x[:, :I]).
Run with NEURON_RT_VISIBLE_CORES=0 and NEURON_LOGICAL_NC_CONFIG=2, nothing else on the core.
  python dev_updown_probe.py [n_experts=16] [rows=128]
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "kernels"))
import mx_expert as K  # noqa: E402
import nki  # noqa: E402
import nki.isa as nisa  # noqa: E402
import nki.language as nl  # noqa: E402
import vllm_neuron  # noqa: E402,F401
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki  # noqa: E402
from vllm_neuron.envs import get_compile_backend_name  # noqa: E402

P, NCHUNK = K.P, K.NCHUNK


def _impl(x, rowe, up_rec, up_fac, dn_rec, dn_fac, offs, cnt, n_hsplit, do_up, do_down):
    T, H = x.shape
    E_L = up_rec.shape[0]
    I = up_fac.shape[2]
    EH = offs.shape[1]
    NW = offs.shape[2]
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    nprog = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    Hs = H // n_hsplit
    y = nl.ndarray((nprog, n_hsplit, T, Hs), dtype=nl.float32, buffer=nl.shared_hbm)
    h_all = nl.ndarray((nprog, T * I), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    up_f = up_rec.reshape((1, E_L * up_rec.shape[1] * up_rec.shape[2]))
    dn_f = dn_rec.reshape((1, E_L * dn_rec.shape[1] * dn_rec.shape[2]))
    upfac_f = up_fac.reshape((1, E_L * I))
    dnfac_f = dn_fac.reshape((1, E_L * H))
    y_flat = y.reshape((1, nprog * n_hsplit * T * Hs))
    acc_sb = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(acc_sb, 0.0)
    x_sb = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    xT = nl.ndarray((P, H // 1024, 8, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    K._x_to_passT(xT, x_sb, T, H)
    re_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=re_sb, src=rowe)
    offs_sb = nl.ndarray((1, EH * NW), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=offs_sb, src=offs.reshape((offs.shape[0], EH * NW))[pid:pid + 1, 0:EH * NW])
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=cnt[pid:pid + 1, 0:1])
    n_reg = nisa.register_alloc()
    nisa.register_load(n_reg, cnt_sb)
    h_row = h_all[pid:pid + 1, 0:T * I]
    hs_arg = (Hs, T * Hs)
    msk = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(msk, 1.0)

    def body_e(i):
        o6 = nl.ndarray((1, NW), dtype=nl.int32, buffer=nl.sbuf)
        offs3 = offs_sb.reshape((1, EH, NW))
        nisa.tensor_copy(dst=o6, src=offs3.ap(pattern=[[EH * NW, 1], [1, NW]], offset=0, scalar_offset=i, indirect_dim=1))
        if do_up:
            K._proj_x8_static(h_row, None, xT, up_f, o6[0:1, 0:1], upfac_f, o6[0:1, 1:2], H, I, T, act_relu2=True,
                              row_scale=msk)
        if do_down:
            h_sb = nl.ndarray((T, I), dtype=nl.bfloat16, buffer=nl.sbuf)
            if do_up:
                nisa.dma_copy(dst=h_sb, src=h_row.reshape((T, I)))
            else:
                nisa.tensor_copy(dst=h_sb, src=x_sb[0:T, 0:I])
            hT = nl.ndarray((P, I // 1024, 8, T), dtype=nl.bfloat16, buffer=nl.sbuf)
            K._x_to_passT(hT, h_sb, T, I)
            K._proj_x8_static(None, None, hT, dn_f, o6[0:1, 2:3], dnfac_f, o6[0:1, 3:4], I, H, T, act_relu2=False,
                              out_hs=hs_arg, acc_sb=acc_sb)

    nl.fori_loop(0, n_reg, body_e)
    for c in range(H // NCHUNK):
        col = c * NCHUNK
        o_ = pid * n_hsplit * T * Hs + (col // Hs) * T * Hs + col % Hs
        nisa.dma_copy(dst=y_flat.ap(pattern=[[Hs, T], [1, NCHUNK]], offset=o_), src=acc_sb[0:T, col:col + NCHUNK])
    return y


@nki.jit
def k_full(x, rowe, ur, uf, dr, df, offs, cnt, hspec):
    return _impl(x, rowe, ur, uf, dr, df, offs, cnt, hspec.shape[0], True, True)


@nki.jit
def k_up(x, rowe, ur, uf, dr, df, offs, cnt, hspec):
    return _impl(x, rowe, ur, uf, dr, df, offs, cnt, hspec.shape[0], True, False)


@nki.jit
def k_down(x, rowe, ur, uf, dr, df, offs, cnt, hspec):
    return _impl(x, rowe, ur, uf, dr, df, offs, cnt, hspec.shape[0], False, True)


def main():
    El = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    T = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    H, I, NS = 8192, 1024, 4
    g = torch.Generator().manual_seed(0)
    uq = torch.randint(0, 256, (El, I, H // 2), generator=g, dtype=torch.uint8)
    us = torch.randint(118, 124, (El, I, H // 32), generator=g, dtype=torch.uint8)
    dq = torch.randint(0, 256, (El, H, I // 2), generator=g, dtype=torch.uint8)
    ds = torch.randint(118, 124, (El, H, I // 32), generator=g, dtype=torch.uint8)
    ur, uf = K.repack_x8(uq, us)
    dr, df = K.repack_x8(dq, ds)
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16)
    rowe = torch.randint(0, El, (T, 1), generator=g).float()
    mask = torch.ones(El, dtype=torch.bool)
    ids, cnt = K.split_routed(mask, 2)
    offs = K.pair_offsets(ids, ur, uf, dr, df, H, mask.sum())
    dev = "neuron:0"
    args = [a.to(dev) for a in (x, rowe, ur, uf, dr, df, offs, cnt, torch.zeros(NS, 1, dtype=torch.int32))]
    for name, kern in (("full", k_full), ("up_only", k_up), ("down_only", k_down)):
        def _c(*a, _f=wrap_nki(kern)[2]):
            return _f(*a)
        _c.__name__ = name
        f = torch.compile(_c, backend=get_compile_backend_name(), dynamic=False)
        o = f(*args)
        (o if isinstance(o, torch.Tensor) else o[0]).reshape(-1)[0:1].cpu()
        ts = []
        for _ in range(10):
            t0 = time.time()
            o = f(*args)
            (o if isinstance(o, torch.Tensor) else o[0]).reshape(-1)[0:1].cpu()
            ts.append(time.time() - t0)
        ms = sorted(ts)[5] * 1e3
        print(f"{name}: {ms:.3f} ms/call  ({El} experts, {T} rows, 2 programs) -> {ms * 1e3 / El * 2:.1f} us/expert",
              flush=True)


if __name__ == "__main__":
    main()
