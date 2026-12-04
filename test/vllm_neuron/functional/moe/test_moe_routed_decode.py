# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the routed-row MoE decode wrapper (moe_routed_decode.py).

They check the torch-side pieces that run in the serving graph: the per-expert
row tables, the written-slot mask, the overflow detector, the shape gate, and
the overflow fallback selection. The kernel itself needs a device (or the NKI
simulator) and is covered by the standalone benches.
"""

import numpy as np
import pytest
import torch

import vllm_neuron.functional.moe.moe_routed_decode as rd


def _aff(R, E, K, seed=0, dup=0):
    rng = np.random.default_rng(seed)
    aff = np.zeros((R, E), np.float32)
    for r in range(R):
        idx = rng.choice(E, K, replace=False)
        aff[r, idx] = (rng.random(K) - 0.3) / K + 1e-3  # signed, never exactly 0
    if dup:
        aff[R - dup :] = aff[0]
    return torch.tensor(aff)


def _ref_tables(aff, K, NP, start=0):
    a = aff.numpy()
    R, E = a.shape
    rank = np.cumsum(a != 0, 1) - (a != 0)
    rows = np.full((E, NP), R, np.int32)
    wts = np.zeros((E, NP), np.float32)
    slots = np.full((E, NP), R * K, np.int32)
    for e in range(E):
        rr = np.nonzero(a[:, e])[0][start : start + NP]
        rows[e, : len(rr)] = rr
        wts[e, : len(rr)] = a[rr, e]
        slots[e, : len(rr)] = rr * K + rank[rr, e]
    return rows, wts, slots


@pytest.mark.parametrize("R", [8, 64, 256, 512])
def test_routed_tables_match_reference(R):
    E, K = 128, 8
    aff = _aff(R, E, K, seed=R)
    NP = rd.np_rows(R, E, K)
    rows, wts, slots = rd.routed_tables(aff, K, NP)
    r_ref, w_ref, s_ref = _ref_tables(aff, K, NP)
    assert torch.equal(rows, torch.tensor(r_ref))
    assert torch.allclose(wts, torch.tensor(w_ref))
    assert torch.equal(slots, torch.tensor(s_ref))


def test_routed_tables_second_pass_window():
    R, E, K = 256, 128, 8
    aff = _aff(R, E, K, seed=3, dup=128)  # expert(s) of row 0 get 129 rows
    NP = 32
    rows, wts, slots = rd.routed_tables(aff, K, NP, start=NP)
    r_ref, w_ref, s_ref = _ref_tables(aff, K, NP, start=NP)
    assert torch.equal(rows, torch.tensor(r_ref))
    assert torch.equal(slots, torch.tensor(s_ref))


def test_slot_written_covers_tabled_pairs_only():
    R, E, K = 256, 128, 8
    aff = _aff(R, E, K, seed=5, dup=100)
    NP = 32
    written = rd.slot_written(aff, K, NP)
    _, _, s_ref = _ref_tables(aff, K, NP)
    expect = np.zeros((R, K), bool)
    for s in s_ref.reshape(-1):
        if s < R * K:
            expect[s // K, s % K] = True
    assert torch.equal(written, torch.tensor(expect))


def test_table_overflows_detects_hot_expert():
    R, E, K = 512, 128, 8
    NP = 128
    assert not bool(rd.table_overflows(_aff(R, E, K, seed=7), K, NP))
    # 200 identical real rows: their experts get >= 200 rows > NP
    assert bool(rd.table_overflows(_aff(R, E, K, seed=7, dup=200), K, NP))


def test_np_rows_bounds():
    for R in (8, 128, 256, 512, 1024):
        n = rd.np_rows(R, 128, 8)
        assert 8 <= n <= min(128, R) and n % 8 == 0


def test_gate_requires_even_expert_split(monkeypatch):
    monkeypatch.setattr(rd, "_wrapped", object())
    monkeypatch.setattr(rd, "can_run_kernel", lambda x: True)
    x = torch.zeros(256, 3072, dtype=torch.bfloat16)
    gu = torch.zeros(128, 3072, 352, dtype=torch.bfloat16)
    monkeypatch.setattr(rd, "get_logical_nc_config", lambda: 2)
    assert rd.can_use_moe_routed_decode(x, gu)
    gu_odd = torch.zeros(127, 3072, 352, dtype=torch.bfloat16)
    assert not rd.can_use_moe_routed_decode(x, gu_odd)
    monkeypatch.setattr(rd, "get_logical_nc_config", lambda: 1)
    assert rd.can_use_moe_routed_decode(x, gu_odd)
    assert not rd.can_use_moe_routed_decode(torch.zeros(256, 3000, dtype=torch.bfloat16), gu)


class _FakeKernel:
    """Stands in for wrap_nki(...)[nc]: writes the dense result into every slot."""

    def __init__(self, record):
        self.record = record

    def __getitem__(self, nc):
        self.record.append(nc)

        def call(xp, rows, wts, slots, gate_up, down, eids, K, h_valid, **kw):
            R = xp.shape[0] - 1
            return torch.full((R * K, xp.shape[1]), 1.0, dtype=torch.bfloat16)

        return call


@pytest.mark.parametrize("nc", [1, 2])
def test_wrapper_uses_logical_nc_config(monkeypatch, nc):
    rec = []
    monkeypatch.setattr(rd, "_wrapped", _FakeKernel(rec))
    monkeypatch.setattr(rd, "get_logical_nc_config", lambda: nc)
    R, E, K, H = 64, 128, 8, 512
    aff = _aff(R, E, K, seed=1)
    rd.moe_routed_decode(torch.zeros(R, H), aff, torch.zeros(E, H, 4), torch.zeros(E, 2, H), top_k=K)
    assert rec == [nc]


def test_overflow_fallback_selected_only_on_overflow(monkeypatch):
    monkeypatch.setattr(rd, "_wrapped", _FakeKernel([]))
    monkeypatch.setattr(rd, "get_logical_nc_config", lambda: 2)
    R, E, K, H = 512, 128, 8, 512
    monkeypatch.setattr(rd, "_NP_MIN", 128)
    fb = lambda: torch.full((R, H), -7.0)
    args = (torch.zeros(R, H),)
    kw = dict(gate_up=torch.zeros(E, H, 4), down=torch.zeros(E, 2, H), top_k=K, overflow_passes=0, fallback=fb)
    y_ok = rd.moe_routed_decode(args[0], _aff(R, E, K, seed=9), **kw)
    assert torch.all(y_ok == float(K))  # fake kernel: 1.0 in each of K written slots
    y_hot = rd.moe_routed_decode(args[0], _aff(R, E, K, seed=9, dup=200), **kw)
    assert torch.all(y_hot == -7.0)
