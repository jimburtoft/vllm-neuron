# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the gathered expert-once prefill path of the Gemma4 MoE block."""

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

import vllm_neuron.model.gemma4.model as gemma4_model
from vllm_neuron.functional.moe import moe_gather_prefill as mgp
from vllm_neuron.model.gemma4.model import Gemma4MoE

from .test_moe_expert_once_prefill import _cte_ref, _hf_moe, _moe, _routes

pytestmark = [pytest.mark.fast]


def _expanded_ref(x, aff, gu, dn, K, S):
    """What the kernel writes: Yexp[t * K + r] = expert r of token t, using
    only the tables of gather_tables (checks the tables, not the kernel)."""
    T, E = aff.shape
    TP = T + 16
    maskT, meta, ovm, used = mgp.gather_tables(aff, K, S)
    assert maskT.shape == (E, T) and meta.shape == (E * TP, 2)
    I = dn.shape[1]
    y = torch.zeros(T * K + 1, dn.shape[2])
    for e in range(E):
        toks = torch.nonzero(maskT[e]).flatten()
        if toks.numel() == 0:
            continue
        w = meta[e * TP + toks, 0]
        rows = meta[e * TP + toks, 1].long()
        gu_ = x[toks].float() @ gu[e].float()
        h = mgp.gelu_tanh(gu_[:, :I]) * gu_[:, I:]
        y[rows] = (h @ dn[e].float()) * w.unsqueeze(1)
    return y[: T * K], used, ovm


@pytest.mark.parametrize("S", [0, 1, 2])
def test_tables_and_reduce_equal_reference(S):
    """The expanded rows of gather_tables + reduce_expanded = the routed-expert
    reference, with signed weights, an empty expert and padded rows."""
    torch.manual_seed(0)
    T, E, K, H, I = 256, 16, 8, 32, 8
    x = torch.randn(T, H)
    aff = _routes(T, E, K, seed=1)
    aff[:, 3] = 0  # an expert with no tokens
    aff[200:] = 0  # padded rows
    gu = torch.randn(E, H, 2 * I)
    dn = torch.randn(E, I, H)
    yexp, used, ovm = _expanded_ref(x, aff, gu, dn, K, S)
    out = mgp.reduce_expanded(yexp, used)
    ref = mgp.moe_gather_prefill_ref(x, aff, gu, dn)
    torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-4)
    assert torch.all(out[200:] == 0)
    # Overflow tiles: an expert with n tokens has max(0, ceil(n / 128) - S).
    cnt = (aff != 0).sum(0)
    want = (torch.clamp(-(-cnt // 128) - S, min=0)).sum() if S < T // 128 else 0
    assert int(ovm.sum()) == int(want)


def test_tables_unique_rows_and_skew():
    """Each output row is used at most once; one expert with 300 tokens."""
    T, E, K = 512, 32, 8
    aff = _routes(T, E, K, seed=2)
    aff[:300, 5] = 0.5  # 300 tokens on expert 5 (some rows now have K + 1)
    _, meta, ovm, used = mgp.gather_tables(aff, K, 1)
    rows = meta[:, 1]
    real = rows[rows < T * K]
    assert real.unique().numel() == real.numel()
    assert used.sum() == real.numel()
    assert int(ovm[5].sum()) == 2  # tiles 1 and 2 of expert 5 overflow
    tab = mgp.overflow_table(T, E, 1, 2)
    LQ = E // 2 * 3
    assert tab.shape == (2 * (LQ + 1), 2)
    assert tab[0].tolist() == [0, 128] and tab[3].tolist() == [2, 2 * (T + 1) + 128]
    # The no-op item of each core, and core 1's first item.
    assert tab[LQ].tolist() == [E, E * (T + 1)] and tab[2 * LQ + 1].tolist() == [E, E * (T + 1)]
    assert tab[LQ + 1].tolist() == [1, (T + 1) + 128]
    # Both cores loop the larger count (core p has the experts e % 2 == p).
    per_core = [int(ovm[0::2].sum()), int(ovm[1::2].sum())]
    assert mgp.overflow_count(ovm, 2).tolist() == [[max(per_core)]]
    assert mgp.overflow_count(ovm, 1).tolist() == [[int(ovm.sum())]]


def test_reference_matches_once_reference():
    """Routed-only reference = the dense once reference (signed weights)."""
    from vllm_neuron.functional.moe.moe_expert_once_prefill import (
        moe_expert_once_prefill_ref,
    )

    torch.manual_seed(3)
    x = torch.randn(40, 16)
    aff = _routes(40, 12, 4, seed=4)
    gu = torch.randn(12, 16, 16)
    dn = torch.randn(12, 8, 16)
    for act in ("gelu_tanh", "silu"):
        torch.testing.assert_close(
            mgp.moe_gather_prefill_ref(x, aff, gu, dn, act),
            moe_expert_once_prefill_ref(x, aff, gu, dn, act),
            atol=1e-4,
            rtol=1e-5,
        )


@pytest.mark.parametrize("T", [5, 128, 200])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_gemma4_moe_gather_matches_cte_and_hf(monkeypatch, T, dtype):
    """Gemma4MoE prefill: gather path = cte path = HF math; padded rows give 0."""
    moe = _moe(dtype)
    g = torch.Generator().manual_seed(4)
    residual = torch.randn(T, moe.hidden_size, generator=g).to(dtype)
    positions = torch.arange(T)
    positions[T - 2 :] = 0
    with patch.object(moe, "_experts_cte", side_effect=lambda h, a: _cte_ref(moe, h, a)) as cte:
        monkeypatch.setattr(gemma4_model, "MOE_PREFILL_IMPL", "cte")
        ref = moe(residual, is_prefill=True, collectives=False, positions=positions)
        assert cte.call_count == 1
        monkeypatch.setattr(gemma4_model, "MOE_PREFILL_IMPL", "gather")
        with patch.object(moe, "_experts_gather", wraps=moe._experts_gather) as gat:
            out = moe(residual, is_prefill=True, collectives=False, positions=positions)
            gat.assert_called_once()
        assert cte.call_count == 1
    assert out.dtype == ref.dtype and out.shape == ref.shape == (T, moe.hidden_size)
    tol = 1e-4 if dtype == torch.float32 else 3e-2
    torch.testing.assert_close(out.float(), ref.float(), atol=tol, rtol=tol)
    assert torch.all(out[T - 2 :] == 0)
    real = residual.clone()
    real[T - 2 :] = 0
    hf = _hf_moe(moe, real)
    hf[T - 2 :] = 0
    cos = F.cosine_similarity(out.float().flatten(), hf.flatten(), dim=0)
    assert cos > (0.99999 if dtype == torch.float32 else 0.999)


@pytest.mark.parametrize(
    "impl, T, is_prefill, expect",
    [
        ("gather", 1, True, True),
        ("gather", 4096, True, True),
        ("gather", 4097, True, False),
        ("gather", 16, False, False),
        ("once", 128, True, False),
        ("cte", 128, True, False),
    ],
)
def test_gather_dispatch(monkeypatch, impl, T, is_prefill, expect):
    assert gemma4_model.MOE_GATHER_MAX_TOKENS == 4096  # default
    monkeypatch.setattr(gemma4_model, "MOE_PREFILL_IMPL", impl)
    assert Gemma4MoE._use_gather_prefill(T, is_prefill) is expect


@torch.no_grad()
def test_gather_above_max_falls_back_to_cte(monkeypatch):
    moe = _moe(torch.float32)
    residual = torch.randn(130, moe.hidden_size)
    monkeypatch.setattr(gemma4_model, "MOE_PREFILL_IMPL", "gather")
    monkeypatch.setattr(gemma4_model, "MOE_GATHER_MAX_TOKENS", 128)
    with patch.object(moe, "_experts_cte", side_effect=lambda h, a: _cte_ref(moe, h, a)) as cte, patch.object(
        moe, "_experts_gather"
    ) as gat:
        moe(residual, is_prefill=True, collectives=False)
    assert cte.call_count == 1 and gat.call_count == 0


@torch.no_grad()
def test_gather_kernel_call_args(monkeypatch):
    """The kernel gets the tables, top_k, static_tiles and out_bf16; the
    wrapper sums its expanded output over the used slots."""
    seen = {}
    T, E, H, I, K = 256, 16, 512, 8, 8

    class FakeKernel:
        def __getitem__(self, nc):
            def call(x, maskT, meta, ovm, ovtab, novf, gu, dn, **kw):
                seen.update(kw, nc=nc, shapes=(maskT.shape, meta.shape, ovm.shape, ovtab.shape, novf.shape))
                return torch.ones(T * K, H)

            return call

    monkeypatch.setattr(mgp, "_wrapped", FakeKernel())
    monkeypatch.setattr(mgp, "can_use_moe_gather_prefill", lambda x, gu, k: True)
    monkeypatch.setattr(mgp, "get_logical_nc_config", lambda: 2)
    aff = _routes(T, E, K, seed=5)
    aff[250:] = 0
    y = mgp.moe_gather_prefill(
        torch.zeros(T, H).bfloat16(), aff, torch.zeros(E, H, 2 * I).bfloat16(),
        torch.zeros(E, I, H).bfloat16(), top_k=K,
    )
    S = mgp.static_tiles_for(T, E, K)
    assert seen["top_k"] == K and seen["static_tiles"] == S and seen["out_bf16"] is False
    assert seen["nc"] == 2
    NO = max(T // 128 - S, 1)
    assert seen["shapes"] == ((E, T), (E * (T + 16), 2), (E, NO), (E * NO + 2, 2), (1, 1))
    assert "num_weight_buffers" not in seen
    assert torch.all(y[:250] == K) and torch.all(y[250:] == 0)


def test_gather_kernel_sbuf_plan_at_rank_shape():
    """The Gemma4 TP4 rank shape fits the kernel up to 4096 tokens at LNC=2."""
    kmod = pytest.importorskip("vllm_neuron.functional.moe.moe_gather_prefill_kernel")
    for T in (512, 1024, 2048, 4096):
        S = kmod.default_static_tiles(T, 128, 8)
        assert S == mgp.static_tiles_for(T, 128, 8)
        nb, fixed, buf = kmod.sbuf_plan(T, 3072, 128, 176, 8, False, 2)
        assert nb >= 2 and fixed + nb * buf <= kmod._SBUF_BUDGET_BYTES
    assert [kmod.default_static_tiles(T, 128, 8) for T in (512, 1024, 2048, 4096)] == [1, 1, 2, 3]
