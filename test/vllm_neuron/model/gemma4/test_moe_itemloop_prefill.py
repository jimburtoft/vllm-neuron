# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the item tables of the item-loop prefill MoE."""

import pytest
import torch

from vllm_neuron.functional.moe import moe_itemloop_prefill as mip

from .test_moe_expert_once_prefill import _routes

pytestmark = [pytest.mark.fast]


def _case(T, E, K, seed, hot=0, dead=0, pad=0):
    aff = _routes(T, E, K, seed=seed)
    if dead:
        aff[:, :dead] = 0
    if hot:
        aff[:hot] = 0
        aff[:hot, 3] = 0.7
        aff[:hot, 5] = -0.3
    if pad:
        aff[T - pad :] = 0
    return aff


@pytest.mark.parametrize("nc", [1, 2])
@pytest.mark.parametrize(
    "T,E,K,kw",
    [
        (256, 16, 8, {}),
        (256, 16, 8, dict(dead=5, pad=40)),
        (512, 32, 8, dict(hot=300, pad=30)),
        (128, 128, 8, {}),
        (384, 16, 2, dict(hot=380)),
    ],
)
def test_tables_emulate_reference(nc, T, E, K, kw):
    """Running the tables as the kernel does = the routed-expert reference."""
    torch.manual_seed(0)
    H, I = 32, 8
    aff = _case(T, E, K, seed=T + E, **kw)
    x = torch.randn(T, H)
    gu = torch.randn(E, H, 2 * I)
    dn = torch.randn(E, I, H)
    meta, wts, nloop = mip.item_tables(aff, K, nc)
    out = mip.itemloop_emulate(x, meta, wts, nloop, gu, dn)
    ref = mip.moe_itemloop_prefill_ref(x, aff, gu, dn)
    torch.testing.assert_close(out, ref, atol=1e-3, rtol=1e-4)
    if kw.get("pad"):
        assert torch.all(out[T - kw["pad"] :] == 0)


def test_table_counts():
    """Items in expert order, the weight index skips repeated experts per
    lane, the trip counts, and each slot holds a token at most once per item."""
    T, E, K, nc = 512, 32, 8, 2
    aff = _case(T, E, K, seed=3, hot=300, dead=4)
    meta, wts, nloop = mip.item_tables(aff, K, nc)
    NI, NPR, G = mip.table_sizes(T, E, K, nc)
    assert meta.shape == (NPR + 1, 2, G, 128, 2) and meta.dtype == torch.int32
    assert wts.shape == (NPR + 1, 2, G, 128, 1)
    cnt = (aff != 0).sum(0)
    items = int((-(-cnt // 128)).sum())
    trips = -(-items // G)
    assert nloop.tolist() == [[trips // 2, trips % 2]]
    m = meta.reshape(-1, G, 128, 2)
    flat_ld = m[:, :, 0, 1].reshape(-1)  # item order k = trip * G + lane
    for k in range(m.shape[0] * G):
        tok = m.reshape(-1, 128, 2)[k, :, 0]
        real = tok[tok < T]
        assert real.unique().numel() == real.numel()
        if k >= items:
            assert torch.all(tok == T) and int(flat_ld[k]) >= E
    # Expert 3 has 300+ tokens: 3 items, on lanes k % G; repeated experts skip.
    n_load = int((flat_ld < E).sum())
    assert n_load <= items
    total = int((m[..., 0] < T).sum())
    assert total == int(cnt.sum())


def test_too_many_experts_keeps_first_k():
    """A row with more than K nonzero weights keeps its first K experts."""
    T, E, K = 128, 16, 2
    aff = torch.zeros(T, E)
    aff[:, 0:4] = 1.0
    meta, wts, nloop = mip.item_tables(aff, K, 1)
    tok = meta.reshape(-1, 128, 2)[..., 0]
    assert int((tok < T).sum()) == T * K
    trimmed = aff.clone()
    trimmed[:, 2:] = 0
    x = torch.randn(T, 8)
    gu = torch.randn(E, 8, 4)
    dn = torch.randn(E, 2, 8)
    torch.testing.assert_close(
        mip.itemloop_emulate(x, meta, wts, nloop, gu, dn),
        mip.moe_itemloop_prefill_ref(x, trimmed, gu, dn),
        atol=1e-3,
        rtol=1e-4,
    )


def test_fallback_is_reference():
    """Off device the API returns the torch reference (h_valid columns)."""
    T, E, K, H, I = 128, 16, 4, 32, 8
    aff = _case(T, E, K, seed=5)
    x = torch.randn(T, H).bfloat16()
    gu = torch.randn(E, H, 2 * I).bfloat16()
    dn = torch.randn(E, I, H).bfloat16()
    out = mip.moe_itemloop_prefill(x, aff, gu, dn, top_k=K, h_valid=24)
    ref = mip.moe_itemloop_prefill_ref(x, aff, gu, dn)[:, :24]
    torch.testing.assert_close(out, ref)


# ---- Gemma4MoE wiring ----

from unittest.mock import patch  # noqa: E402

import torch.nn.functional as F  # noqa: E402

import vllm_neuron.model.gemma4.model as gemma4_model  # noqa: E402
from vllm_neuron.model.gemma4.model import Gemma4MoE  # noqa: E402

from .test_moe_expert_once_prefill import _cte_ref, _hf_moe, _moe  # noqa: E402


@pytest.mark.parametrize("T", [5, 128, 200])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_gemma4_moe_itemloop_matches_cte_and_hf(monkeypatch, T, dtype):
    """Gemma4MoE prefill: itemloop path = cte path = HF math; padded rows give 0."""
    moe = _moe(dtype)
    g = torch.Generator().manual_seed(4)
    residual = torch.randn(T, moe.hidden_size, generator=g).to(dtype)
    positions = torch.arange(T)
    positions[T - 2 :] = 0
    with patch.object(moe, "_experts_cte", side_effect=lambda h, a: _cte_ref(moe, h, a)) as cte:
        monkeypatch.setattr(gemma4_model, "MOE_PREFILL_IMPL", "cte")
        ref = moe(residual, is_prefill=True, collectives=False, positions=positions)
        assert cte.call_count == 1
        monkeypatch.setattr(gemma4_model, "MOE_PREFILL_IMPL", "itemloop")
        with patch.object(moe, "_experts_itemloop", wraps=moe._experts_itemloop) as il:
            out = moe(residual, is_prefill=True, collectives=False, positions=positions)
            il.assert_called_once()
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
        ("itemloop", 1, True, True),
        ("itemloop", 4096, True, True),
        ("itemloop", 4097, True, False),
        ("itemloop", 16, False, False),
        ("gather", 128, True, False),
        ("cte", 128, True, False),
    ],
)
def test_itemloop_dispatch(monkeypatch, impl, T, is_prefill, expect):
    assert gemma4_model.MOE_ITEMLOOP_MAX_TOKENS == 4096  # default
    monkeypatch.setattr(gemma4_model, "MOE_PREFILL_IMPL", impl)
    assert Gemma4MoE._use_itemloop_prefill(T, is_prefill) is expect


@torch.no_grad()
def test_itemloop_above_max_falls_back_to_cte(monkeypatch):
    moe = _moe(torch.float32)
    residual = torch.randn(130, moe.hidden_size)
    monkeypatch.setattr(gemma4_model, "MOE_PREFILL_IMPL", "itemloop")
    monkeypatch.setattr(gemma4_model, "MOE_ITEMLOOP_MAX_TOKENS", 128)
    with patch.object(moe, "_experts_cte", side_effect=lambda h, a: _cte_ref(moe, h, a)) as cte, patch.object(
        moe, "_experts_itemloop"
    ) as il:
        moe(residual, is_prefill=True, collectives=False)
    assert cte.call_count == 1 and il.call_count == 0


@torch.no_grad()
def test_itemloop_kernel_call_args(monkeypatch):
    """The kernel gets the tables, h_valid and out_bf16; at LNC2 the wrapper
    returns the first output (the sum of the core partials)."""
    seen = {}
    T, E, H, I, K = 256, 16, 512, 8, 8

    class FakeKernel:
        def __getitem__(self, nc):
            def call(x, meta, wts, nloop, gu, dn, **kw):
                seen.update(kw, nc=nc, shapes=(meta.shape, wts.shape, nloop.shape))
                return torch.ones(T, kw["h_valid"]), torch.zeros(1), torch.zeros(1)

            return call

    monkeypatch.setattr(mip, "_wrapped", FakeKernel())
    monkeypatch.setattr(mip, "can_use_moe_itemloop_prefill", lambda x, gu, ob=False: True)
    monkeypatch.setattr(mip, "get_logical_nc_config", lambda: 2)
    aff = _case(T, E, K, seed=5)
    y = mip.moe_itemloop_prefill(
        torch.zeros(T, H).bfloat16(), aff, torch.zeros(E, H, 2 * I).bfloat16(),
        torch.zeros(E, I, H).bfloat16(), top_k=K, h_valid=448,
    )
    _, NPR, G = mip.table_sizes(T, E, K, 2)
    assert seen["nc"] == 2 and seen["h_valid"] == 448 and seen["out_bf16"] is False
    assert seen["activation"] == "gelu_tanh"
    assert seen["shapes"] == ((NPR + 1, 2, G, 128, 2), (NPR + 1, 2, G, 128, 1), (1, 2))
    assert y.shape == (T, 448) and torch.all(y == 1)


def test_sbuf_plan_rank_shape():
    from vllm_neuron.functional.moe.moe_itemloop_prefill_kernel import sbuf_plan

    assert sbuf_plan(3072, 176, False, 2816) == 117504
    assert sbuf_plan(3072, 176, True, 2816) == 100608
