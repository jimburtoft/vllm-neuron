# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the expert-once prefill path of the Gemma4 MoE block."""

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F

import vllm_neuron.model.gemma4.model as gemma4_model
from vllm_neuron.functional.moe import moe_expert_once_prefill as meo
from vllm_neuron.functional.moe.moe_dedup_decode import moe_dedup_decode
from vllm_neuron.model.gemma4.config import Gemma4Config
from vllm_neuron.model.gemma4.model import (
    Gemma4MoE,
    _expert_down_loader,
    _expert_gate_up_loader,
)

pytestmark = [pytest.mark.fast]


def _hf_expert(x, gate_up, down):
    """One HF ``Gemma4TextExperts`` expert: gate/up rows, gelu_tanh, down."""
    gate, up = F.linear(x, gate_up).chunk(2, dim=-1)
    return F.linear(F.gelu(gate, approximate="tanh") * up, down)


def _routes(T, E, K, seed, signed=True):
    g = torch.Generator().manual_seed(seed)
    idx = torch.rand(T, E, generator=g).topk(K, dim=-1).indices
    w = torch.rand(T, K, generator=g) + 0.1
    if signed:
        w = w * torch.where(torch.rand(T, K, generator=g) < 0.3, -1.0, 1.0)
    return torch.zeros(T, E).scatter(1, idx, w)


@pytest.mark.parametrize("world_size", [1, 4])
def test_once_reference_matches_hf_experts(world_size):
    """Loader layout viewed as [E, H_pad, 2 * I_r] + gelu_tanh = HF experts."""
    torch.manual_seed(0)
    E, K, T, H, H_p, intermediate = 8, 3, 7, 24, 32, 32
    shard = intermediate // world_size
    gate_up = torch.randn(E, 2 * intermediate, H)
    down = torch.randn(E, H, intermediate)
    x = torch.randn(T, H)
    aff = _routes(T, E, K, seed=1)
    aff[:, 5] = 0  # an expert with no tokens
    gu_loader = _expert_gate_up_loader(intermediate, shard, world_size, shard, H_p)
    dn_loader = _expert_down_loader(shard, world_size, shard, H_p)
    x_pad = F.pad(x, (0, H_p - H))
    out = torch.zeros(T, H_p)
    for rank in range(world_size):
        w = gu_loader.transform([gate_up], rank)
        d = dn_loader.transform([down], rank)
        out += meo.moe_expert_once_prefill(x_pad, aff, w.view(E, H_p, 2 * shard), d)
    ref = torch.zeros(T, H)
    for e in range(E):
        ref += aff[:, e : e + 1] * _hf_expert(x, gate_up[e], down[e])
    torch.testing.assert_close(out[:, :H], ref, atol=1e-3, rtol=1e-4)
    assert torch.all(out[:, H:] == 0)


def test_once_reference_equals_dedup_reference():
    """Dense over all experts = sum over the routed experts (signed weights)."""
    torch.manual_seed(1)
    E, I, H, T = 10, 8, 16, 9
    x = torch.randn(T, H)
    aff = _routes(T, E, 4, seed=2)
    gu = torch.randn(E, H, 2 * I)
    dn = torch.randn(E, I, H)
    for act in ("gelu_tanh", "silu"):
        torch.testing.assert_close(
            meo.moe_expert_once_prefill(x, aff, gu, dn, activation=act),
            moe_dedup_decode(x, aff, gu, dn, top_k=4, activation=act, signed_aff=True),
            atol=1e-4,
            rtol=1e-5,
        )


def _moe(dtype, E=16, K=8, H=24, intermediate=8):
    cfg = Gemma4Config(
        hidden_size=H,
        num_experts=E,
        top_k_experts=K,
        moe_intermediate_size=intermediate,
        torch_dtype=dtype,
    )
    tp = MagicMock()
    tp.world_size = 1
    with patch.object(gemma4_model, "get_tp_group", return_value=tp), patch.object(
        gemma4_model, "MOE_PREFILL_IMPL", "tkg"
    ):
        moe = Gemma4MoE(cfg)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for p in moe.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.5)
        moe.per_expert_scale.copy_(torch.randn(E, generator=g))  # signed
        moe.gate_up_proj_weight[:, H:] = 0
        moe.down_proj_weight[:, :, H:] = 0
    return moe


def _hf_moe(moe, residual):
    """HF math for the whole block: route, norm, every routed expert."""
    aff, _ = moe.route(residual)
    hidden = moe.norm(residual).float()
    hidden = F.pad(hidden, (0, moe.padded_hidden_size - moe.hidden_size))
    E, H_p, _, I_r = moe.gate_up_proj_weight.shape
    gu = moe.gate_up_proj_weight.float()
    dn = moe.down_proj_weight.float()
    out = torch.zeros(residual.shape[0], H_p)
    for e in range(E):
        g = F.gelu(hidden @ gu[e, :, 0, :], approximate="tanh")
        out += aff[:, e : e + 1] * ((g * (hidden @ gu[e, :, 1, :])) @ dn[e])
    return out[:, : moe.hidden_size]


def _cte_ref(moe, hidden, affinities):
    """Stand-in for NF.moe_cte on CPU: the routed experts only (nkilib's
    moe_cte computes sum over the selected experts of aff * expert(x))."""
    E, H_p, _, I_r = moe.gate_up_proj_weight.shape
    return moe_dedup_decode(
        hidden,
        affinities,
        moe.gate_up_proj_weight.view(E, H_p, 2 * I_r),
        moe.down_proj_weight,
        top_k=moe.top_k,
        activation="gelu_tanh",
        signed_aff=True,
    ).to(hidden.dtype)


@pytest.mark.parametrize("T", [5, 128, 200])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_gemma4_moe_once_matches_cte_and_hf(monkeypatch, T, dtype):
    """Gemma4MoE prefill: once path = cte path = HF math; padded rows give 0."""
    moe = _moe(dtype)
    g = torch.Generator().manual_seed(4)
    residual = torch.randn(T, moe.hidden_size, generator=g).to(dtype)
    positions = torch.arange(T)
    positions[T - 2 :] = 0  # two padded rows after the last real token
    monkeypatch.setattr(gemma4_model, "MOE_ONCE_MAX_TOKENS", 512)

    with patch.object(moe, "_experts_cte", side_effect=lambda h, a: _cte_ref(moe, h, a)) as cte:
        monkeypatch.setattr(gemma4_model, "MOE_PREFILL_IMPL", "cte")
        ref = moe(residual, is_prefill=True, collectives=False, positions=positions)
        assert cte.call_count == 1
        monkeypatch.setattr(gemma4_model, "MOE_PREFILL_IMPL", "once")
        with patch.object(moe, "_experts_once", wraps=moe._experts_once) as once:
            out = moe(residual, is_prefill=True, collectives=False, positions=positions)
            once.assert_called_once()
        assert cte.call_count == 1  # once did not call moe_cte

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
        ("once", 1, True, True),
        ("once", 512, True, True),
        ("once", 513, True, False),
        ("once", 16, False, False),
        ("cte", 128, True, False),
        ("tkg", 128, True, False),
    ],
)
def test_once_dispatch(monkeypatch, impl, T, is_prefill, expect):
    assert gemma4_model.MOE_ONCE_MAX_TOKENS == 256  # default
    monkeypatch.setattr(gemma4_model, "MOE_PREFILL_IMPL", impl)
    monkeypatch.setattr(gemma4_model, "MOE_ONCE_MAX_TOKENS", 512)
    assert Gemma4MoE._use_once_prefill(T, is_prefill) is expect


@torch.no_grad()
def test_once_above_max_falls_back_to_cte(monkeypatch):
    moe = _moe(torch.float32)
    residual = torch.randn(130, moe.hidden_size)
    monkeypatch.setattr(gemma4_model, "MOE_PREFILL_IMPL", "once")
    monkeypatch.setattr(gemma4_model, "MOE_ONCE_MAX_TOKENS", 128)
    with patch.object(moe, "_experts_cte", side_effect=lambda h, a: _cte_ref(moe, h, a)) as cte, patch.object(
        moe, "_experts_once"
    ) as once:
        moe(residual, is_prefill=True, collectives=False)
    assert cte.call_count == 1 and once.call_count == 0


def test_kernel_sbuf_plan_at_rank_shape():
    """The Gemma4 TP4 rank shape fits the kernel up to 1024 tokens at LNC=2."""
    kmod = pytest.importorskip(
        "vllm_neuron.functional.moe.moe_expert_once_prefill_kernel"
    )
    for T, split in ((128, "experts"), (256, "experts"), (512, "tokens"), (1024, "tokens")):
        sp, nb, fixed, buf = kmod.sbuf_plan(T, 3072, 128, 176, 2)
        assert sp == split and nb >= 2
        assert fixed + nb * buf <= kmod._SBUF_BUDGET_BYTES
    with pytest.raises(AssertionError):
        kmod.sbuf_plan(2048, 3072, 128, 176, 2)
