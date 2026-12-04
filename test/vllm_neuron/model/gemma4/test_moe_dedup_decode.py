# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the unique-expert decode path of the Gemma4 MoE block."""

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F
from nkilib.core.moe.moe_tkg.moe_tkg_torch import moe_tkg_torch_ref

import vllm_neuron.model.gemma4.model as gemma4_model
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


def _routes(T, E, K, seed, signed=False):
    """Dense ``[T, E]`` affinities with K distinct experts per row."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.rand(T, E, generator=g).topk(K, dim=-1).indices
    w = torch.rand(T, K, generator=g) + 0.1
    if signed:
        w = w * torch.where(torch.rand(T, K, generator=g) < 0.3, -1.0, 1.0)
    return torch.zeros(T, E).scatter(1, idx, w)


@pytest.mark.parametrize("world_size", [1, 4])
@pytest.mark.parametrize("signed", [False, True])
def test_dedup_reference_matches_hf_experts(world_size, signed):
    """Loader layout viewed as [E, H_pad, 2 * I_r] + gelu_tanh = HF experts."""
    torch.manual_seed(0)
    E, K, T, H, H_p, intermediate = 8, 3, 5, 24, 32, 32
    shard = intermediate // world_size
    gate_up = torch.randn(E, 2 * intermediate, H)
    down = torch.randn(E, H, intermediate)
    x = torch.randn(T, H)
    aff = _routes(T, E, K, seed=1, signed=signed)
    gu_loader = _expert_gate_up_loader(intermediate, shard, world_size, shard, H_p)
    dn_loader = _expert_down_loader(shard, world_size, shard, H_p)
    x_pad = F.pad(x, (0, H_p - H))

    out = torch.zeros(T, H_p)
    for rank in range(world_size):
        w = gu_loader.transform([gate_up], rank)  # [E, H_p, 2, I_r]
        d = dn_loader.transform([down], rank)  # [E, I_r, H_p]
        out += moe_dedup_decode(
            x_pad,
            aff,
            w.view(E, H_p, 2 * shard),
            d,
            top_k=K,
            activation="gelu_tanh",
            signed_aff=signed,
        )
    ref = torch.zeros(T, H)
    for e in range(E):
        ref += aff[:, e : e + 1] * _hf_expert(x, gate_up[e], down[e])
    torch.testing.assert_close(out[:, :H], ref, atol=1e-3, rtol=1e-4)
    assert torch.all(out[:, H:] == 0)


def test_dedup_reference_silu_default_unchanged():
    torch.manual_seed(0)
    E, I, H, T = 6, 8, 16, 4
    x = torch.randn(T, H)
    aff = _routes(T, E, 2, seed=2)
    gu = torch.randn(E, H, 2 * I)
    dn = torch.randn(E, I, H)
    ref = torch.zeros(T, H)
    for e in range(E):
        h = x @ gu[e]
        ref += (F.silu(h[:, :I]) * h[:, I:] * aff[:, e : e + 1]) @ dn[e]
    torch.testing.assert_close(moe_dedup_decode(x, aff, gu, dn, top_k=2), ref)


def test_unsigned_presence_drops_negative_weights():
    """Without signed_aff, a negative-only expert is skipped (the reason the
    Gemma4 path sets signed_aff)."""
    E, I, H = 2, 4, 8
    x = torch.ones(1, H)
    aff = torch.tensor([[0.0, -1.0]])
    gu = torch.ones(E, H, 2 * I)
    dn = torch.ones(E, I, H)
    assert torch.all(moe_dedup_decode(x, aff, gu, dn, top_k=1) == 0)
    assert torch.all(
        moe_dedup_decode(x, aff, gu, dn, top_k=1, signed_aff=True) != 0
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


def _tkg_ref(**kw):
    """nkilib's moe_tkg torch reference. It goes through numpy, so the bf16
    tensors are given as fp32 copies and the output is cast back."""
    dtype = kw["hidden_input"].dtype
    out = moe_tkg_torch_ref(
        hidden_input=kw["hidden_input"].float(),
        expert_gate_up_weights=kw["expert_gate_up_weights"].float(),
        expert_down_weights=kw["expert_down_weights"].float(),
        expert_affinities=kw["expert_affinities"],
        expert_index=kw["expert_index"],
        is_all_expert=kw["is_all_expert"],
        rank_id=kw["rank_id"],
        expert_affinities_scaling_mode=kw["expert_affinities_scaling_mode"],
        activation_fn=kw["activation_fn"],
    )
    return out["out"].to(dtype)


@pytest.mark.parametrize("T", [2, 16])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_gemma4_moe_dedup_matches_tkg(monkeypatch, T, dtype):
    """Gemma4MoE decode: dedup path = tkg path (nkilib torch reference)."""
    moe = _moe(dtype)
    residual = torch.randn(T, moe.hidden_size, generator=torch.Generator().manual_seed(4)).to(dtype)
    calls = []

    def fake_tkg(**kw):
        calls.append(kw["is_all_expert"])
        return _tkg_ref(**kw)

    with patch.object(gemma4_model.NF, "moe_tkg", side_effect=fake_tkg):
        monkeypatch.setattr(gemma4_model, "MOE_DECODE_IMPL", "tkg")
        ref = moe(residual, is_prefill=False, collectives=False)
        assert calls == [T * moe.top_k >= moe.num_experts]
        monkeypatch.setattr(gemma4_model, "MOE_DECODE_IMPL", "dedup")
        with patch.object(
            moe, "_experts_dedup", wraps=moe._experts_dedup
        ) as dedup:
            out = moe(residual, is_prefill=False, collectives=False)
            dedup.assert_called_once()
        assert len(calls) == 1  # dedup did not call moe_tkg

    assert out.dtype == ref.dtype and out.shape == ref.shape
    tol = 1e-4 if dtype == torch.float32 else 3e-2
    torch.testing.assert_close(out.float(), ref.float(), atol=tol, rtol=tol)
    cos = F.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0)
    assert cos > 0.9999


@pytest.mark.parametrize(
    "impl, T, is_prefill, expect",
    [
        ("dedup", 1, False, False),
        ("dedup", 2, False, True),
        ("dedup", 16, False, True),
        ("dedup", 128, False, True),
        ("dedup", 129, False, False),
        ("dedup", 16, True, False),
        ("tkg", 16, False, False),
    ],
)
def test_dedup_dispatch(monkeypatch, impl, T, is_prefill, expect):
    monkeypatch.setattr(gemma4_model, "MOE_DECODE_IMPL", impl)
    assert Gemma4MoE._use_dedup_decode(T, is_prefill) is expect


@pytest.mark.parametrize("kmajor", [False, True])
@pytest.mark.parametrize("slots, unroll", [(None, 0), (48, 0), (32, 2)])
def test_dedup_static_slots_kwargs(monkeypatch, slots, unroll, kmajor):
    """VLLM_NEURON_GEMMA4_MOE_DEDUP_SLOTS: the kernel gets static_slots and
    tail_unroll only when it is set, so the default call does not change.
    VLLM_NEURON_GEMMA4_MOE_DEDUP_KMAJOR: the same for k_major."""
    import vllm_neuron.functional.moe.moe_dedup_decode as mdd

    seen = {}

    class FakeKernel:
        def __getitem__(self, nc):
            def call(*args, **kw):
                seen.update(kw)
                return torch.zeros(args[0].shape[0], args[3].shape[2])

            return call

    monkeypatch.setattr(mdd, "_wrapped", FakeKernel())
    monkeypatch.setattr(mdd, "can_use_moe_dedup_decode", lambda x, gu: True)
    monkeypatch.setattr(gemma4_model, "MOE_DEDUP_STATIC_SLOTS", slots)
    monkeypatch.setattr(gemma4_model, "MOE_DEDUP_TAIL_UNROLL", unroll)
    monkeypatch.setattr(gemma4_model, "MOE_DEDUP_KMAJOR", kmajor)
    moe = _moe(torch.bfloat16)
    E = moe.num_experts
    hidden = torch.randn(4, moe.gate_up_proj_weight.shape[1]).to(torch.bfloat16)
    moe._experts_dedup(hidden, _routes(4, E, moe.top_k, 0, signed=True))
    if slots is None:
        assert "static_slots" not in seen and "tail_unroll" not in seen
    else:
        assert seen["static_slots"] == slots and seen["tail_unroll"] == unroll
    if kmajor:
        assert seen["k_major"] is True
    else:
        assert "k_major" not in seen
    assert seen["activation"] == "gelu_tanh" and seen["signed_aff"] is True
