# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the Gemma4 MoE block that runs on the NKI expert kernels."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F

from vllm_neuron.model.gemma4.factory import Gemma4ForConditionalGeneration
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


@pytest.mark.parametrize(
    "intermediate, world_size, padded_i, hidden, padded_h",
    [(22, 2, 16, 16, 24), (24, 4, 6, 8, 8), (16, 1, 16, 8, 16)],
    ids=["pad-both", "no-pad", "tp1-pad-h"],
)
def test_expert_loaders_reproduce_hf_expert(
    intermediate, world_size, padded_i, hidden, padded_h
):
    torch.manual_seed(0)
    E = 3
    gate_up = torch.randn(E, 2 * intermediate, hidden)
    down = torch.randn(E, hidden, intermediate)
    x = torch.randn(5, hidden)
    shard = intermediate // world_size
    gu_loader = _expert_gate_up_loader(
        intermediate, shard, world_size, padded_i, padded_h
    )
    dn_loader = _expert_down_loader(shard, world_size, padded_i, padded_h)
    x_pad = F.pad(x, (0, padded_h - hidden))

    for e in range(E):
        out = torch.zeros(5, padded_h)
        for rank in range(world_size):
            w = gu_loader.transform([gate_up], rank)
            d = dn_loader.transform([down], rank)
            assert w.shape == (E, padded_h, 2, padded_i)
            assert d.shape == (E, padded_i, padded_h)
            g = x_pad @ w[e, :, 0, :]
            u = x_pad @ w[e, :, 1, :]
            out += (F.gelu(g, approximate="tanh") * u) @ d[e]
        torch.testing.assert_close(
            out[:, :hidden], _hf_expert(x, gate_up[e], down[e]), atol=1e-4, rtol=1e-4
        )
        assert torch.all(out[:, hidden:] == 0)


def _router(E=16, K=4, H=8, seed=0):
    torch.manual_seed(seed)
    return SimpleNamespace(
        eps=1e-6,
        hidden_size=H,
        num_experts=E,
        top_k=K,
        router_scale=torch.rand(H) + 0.5,
        router_proj_weight=torch.randn(E, H),
        per_expert_scale=torch.rand(E) + 0.5,
    )


def _hf_route(r, x):
    """HF ``Gemma4TextRouter``: softmax, top-k, renormalize, per-expert scale."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + r.eps)
    xf = xf * r.router_scale * r.hidden_size**-0.5
    probs = torch.softmax(F.linear(xf, r.router_proj_weight), dim=-1)
    w, idx = torch.topk(probs, r.top_k, dim=-1)
    w = w / w.sum(-1, keepdim=True) * r.per_expert_scale[idx]
    return torch.zeros_like(probs).scatter(-1, idx, w), idx


def test_route_matches_hf_router():
    r = _router()
    x = torch.randn(7, r.hidden_size)
    affinities, index = Gemma4MoE.route(r, x)
    ref_aff, ref_idx = _hf_route(r, x)
    assert index.dtype == torch.int32 and index.shape == (7, r.top_k)
    assert torch.equal(index.long(), ref_idx)
    torch.testing.assert_close(affinities, ref_aff)


def test_route_keeps_indices_in_range_for_nan_rows():
    """Warmup garbage can be NaN; the indices drive the kernel's weight DMA."""
    r = _router()
    x = torch.full((2, r.hidden_size), float("nan"))
    _, index = Gemma4MoE.route(r, x)
    assert torch.all((index >= 0) & (index < r.num_experts))


DENSE = "vllm_neuron.model.gemma4.model.Gemma4ForCausalLM.from_configs"
TORCH_MOE = "vllm_neuron.model.gemma4_moe.model.Gemma4ForCausalLM.from_configs"


@pytest.mark.parametrize(
    "impl, expect_kernel",
    [(None, False), ("torch", False), ("kernel", True)],
    ids=["default", "torch", "kernel"],
)
def test_moe_impl_env_selects_decoder(monkeypatch, impl, expect_kernel):
    if impl is None:
        monkeypatch.delenv("VLLM_NEURON_GEMMA4_MOE_IMPL", raising=False)
    else:
        monkeypatch.setenv("VLLM_NEURON_GEMMA4_MOE_IMPL", impl)
    hf_config = SimpleNamespace(text_config=SimpleNamespace(enable_moe_block=True))
    neuron_config = MagicMock()
    with patch(DENSE) as dense, patch(TORCH_MOE) as torch_moe:
        Gemma4ForConditionalGeneration.from_configs(hf_config, neuron_config)
    chosen, other = (dense, torch_moe) if expect_kernel else (torch_moe, dense)
    chosen.assert_called_once_with(hf_config, neuron_config)
    other.assert_not_called()


def test_config_reads_moe_fields():
    from vllm_neuron.model.gemma4.config import Gemma4Config

    cfg = Gemma4Config.from_configs(
        {
            "text_config": {
                "enable_moe_block": True,
                "num_experts": 128,
                "top_k_experts": 8,
                "moe_intermediate_size": 704,
                "hidden_size": 2816,
            }
        }
    )
    assert (cfg.enable_moe_block, cfg.num_experts, cfg.top_k_experts) == (True, 128, 8)
    assert cfg.moe_intermediate_size == 704
    assert Gemma4Config().enable_moe_block is False
