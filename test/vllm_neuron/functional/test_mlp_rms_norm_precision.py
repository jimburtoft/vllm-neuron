# SPDX-License-Identifier: Apache-2.0
"""`NF.mlp`'s fused RMSNorm fallback must accumulate in fp32, not in the input dtype.

`_torch_rms_norm` is the PyTorch fallback used in CPU mode and whenever the NKI
kernel's constraints are not met. Accumulating the variance in bf16 over a wide
hidden size drops the small terms; HuggingFace norms and nkilib's own torch
reference accumulate in fp32, so fp32 accumulation is the reference semantics.
Measured on a 5376-wide norm+MLP component as a three-tensor R-ratio against the
fp32 reference: 1.43 with input-dtype accumulation, 1.00 with fp32 accumulation.

The test is dtype-level and model-independent: it pins the property, not the
component that exposed it.
"""

from __future__ import annotations

import sys

import pytest
import torch

# vllm_neuron/functional/__init__.py re-exports `mlp` as a FUNCTION, which shadows the
# submodule attribute -- `import vllm_neuron.functional.mlp as m` yields the function,
# not the module. Import for the side effect, then fetch the real module object.
import vllm_neuron.functional.mlp  # noqa: F401

_mlp_mod = sys.modules["vllm_neuron.functional.mlp"]
_torch_rms_norm = _mlp_mod._torch_rms_norm


def _fp64_reference(x: torch.Tensor, w: torch.Tensor, eps: float, skip_gamma: bool):
    xd = x.double()
    v = xd.pow(2).mean(dim=-1, keepdim=True)
    y = xd * torch.rsqrt(v + eps)
    if not skip_gamma:
        y = y * w.double()
    return y


def _in_dtype_variance(x: torch.Tensor, w: torch.Tensor, eps: float, skip_gamma: bool):
    """The OLD implementation, kept here as the thing we must beat."""
    v = x.pow(2).mean(dim=-1, keepdim=True)
    y = x * torch.rsqrt(v + eps)
    if not skip_gamma:
        y = y * w
    return y


def _rel(a, b):
    return ((a.double() - b).norm() / b.norm()).item()


@pytest.mark.parametrize("skip_gamma", [False, True])
@pytest.mark.parametrize("hidden", [1024, 5376])
def test_rms_norm_accumulates_in_fp32(hidden: int, skip_gamma: bool) -> None:
    torch.manual_seed(0)
    eps = 1e-6
    x32 = torch.randn(8, hidden)
    w32 = torch.randn(1, hidden) * 0.05 + 1.0
    x = x32.to(torch.bfloat16)
    w = w32.to(torch.bfloat16)

    ref = _fp64_reference(x, w, eps, skip_gamma)
    got = _torch_rms_norm(x, w, eps, skip_gamma)
    old = _in_dtype_variance(x, w, eps, skip_gamma)

    assert got.dtype == x.dtype, "output dtype must follow the input, not leak fp32"

    err_new, err_old = _rel(got, ref), _rel(old, ref)
    assert err_new < err_old, (
        f"fused RMSNorm is no more accurate than in-dtype accumulation "
        f"(new {err_new:.3e} vs old {err_old:.3e}) -- the fp32 accumulation was lost"
    )
    # bf16 round-trip of the OUTPUT is ~4e-3; fp32 accumulation should land at that
    # floor, i.e. the norm itself must stop being a second error source.
    assert err_new < 5e-3, f"rel err vs fp64 is {err_new:.3e}, expected the bf16 floor"


def test_fp32_input_is_unaffected() -> None:
    """An fp32 caller must see no behaviour change from the upcast."""
    torch.manual_seed(0)
    x = torch.randn(8, 1024)
    w = torch.randn(1, 1024) * 0.05 + 1.0
    got = _torch_rms_norm(x, w, 1e-6, False)
    old = _in_dtype_variance(x, w, 1e-6, False)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, old, rtol=0, atol=0)
