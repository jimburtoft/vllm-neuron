# SPDX-License-Identifier: Apache-2.0
"""Expert-once MoE prefill for one TP rank.

Each expert's weights are read once per call (experts outer, 128-token tiles
inner), and the matmuls are dense over the tokens with a routing-weight mask:

    y = sum_e aff[:, e] * (act(x @ Wg_e) * (x @ Wu_e)) @ Wd_e

act is silu or the tanh approximation of GELU ("gelu_tanh", default).

There is no token gather or scatter and no padding of tokens to blocks, so a
short prompt does not pay the E - 1 mostly empty blocks of the blockwise
kernel. The cost is dense compute over all experts (E / top_k times the routed
FLOPs), which pays off while the call is bound by weight bytes (short prompts).
The NKI kernel is in moe_expert_once_prefill_kernel.py; this module adds the
torch reference that CPU mode and unsupported shapes use.
"""

from __future__ import annotations

import logging

import torch
from torch import Tensor

from vllm_neuron.functional.mlp import gelu_tanh
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

logger = logging.getLogger(__name__)

ACTIVATIONS = ("silu", "gelu_tanh")

_wrapped = None
_sbuf_plan = None
try:
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from .moe_expert_once_prefill_kernel import (
        moe_expert_once_prefill_kernel,
        sbuf_plan as _sbuf_plan,
    )

    _wrapped = wrap_nki(nki.jit()(moe_expert_once_prefill_kernel))
except Exception as e:  # noqa: BLE001
    logger.debug("moe_expert_once_prefill kernel unavailable, torch fallback only: %s", e)


def kernel_fits(T: int, H: int, E: int, I: int, nc: int | None = None) -> bool:
    """Return whether the kernel's SBUF plan fits these shapes."""
    if _sbuf_plan is None:
        return False
    try:
        _sbuf_plan(T, H, E, I, get_logical_nc_config() if nc is None else nc)
    except (AssertionError, ValueError):
        return False
    return True


def can_use_moe_expert_once_prefill(x: Tensor, gate_up: Tensor) -> bool:
    """Return whether the NKI kernel supports these inputs."""
    if _wrapped is None or not can_run_kernel(x):
        return False
    T, H = x.shape
    E, _, I2 = gate_up.shape
    return (
        T % 128 == 0
        and H % 512 == 0
        and gate_up.dtype == torch.bfloat16
        and kernel_fits(T, H, E, I2 // 2)
    )


def moe_expert_once_prefill_ref(
    x: Tensor,
    aff: Tensor,
    gate_up: Tensor,
    down: Tensor,
    activation: str = "gelu_tanh",
) -> Tensor:
    """Torch reference: [T, H] fp32, every expert over every token, weighted."""
    I = down.shape[1]
    y = torch.zeros(x.shape[0], down.shape[2], dtype=torch.float32, device=x.device)
    xf = x.float()
    act = torch.nn.functional.silu if activation == "silu" else gelu_tanh
    for e in range(gate_up.shape[0]):
        gu = xf @ gate_up[e].float()
        h = act(gu[:, :I]) * gu[:, I:]
        y += (h * aff[:, e : e + 1].float()) @ down[e].float()
    return y


def moe_expert_once_prefill(
    x: Tensor,
    aff: Tensor,
    gate_up: Tensor,
    down: Tensor,
    activation: str = "gelu_tanh",
    signed_aff: bool = True,
) -> Tensor:
    """Run the routed experts of a prefill on one TP rank, each expert once.

    Args:
        x: [T, H] bf16, the post-norm tokens (T % 128 == 0 for the kernel).
        aff: [T, E] dense routing weights, 0 off each token's top-k.
        gate_up: [E, H, 2I] bf16, gate in the first I columns.
        down: [E, I, H] bf16.
        activation: The gate activation, "silu" or "gelu_tanh".
        signed_aff: True when a weight can be negative (a learned per-expert
            scale). Only affects which experts the kernel may skip.

    Returns:
        [T, H] fp32, the partial sum of this rank.
    """
    if activation not in ACTIVATIONS:
        raise ValueError(f"activation must be one of {ACTIVATIONS}, got {activation!r}")
    if can_use_moe_expert_once_prefill(x, gate_up):
        return _wrapped[get_logical_nc_config()](
            x.contiguous(),
            aff.float().contiguous(),
            gate_up,
            down,
            activation=activation,
            signed_aff=signed_aff,
        )
    return moe_expert_once_prefill_ref(x, aff, gate_up, down, activation)
