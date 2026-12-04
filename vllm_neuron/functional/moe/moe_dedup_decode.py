# SPDX-License-Identifier: Apache-2.0
"""Unique-expert MoE decode for one TP rank.

Each routed expert's weights are read once per decode step, and the matmuls are
dense over the step's rows with a routing-weight mask:

    y = sum_e aff[:, e] * (act(x @ Wg_e) * (x @ Wu_e)) @ Wd_e

act is silu (default) or the tanh approximation of GELU ("gelu_tanh").

over the unique experts that any row routes to. There is no token gather or
scatter, and no padding of tokens to 128-token blocks. The NKI kernel is in
moe_dedup_decode_kernel.py; this module adds the torch reference that CPU mode
and unsupported shapes use.
"""

from __future__ import annotations

import logging
import os

import torch
from torch import Tensor

from vllm_neuron.functional.mlp import gelu_tanh
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

logger = logging.getLogger(__name__)

ACTIVATIONS = ("silu", "gelu_tanh")

_wrapped = None
_wrapped_rt = None
try:
    import nki
    from libtorch_neuronx_lite.nki.nki_hop import wrap_nki

    from .moe_dedup_decode_kernel import moe_dedup_decode_kernel
    from .moe_dedup_decode_rt_kernel import moe_dedup_decode_rt_kernel

    _wrapped = wrap_nki(nki.jit()(moe_dedup_decode_kernel))
    _wrapped_rt = wrap_nki(nki.jit()(moe_dedup_decode_rt_kernel))
except Exception as e:  # noqa: BLE001
    logger.debug("moe_dedup_decode kernel unavailable, torch fallback only: %s", e)

# The kernel keeps all rows of a call in one partition tile.
MAX_ROWS = 128
# The row-tiled kernel (moe_dedup_decode_rt_kernel.py) splits more rows into
# equal tiles of at most 128 rows; each expert is still read once per step.
MAX_ROWS_RT = 512


def can_use_moe_dedup_decode(x: Tensor, gate_up: Tensor) -> bool:
    """Return whether the NKI kernel supports these inputs."""
    if _wrapped is None or not can_run_kernel(x):
        return False
    R, H = x.shape
    return R <= MAX_ROWS and H % 256 == 0 and gate_up.dtype in (torch.bfloat16, torch.float8_e4m3fn)


def can_use_moe_dedup_decode_rt(x: Tensor, gate_up: Tensor) -> bool:
    """Return whether the row-tiled NKI kernel supports these inputs (R > 128)."""
    if _wrapped_rt is None or not can_run_kernel(x):
        return False
    R, H = x.shape
    tiles = -(-R // MAX_ROWS)
    I = gate_up.shape[2] // 2
    E = gate_up.shape[0]
    # Packed down tails: I = 128 + IT with IT <= 64, and an even slot count per core.
    cap_per_core = E // get_logical_nc_config()  # R > 128 rows: every expert is a slot
    return (
        MAX_ROWS < R <= MAX_ROWS_RT
        and R % tiles == 0
        and H % 512 == 0
        and gate_up.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and I >= 128
        and cap_per_core % 2 == 0
    )


def moe_dedup_decode(
    x: Tensor,
    aff: Tensor,
    gate_up: Tensor,
    down: Tensor,
    top_k: int = 8,
    all_routes_local: bool = True,
    activation: str = "silu",
    signed_aff: bool = False,
    static_slots: int | None = None,
    tail_unroll: int = 0,
    k_major: bool = False,
    h_valid: int = 0,
    gu_scale: Tensor | None = None,
    d_scale: Tensor | None = None,
) -> Tensor:
    """Run the routed experts of one decode step on one TP rank.

    Args:
        x: [R, H] bf16, the post-norm rows (R <= 128 for the kernel).
        aff: [R, E] dense routing weights, 0 off each row's top-k.
        gate_up: [E, H, 2I] bf16, or fp8 with gu_scale, gate in the first I columns.
        down: [E, I, H] bf16, or fp8 with d_scale.
        top_k: The experts per token.
        all_routes_local: True when every row routes to top_k distinct experts
            of aff (no EP). False when aff holds only this rank's experts, so
            a row can have fewer than top_k nonzero columns.
        activation: The gate activation, "silu" or "gelu_tanh".
        signed_aff: True when a routing weight can be negative (for example a
            learned per-expert scale). An expert is then present where its
            weight is not 0, not where it is greater than 0.
        static_slots: None (default) unrolls all min(top_k * R, E) expert
            slots. An int S0 unrolls only the first S0 slots, and the kernel
            runs the other slots in a loop bounded by the unique expert count
            of the step, so slots with no expert cost no matmul time. The
            result is the same.
        tail_unroll: Slots per core in one iteration of that loop (0: the
            number of weight buffers of the kernel).
        k_major: True maps hidden index h to K tile h % (H / 128) and partition
            h // (H / 128), so each partition reads its gate_up rows of one
            expert in one contiguous run. The result is the same up to the
            fp32 summation order.

    Returns:
        [R, H] fp32, the partial sum of this rank. The caller all-reduces it
        over the TP group.
    """
    if activation not in ACTIVATIONS:
        raise ValueError(f"activation must be one of {ACTIVATIONS}, got {activation!r}")
    fp8 = {}
    if gu_scale is not None:
        fp8 = {"gu_scale": gu_scale.float().contiguous(), "d_scale": d_scale.float().contiguous()}
    if can_use_moe_dedup_decode(x, gate_up):
        # Give the activation only when it is not the default, so the silu
        # call is the same as before the option was added.
        extra = {} if activation == "silu" else {"activation": activation}
        extra.update(fp8)
        if signed_aff:
            extra["signed_aff"] = True
        if static_slots is not None:
            extra["static_slots"] = int(static_slots)
            extra["tail_unroll"] = int(tail_unroll)
        if k_major:
            extra["k_major"] = True
        return _wrapped[get_logical_nc_config()](
            x.contiguous(),
            aff.float().contiguous(),
            gate_up,
            down,
            top_k=top_k,
            min_unique=top_k if all_routes_local else 0,
            **extra,
        )
    if can_use_moe_dedup_decode_rt(x, gate_up):
        extra = {} if activation == "silu" else {"activation": activation}
        if signed_aff:
            extra["signed_aff"] = True
        if h_valid and h_valid < x.shape[1] and h_valid % 128 == 0:
            extra["h_valid"] = int(h_valid)
        extra.update(fp8)
        if fp8 and os.environ.get("VLLM_NEURON_GEMMA4_MOE_X_FP8", "0") == "1":
            # FP8 x FP8 double_row gate/up (per-row activation scale): 745 -> 552 us
            # standalone at R=256; cos 0.99924 vs 0.99999 (needs a WER gate).
            extra["x_fp8"] = True
        return _wrapped_rt[get_logical_nc_config()](
            x.contiguous(),
            aff.float().contiguous(),
            gate_up,
            down,
            top_k=top_k,
            min_unique=top_k if all_routes_local else 0,
            **extra,
        )
    # Torch reference (CPU mode and unsupported shapes).
    if gu_scale is not None:
        gate_up = gate_up.to(torch.bfloat16) * gu_scale.to(torch.bfloat16).unsqueeze(1)
        down = down.to(torch.bfloat16) * d_scale.to(torch.bfloat16).view(-1, 1, 1)
    I = down.shape[1]
    y = torch.zeros(x.shape[0], down.shape[2], dtype=torch.float32, device=x.device)
    xf = x.float()
    act = torch.nn.functional.silu if activation == "silu" else gelu_tanh
    present = (aff != 0).any(0) if signed_aff else aff.sum(0) > 0
    for e in torch.nonzero(present).flatten().tolist():
        gu = xf @ gate_up[e].float()
        h = act(gu[:, :I]) * gu[:, I:]
        y += (h * aff[:, e : e + 1]) @ down[e].float()
    return y
