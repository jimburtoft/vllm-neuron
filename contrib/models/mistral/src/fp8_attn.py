# SPDX-License-Identifier: Apache-2.0
"""Opt-in FP8 attention projections for the Mistral contrib model.

``MISTRAL_FP8_ATTN=1`` (default off) stores the fused QKV and the O projection
weights as FP8 e4m3, quantized per tensor at load from the BF16 checkpoint (one
scale each for Q, K and V, one for O, per rank). The prefill kernels
(``qkv_cte``, ``output_projection_cte``) and the decode attention block then run
nkilib ``QuantizationType.STATIC``: the activation is quantized with a static
per-tensor input scale and the matmul runs in FP8. The KV cache, the attention
core, the embedding and the LM head stay BF16.

The input scales come from a calibration file, ``MISTRAL_FP8_ATTN_CALIB=<json>``,
with per-layer activation amax lists ``qkv_in_amax`` (the QKV input, after the
pre-attention RMSNorm) and ``o_in_amax`` (the attention output). Each input scale
is ``INPUT_HEADROOM * amax / FP8_CLAMP_MAX``: e4m3 keeps ~3 mantissa bits over its
whole exponent range, so the headroom costs little precision and keeps prompts
beyond the calibration set from clipping. The kernel clamps above the range.
"""

from __future__ import annotations

import functools
import json
import os

import torch

P_MAX = 128
INPUT_HEADROOM = 2.0


def fp8_attn() -> bool:
    """``MISTRAL_FP8_ATTN=1``: FP8 STATIC attention projections."""
    return os.environ.get("MISTRAL_FP8_ATTN") == "1"


@functools.lru_cache(maxsize=1)
def _calibration() -> dict:
    path = os.environ.get("MISTRAL_FP8_ATTN_CALIB")
    if not path:
        raise ValueError(
            "MISTRAL_FP8_ATTN=1 needs MISTRAL_FP8_ATTN_CALIB=<json> with per-layer "
            "'qkv_in_amax' and 'o_in_amax' lists"
        )
    with open(path) as f:
        calib = json.load(f)
    for key in ("qkv_in_amax", "o_in_amax"):
        if key not in calib:
            raise ValueError(f"{path}: missing {key}")
    return calib


def input_scales(layer_idx: int) -> tuple[float, float]:
    """Return the (QKV, O) input scales of one layer: headroom * calibrated amax / FP8 max."""
    from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

    calib = _calibration()
    qkv, o = calib["qkv_in_amax"], calib["o_in_amax"]
    if layer_idx >= len(qkv) or layer_idx >= len(o):
        raise ValueError(f"calibration has {len(qkv)} layers, layer {layer_idx} requested")
    return (
        INPUT_HEADROOM * max(float(qkv[layer_idx]), 1e-6) / FP8_CLAMP_MAX,
        INPUT_HEADROOM * max(float(o[layer_idx]), 1e-6) / FP8_CLAMP_MAX,
    )


def quantize_per_tensor(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a weight to FP8 with one scale; return ``(q, scale)`` with ``w ~= q * scale``.

    Example:
        >>> q, s = quantize_per_tensor(torch.randn(4, 6))
        >>> q.dtype, tuple(s.shape)
        (torch.float8_e4m3fn, ())
    """
    from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

    wf = w.to(torch.float32)
    scale = (wf.abs().amax() / FP8_CLAMP_MAX).clamp(min=1e-12)
    q = (wf / scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX).to(torch.float8_e4m3fn)
    return q, scale


def quantize_fused_qkv(
    w: torch.Tensor, q_size: int, kv_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a fused ``[H, q + 2 kv]`` QKV weight per part (Q, K, V).

    Returns ``(q, scale)``: FP8 ``[H, q + 2 kv]`` and fp32 ``[128, 3]`` (the nkilib
    STATIC layout, identical rows).

    Example:
        >>> q, s = quantize_fused_qkv(torch.randn(8, 6), 2, 2)
        >>> tuple(q.shape), tuple(s.shape)
        ((8, 6), (128, 3))
    """
    parts = torch.split(w, [q_size, kv_size, kv_size], dim=1)
    qs, scales = zip(*(quantize_per_tensor(p) for p in parts))
    scale = torch.stack(scales).reshape(1, 3).expand(P_MAX, 3).contiguous()
    return torch.cat(qs, dim=1), scale


def qkv_loader(loader, q_size: int, kv_size: int, part: str):
    """Wrap the BF16 fused-QKV loader to return the FP8 weight or its ``[128, 3]`` scale."""
    from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

    def transform(slices, rank):
        q, scale = quantize_fused_qkv(loader.load(slices, rank), q_size, kv_size)
        return q if part == "weight" else scale

    return SafetensorsWeightLoader(transform=transform)


def o_loader(loader, part: str):
    """Wrap the BF16 O-projection loader to return the FP8 weight or its ``[128, 1]`` scale."""
    from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

    def transform(slices, rank):
        q, scale = quantize_per_tensor(loader.load(slices, rank))
        return q if part == "weight" else scale.reshape(1, 1).expand(P_MAX, 1).contiguous()

    return SafetensorsWeightLoader(transform=transform)


def constant_loader(value: float):
    """A loader that ignores the checkpoint and returns a ``[128, 1]`` fp32 constant."""
    from vllm_neuron.utils.weight_loader import SafetensorsWeightLoader

    def transform(slices, rank):
        return torch.full((P_MAX, 1), value, dtype=torch.float32)

    return SafetensorsWeightLoader(transform=transform)
