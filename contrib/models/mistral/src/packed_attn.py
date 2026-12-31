# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""Packed-prefill attention in two halves (``MISTRAL_PACKED_ATTN_SKIP=1``, default off).

A packed prefill step puts several whole prompts back to back and gives every
token the ``[start, end)`` of its own prompt. The nkilib ``attention_cte``
kernel applies those bounds as a mask, but it still computes every tile of the
causal triangle, because the bounds are only known at run time.

With the switch on, the model sets ``packed_prefill_halves``. For a packed
step in ``packed_prefill.HALVES_BUCKETS`` whose prompts fit, the runner places
the prompts so that none crosses the middle of the step and puts half-local
bounds of shape ``[2, T // 2]`` in the attention metadata (the ordinary packed
step has ``[T]``). :func:`halves_attention` then runs the stock
kernel with the two halves as separate batch rows: each half computes a quarter
of the causal triangle, so the step does about half the attention work. The
result differs from the one-row kernel only by the order of the softmax
accumulation over key tiles. Other steps run the ordinary packed graph.

The switch also expands the per-token bounds once per forward instead of once
per layer (:func:`expanded_bounds`).
"""

import os

import torch

import vllm_neuron.functional as NF

# Same strings as vllm_neuron/vllm/core/packed_prefill.py, kept here so this
# module also imports on a vllm-neuron without the halves layout.
BOUND_MIN_KEY = "packed_bound_min"
BOUND_MAX_KEY = "packed_bound_max"
# Top-level attn_metadata keys: the bounds expanded to the query heads, built on
# layer 0 and reused by every layer (one expansion per forward).
_BOUNDS_CACHE_KEY = "_cached_packed_bounds"
_HALVES_BOUNDS_CACHE_KEY = "_cached_packed_halves_bounds"


def packed_attn_skip() -> bool:
    """``MISTRAL_PACKED_ATTN_SKIP=1``: packed prefill attention in halves (default off)."""
    return os.environ.get("MISTRAL_PACKED_ATTN_SKIP") == "1"


def expanded_bounds(meta: dict, attn_metadata: dict, nh: int, tokens: int) -> dict:
    """Return the ``[nh, tokens, 1]`` bound tensors of a packed step, built once per forward.

    Args:
        meta: Attention metadata of the layer, with the ``[tokens]`` bounds.
        attn_metadata: The step's metadata mapping, which holds the cache.
        nh: Query heads of this rank.
        tokens: Tokens of the step.

    Returns:
        The ``bound_min`` and ``bound_max`` keyword arguments of
        ``NF.flash_attention``.
    """
    cached = attn_metadata.get(_BOUNDS_CACHE_KEY)
    if cached is None:
        cached = dict(
            bound_min=meta[BOUND_MIN_KEY]
            .view(1, tokens, 1)
            .expand(nh, tokens, 1)
            .contiguous(),
            bound_max=meta[BOUND_MAX_KEY]
            .view(1, tokens, 1)
            .expand(nh, tokens, 1)
            .contiguous(),
        )
        attn_metadata[_BOUNDS_CACHE_KEY] = cached
    return cached


def halves_attention(
    q_flash: torch.Tensor,
    k_flash: torch.Tensor,
    v_flash: torch.Tensor,
    meta: dict,
    attn_metadata: dict,
    scale: float,
) -> torch.Tensor:
    """Causal attention of a packed step whose prompts do not cross the middle.

    Args:
        q_flash: ``[Nh, Dh, T]`` queries.
        k_flash: ``[Nh, Dh, T]`` keys, already repeated to the query heads.
        v_flash: ``[Nh, T, Dh]`` values, already repeated to the query heads.
        meta: Attention metadata of the layer, with the ``[2, T // 2]``
            half-local bounds.
        attn_metadata: The step's metadata mapping, which holds the expanded
            bounds after the first layer.
        scale: Softmax scale.

    Returns:
        ``[2, Nh, Dh, T // 2]`` attention output: half, head, head dim, token.
        ``NF.o_proj`` takes it as a batch of two and returns ``[2, T // 2, H]``,
        which is the ``[T, H]`` token order.
    """
    nh, dh, tokens = q_flash.shape
    half = tokens // 2
    bounds = attn_metadata.get(_HALVES_BOUNDS_CACHE_KEY)
    if bounds is None:
        bounds = {
            name: meta[key]
            .reshape(2, 1, half, 1)
            .expand(2, nh, half, 1)
            .reshape(2 * nh, half, 1)
            .contiguous()
            for name, key in (
                ("bound_min", BOUND_MIN_KEY),
                ("bound_max", BOUND_MAX_KEY),
            )
        }
        attn_metadata[_HALVES_BOUNDS_CACHE_KEY] = bounds
    # Batch row b = half * Nh + head. Token t of half h is token h * T/2 + t.
    q = q_flash.reshape(nh, dh, 2, half).permute(2, 0, 1, 3).reshape(2 * nh, dh, half)
    k = k_flash.reshape(nh, dh, 2, half).permute(2, 0, 1, 3).reshape(2 * nh, dh, half)
    v = v_flash.reshape(nh, 2, half, dh).permute(1, 0, 2, 3).reshape(2 * nh, half, dh)
    out = NF.flash_attention(
        q,
        k,
        v,
        scale=scale,
        tp_q=False,
        tp_out=True,
        allow_vector_exp=False,
        **bounds,
    )  # [2 * Nh, Dh, T // 2]
    return out.reshape(2, nh, dh, half)
