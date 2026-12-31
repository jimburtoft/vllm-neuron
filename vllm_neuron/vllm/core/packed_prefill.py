# SPDX-License-Identifier: Apache-2.0
"""Packed prefill: several whole prompts in one prefill step (opt-in).

``VLLM_NEURON_MAX_PREFILLS_PER_BATCH=N`` (default 1) lets the scheduler admit up
to N waiting prompts into one prefill step. Every prompt is whole (never
chunked) and the step's total tokens fit one compiled prefill bucket. A prefill
step has a large fixed cost, so short prompts share it instead of paying it one
by one.

Layout of a packed step (T = the bucket for the total real token count)::

    [ req0 real | req1 real | ... | reqK real + all padding ]

* Each request keeps its own positions, slot mapping and last-token logit
  index (the runner already builds those per request). All padding goes to the
  last row, so the step needs exactly one bucket.
* Every prefill bucket up to ``VLLM_NEURON_PACKED_PREFILL_MAX_TOKENS``
  (default 2048, rounded down to a bucket) compiles one packed graph with ``N``
  request rows (block table, sampling positions, sampling params), so the number
  of packed prompts does not change the graph. Unused rows repeat the last real
  logit index; their samples are dropped. Larger buckets keep the one-prompt
  graph, so long prompts run exactly as before.
* The model gets per-token segment bounds in the attention metadata
  (``packed_bound_min`` / ``packed_bound_max``, int32 ``[T]``). Token i attends
  KV j with ``bound_min[i] <= j < bound_max[i]`` on top of the causal and
  sliding-window masks, which makes attention block-diagonal. The padding
  tokens form their own segment, so they never change a real token's output.
  ``packed_real_tokens`` (int64 ``[1]``) is the number of real tokens, for
  models that mask padding by position (positions restart per prompt).

Only models that declare ``supports_packed_prefill = True`` take this path, and
only configurations where every prefill is a single-shot, position-0 prefill
(no prefix caching, no segmented prefill, no speculation, no KV transfer).
Requests with multimodal inputs, structured output, prompt embeddings or LoRA
are never packed with others.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from vllm.config import VllmConfig

ENV = "VLLM_NEURON_MAX_PREFILLS_PER_BATCH"
BUDGET_ENV = "VLLM_NEURON_PACKED_PREFILL_MAX_TOKENS"
BOUND_MIN_KEY = "packed_bound_min"
BOUND_MAX_KEY = "packed_bound_max"
REAL_TOKENS_KEY = "packed_real_tokens"


def requested_max_prefills() -> int:
    """``VLLM_NEURON_MAX_PREFILLS_PER_BATCH`` as an int >= 1 (unset, empty or bad: 1)."""
    raw = (os.getenv(ENV) or "").strip()
    try:
        return max(1, int(raw)) if raw else 1
    except ValueError:
        return 1


DEFAULT_MAX_TOKENS = 2048


def requested_token_budget() -> int:
    """``VLLM_NEURON_PACKED_PREFILL_MAX_TOKENS`` (default 2048; 0: the largest bucket)."""
    raw = (os.getenv(BUDGET_ENV) or "").strip()
    try:
        return max(0, int(raw)) if raw else DEFAULT_MAX_TOKENS
    except ValueError:
        return DEFAULT_MAX_TOKENS


def packed_bucket_limit(buckets: list[int], max_num_batched_tokens: int) -> int:
    """Largest prefill bucket that uses the packed graph (0: none).

    Buckets up to the limit compile the packed prefill graph; larger buckets keep
    the one-prompt graph. A packed step's real tokens never exceed the limit, so
    its bucket is always a packed one.

    Example:
        >>> packed_bucket_limit([128, 256, 512, 1024, 2048, 4096], 8192)
        2048
    """
    cap = requested_token_budget() or max(buckets)
    cap = min(cap, max_num_batched_tokens)
    fit = [b for b in buckets if b <= cap]
    return max(fit) if fit else 0


def _model_class(arch: str, plugin_models: dict) -> type | None:
    """The class that serves ``arch``: the plugin's, else the one in vLLM's registry.

    A model registered from outside the plugin (a ``contrib/`` model through a
    ``vllm.general_plugins`` entry point, or ``ModelRegistry.register_model``)
    is not in ``get_models()``. Look it up in vLLM's ``ModelRegistry`` so such a
    model can opt in with ``supports_packed_prefill = True`` too.
    """
    cls = plugin_models.get(arch)
    if cls is not None:
        return cls
    try:
        from vllm import ModelRegistry

        return ModelRegistry._try_load_model_cls(arch)
    except Exception:  # registry lookup is best effort; unknown -> not packable
        return None


def _model_supports(vllm_config: "VllmConfig") -> bool:
    from vllm_neuron.model.registry import get_models

    archs = list(getattr(vllm_config.model_config, "architectures", None) or [])
    if not archs:
        hf = getattr(vllm_config.model_config, "hf_config", None)
        archs = list(getattr(hf, "architectures", None) or [])
    models = dict(get_models())
    return bool(archs) and all(
        getattr(_model_class(a, models), "supports_packed_prefill", False)
        for a in archs
    )


def unsupported_reason(vllm_config: "VllmConfig") -> str | None:
    """Why packed prefill cannot run with this configuration, or None if it can."""
    mc = vllm_config.model_config
    pc = vllm_config.parallel_config
    sc = vllm_config.scheduler_config
    nc = (vllm_config.additional_config or {}).get("neuron_config", {}) or {}
    if not _model_supports(vllm_config):
        return "the model does not declare supports_packed_prefill"
    archs = list(getattr(mc, "architectures", None) or [])
    if "GptOssForCausalLM" in archs:
        # Only the bf16 GPT-OSS module honours the bounds (not mxfp4 / trn3 defaults).
        if nc.get("quantization") != "bf16":
            return "GPT-OSS packed prefill needs neuron_config quantization='bf16'"
    if {"LlamaForCausalLM", "MistralForCausalLM"} & set(archs):
        # Only the bf16 llama3 module honours the bounds (not the static-FP8 one).
        hf = getattr(mc, "hf_config", None)
        qc = getattr(hf, "quantization_config", None)
        if isinstance(qc, dict) and qc.get("quant_method"):
            return "llama3 packed prefill needs an unquantized (bf16) checkpoint"
    if vllm_config.speculative_config is not None:
        return "speculative decoding is configured"
    if vllm_config.kv_transfer_config is not None:
        return "a KV connector is configured"
    if getattr(pc, "data_parallel_size", 1) > 1:
        return "data parallelism is enabled"
    if getattr(pc, "decode_context_parallel_size", 1) > 1:
        return "decode context parallelism is enabled"
    if getattr(vllm_config, "lora_config", None) is not None:
        return "LoRA is configured"
    if getattr(mc, "enable_prompt_embeds", False):
        return "prompt embeddings are enabled"
    if getattr(mc, "runner_type", "generate") != "generate":
        return "not a generate model"
    if nc.get("enable_structured_outputs", False):
        return "structured outputs are enabled"
    if nc.get("max_jump_forward_tokens", 0):
        return "jump-forward decoding is enabled"
    return None


def packed_segment_size() -> int:
    """KV segment size of the packed prefill graphs: 0, full prefill with bounds.

    With segmented prefill on (mixed mode), each prefill bucket up to the packed
    limit compiles a second graph without a KV segment. A step of whole, fresh
    prompts runs that graph. A prompt chunk, or a prompt with a prefix-cache
    hit, runs the segmented one-row graph.

    Example:
        >>> packed_segment_size()
        0
    """
    return 0


def resolve_max_prefills(vllm_config: "VllmConfig") -> tuple[int, str | None]:
    """Effective prefills per step and, when packing was asked for but is off, the reason.

    The scheduler and the model runner both call this, so they agree on N.
    """
    n = requested_max_prefills()
    if n <= 1:
        return 1, None
    reason = unsupported_reason(vllm_config)
    if reason is not None:
        return 1, reason
    return min(n, vllm_config.scheduler_config.max_num_seqs), None


def effective_rows(n: int, buckets: list[int]) -> int:
    """Clamp N so every prefill bucket keeps more than one token per request row.

    The runner and warmup classify a step as prefill when tokens per row exceed
    the decode threshold, so a bucket must hold at least two tokens per row.

    Example:
        >>> effective_rows(8, [128, 256])
        8
        >>> effective_rows(200, [128, 256])
        64
    """
    if n <= 1 or not buckets:
        return 1
    return max(1, min(n, min(buckets) // 2))


def bucket_for(total: int, buckets: list[int]) -> int:
    """Smallest bucket >= total (the caller guarantees one exists)."""
    for b in buckets:
        if b >= total:
            return b
    raise ValueError(
        f"packed prefill of {total} tokens exceeds the largest bucket {buckets[-1]}"
    )


def pack_padding(actual: list[int], buckets: list[int]) -> list[int]:
    """Per-row padded token counts of a packed prefill: all padding on the last row.

    Example:
        >>> pack_padding([13, 40, 70], [128, 256, 512])
        [13, 40, 75]
        >>> pack_padding([100], [128, 256])
        [128]
    """
    if not actual:
        return []
    total = int(sum(actual))
    out = [int(a) for a in actual]
    out[-1] += bucket_for(total, buckets) - total
    return out


def segment_bounds(
    actual: list[int] | np.ndarray, total: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-token [start, end) of the token's prompt in the packed layout (int32).

    ``actual``: real token counts of the rows, back to back from 0. Tokens from
    ``sum(actual)`` to ``total`` are padding and form their own segment, so a
    prompt attends exactly its own real tokens wherever it sits in the step.

    Example:
        >>> lo, hi = segment_bounds([2, 3], 7)
        >>> lo.tolist(), hi.tolist()
        ([0, 0, 2, 2, 2, 5, 5], [2, 2, 5, 5, 5, 7, 7])
    """
    actual = np.asarray(actual, dtype=np.int64)
    pad = int(total) - int(actual.sum())
    if pad < 0:
        raise ValueError(
            f"{int(actual.sum())} real tokens exceed the step size {total}"
        )
    sizes = np.concatenate([actual, [pad]]) if pad else actual
    ends = np.cumsum(sizes)
    starts = ends - sizes
    return (
        np.repeat(starts, sizes).astype(np.int32),
        np.repeat(ends, sizes).astype(np.int32),
    )



# Packed prefill in halves (opt-in by the model). A model that sets
# ``supports_packed_prefill_halves = True`` gets a second packed graph for each
# prefill bucket in HALVES_BUCKETS. For a step whose prompts fit, the runner
# places the prompts so that none crosses the middle of the step, and gives the
# graph half-local bounds of shape [2, T // 2]. The model then computes the
# attention of the two halves as separate batch rows: the causal work of a
# half is a quarter of the whole, so the step does about half the attention
# work. A step whose prompts do not fit two halves runs the ordinary packed graph.
HALVES_BUCKETS = (1536, 2048)
# Compile-target marker of a halves graph, in the KV-segment-size slot of the
# (bucket, kv_segment_size) prefill targets.
HALVES_SEGMENT = -2


def halves_offsets(actual: list[int] | np.ndarray, total: int) -> np.ndarray | None:
    """Token offset of each prompt so that no prompt crosses ``total // 2``, or None.

    First fit, longest prompt first, into two halves of ``total // 2`` tokens.
    Inside a half, the prompts of the half sit back to back in row order. The
    rows keep their order. Deterministic, so every TP rank picks the same layout.

    Example:
        >>> halves_offsets([600, 300, 500], 2048).tolist()
        [0, 600, 1024]
        >>> halves_offsets([1100, 10], 2048) is None
        True
    """
    actual = np.asarray(actual, dtype=np.int64)
    half = int(total) // 2
    fill = [0, 0]
    side = np.zeros(actual.shape[0], dtype=np.int64)
    for row in sorted(range(actual.shape[0]), key=lambda r: (-int(actual[r]), r)):
        n = int(actual[row])
        if fill[0] + n <= half:
            side[row] = 0
        elif fill[1] + n <= half:
            side[row] = 1
        else:
            return None
        fill[side[row]] += n
    offsets = np.zeros(actual.shape[0], dtype=np.int64)
    start = [0, half]
    for row in range(actual.shape[0]):
        offsets[row] = start[side[row]]
        start[side[row]] += int(actual[row])
    return offsets


def halves_bounds(
    actual: list[int] | np.ndarray, offsets: np.ndarray, total: int
) -> tuple[np.ndarray, np.ndarray]:
    """Half-local [start, end) of each token's prompt, int32 ``[2, total // 2]``.

    Each run of padding tokens inside a half is its own segment, so a padding
    token never reaches a real one, as in :func:`segment_bounds`.

    Example:
        >>> lo, hi = halves_bounds([2, 1], np.array([0, 4]), 8)
        >>> lo.tolist(), hi.tolist()
        ([[0, 0, 2, 2], [0, 1, 1, 1]], [[2, 2, 4, 4], [1, 4, 4, 4]])
    """
    actual = np.asarray(actual, dtype=np.int64)
    half = int(total) // 2
    lo = np.full(int(total), -1, dtype=np.int64)
    hi = np.full(int(total), -1, dtype=np.int64)
    for off, n in zip(offsets.tolist(), actual.tolist()):
        lo[off : off + n] = off
        hi[off : off + n] = off + n
    for h in (0, 1):
        t, stop = h * half, (h + 1) * half
        while t < stop:
            if lo[t] >= 0:
                t = int(hi[t])
                continue
            end = t
            while end < stop and lo[end] < 0:
                end += 1
            lo[t:end] = t
            hi[t:end] = end
            t = end
    base = np.repeat(np.array([0, half], dtype=np.int64), half)
    return (
        (lo - base).reshape(2, half).astype(np.int32),
        (hi - base).reshape(2, half).astype(np.int32),
    )


def halves_token_dest(query_lens: list[int] | np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Destination of each back-to-back token of a packed step in the halves layout.

    Example:
        >>> halves_token_dest([2, 1], np.array([4, 0])).tolist()
        [4, 5, 0]
    """
    query_lens = np.asarray(query_lens, dtype=np.int64)
    rows = np.repeat(np.arange(query_lens.shape[0], dtype=np.int64), query_lens)
    starts = np.cumsum(query_lens) - query_lens
    return offsets[rows] + (np.arange(rows.shape[0], dtype=np.int64) - starts[rows])

