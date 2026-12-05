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
Requests with structured output, prompt embeddings or LoRA are never packed with
others. Requests with multimodal inputs are packed only with
``VLLM_NEURON_PACK_MULTIMODAL=1`` and a model that sizes its encoder budget per step.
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
# Python int in the attention metadata (static per graph): the row alignment of a
# packed step (VLLM_NEURON_PACKED_PREFILL_ALIGN), 0 when rows are back to back.
ROW_ALIGN_KEY = "packed_row_align"


MM_ENV = "VLLM_NEURON_PACK_MULTIMODAL"


def pack_multimodal() -> bool:
    """VLLM_NEURON_PACK_MULTIMODAL=1: requests with multimodal items may share a packed
    prefill step (their encoder inputs run in one encoder call before the step). Needs a
    model whose encoder budget and per-step cache-block window are sized per step
    (see ``mm_rows_per_step``)."""
    return (os.getenv(MM_ENV) or "").strip() == "1"


def mm_rows_per_step() -> int:
    """Requests whose multimodal items one prefill step may hold (1 = no packing)."""
    return requested_max_prefills() if pack_multimodal() else 1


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


def _model_supports(vllm_config: "VllmConfig") -> bool:
    from vllm_neuron.model.registry import get_models

    archs = list(getattr(vllm_config.model_config, "architectures", None) or [])
    if not archs:
        hf = getattr(vllm_config.model_config, "hf_config", None)
        archs = list(getattr(hf, "architectures", None) or [])
    models = dict(get_models())
    return bool(archs) and all(
        getattr(models.get(a), "supports_packed_prefill", False) for a in archs
    )


def _dp_has_collectives(vllm_config: "VllmConfig") -> bool:
    """True when DP ranks talk to each other in a step (expert parallelism or a component DP).

    Mirrors ``NeuronModelRunner._dp_collectives_active``: plain DP replicas run no
    cross-DP collective, so packing on one replica never has to match another.
    """
    if getattr(vllm_config.parallel_config, "enable_expert_parallel", False):
        return True
    nc = (vllm_config.additional_config or {}).get("neuron_config", {}) or {}
    keys = ("attention_dp_size", "embedding_dp_size", "mlp_dp_size", "draft_mlp_dp_size", "lm_head_dp_size")
    return any(int(nc.get(k) or 1) > 1 for k in keys)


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
    if getattr(pc, "data_parallel_size", 1) > 1 and _dp_has_collectives(vllm_config):
        # Plain DP replicas (no expert parallelism, no component DP) run no
        # cross-DP collectives, so each engine packs on its own. With EP or a
        # component DP, the idle-rank dummy batch must match a packed prefill.
        return "data parallelism with cross-DP collectives (expert or component DP) is enabled"
    if getattr(pc, "decode_context_parallel_size", 1) > 1:
        return "decode context parallelism is enabled"
    if getattr(vllm_config.cache_config, "enable_prefix_caching", False):
        return "prefix caching is enabled"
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
    if nc.get("kv_segment_size_buckets") or sc.max_num_batched_tokens < mc.max_model_len:
        return "segmented (chunked) prefill is possible (max_num_batched_tokens < max_model_len)"
    return None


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
    raise ValueError(f"packed prefill of {total} tokens exceeds the largest bucket {buckets[-1]}")


ALIGN_ENV = "VLLM_NEURON_PACKED_PREFILL_ALIGN"


def requested_align(vllm_config: "VllmConfig | None" = None) -> int:
    """``VLLM_NEURON_PACKED_PREFILL_ALIGN`` (default 0 = no alignment).

    Model Runner V1 only: the V2 runner lays packed prompts back to back, so with
    ``vllm_config`` on V2 this returns 0 (the scheduler and both runners pass the
    config, so they agree).

    With N > 1 every packed prompt except the last is padded up to a multiple of N
    tokens. Set it to the KV cache block size so each prompt starts at a block
    boundary: a model can then write the step's KV in whole blocks (one row per
    block) instead of per token. The padding tokens write to the null block and
    form their own attention segment, so they never change a real token.
    """
    if vllm_config is not None and getattr(vllm_config, "use_v2_model_runner", False):
        return 0
    raw = (os.getenv(ALIGN_ENV) or "").strip()
    try:
        return max(0, int(raw)) if raw else 0
    except ValueError:
        return 0


def aligned_len(n: int, align: int) -> int:
    """``n`` rounded up to a multiple of ``align`` (``align`` <= 1: ``n``)."""
    return n if align <= 1 else -(-int(n) // align) * align


def packed_total(actual: list[int], align: int = 0) -> int:
    """Tokens of a packed step before bucketing: aligned rows, then the last row."""
    if not actual:
        return 0
    return sum(aligned_len(a, align) for a in actual[:-1]) + int(actual[-1])


def pack_padding(actual: list[int], buckets: list[int], align: int = 0) -> list[int]:
    """Per-row padded token counts of a packed prefill.

    Every row but the last is padded to a multiple of ``align`` (0 / 1: no
    alignment); the last row takes the rest of the bucket.

    Example:
        >>> pack_padding([13, 40, 70], [128, 256, 512])
        [13, 40, 75]
        >>> pack_padding([100], [128, 256])
        [128]
        >>> pack_padding([13, 40, 70], [128, 256, 512], align=32)
        [32, 64, 160]
    """
    if not actual:
        return []
    out = [aligned_len(a, align) for a in actual[:-1]] + [int(actual[-1])]
    total = int(sum(out))
    out[-1] += bucket_for(total, buckets) - total
    return out


def segment_bounds(
    actual: list[int] | np.ndarray, total: int, padded: list[int] | np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Per-token [start, end) of the token's prompt in the packed layout (int32).

    ``actual``: real token counts of the rows. ``padded`` (optional): the token
    width of each row in the step (``pack_padding``); without it the rows are back
    to back from 0. A row's real tokens attend exactly that row's real tokens;
    every run of padding (a row's alignment pad, and the tail up to ``total``) is
    its own segment, so a prompt never sees another prompt's tokens or padding.

    Example:
        >>> lo, hi = segment_bounds([2, 3], 7)
        >>> lo.tolist(), hi.tolist()
        ([0, 0, 2, 2, 2, 5, 5], [2, 2, 5, 5, 5, 7, 7])
        >>> lo, hi = segment_bounds([2, 3], 8, padded=[4, 4])
        >>> lo.tolist(), hi.tolist()
        ([0, 0, 2, 2, 4, 4, 4, 7], [2, 2, 4, 4, 7, 7, 7, 8])
    """
    actual = np.asarray(actual, dtype=np.int64)
    if padded is None:
        padded = actual.copy()
    padded = np.asarray(padded, dtype=np.int64)
    if padded.shape != actual.shape or (padded < actual).any():
        raise ValueError(f"padded row widths {padded.tolist()} do not cover {actual.tolist()}")
    tail = int(total) - int(padded.sum())
    if tail < 0:
        raise ValueError(f"{int(padded.sum())} row tokens exceed the step size {total}")
    sizes = np.stack([actual, padded - actual], axis=1).reshape(-1)
    if tail:
        sizes = np.concatenate([sizes, [tail]])
    sizes = sizes[sizes > 0]
    ends = np.cumsum(sizes)
    starts = ends - sizes
    return (
        np.repeat(starts, sizes).astype(np.int32),
        np.repeat(ends, sizes).astype(np.int32),
    )
