# SPDX-License-Identifier: Apache-2.0
"""Unified logit validation test flow.

Parameterized by MODEL_ID, PROMPTS, and vllm_args.

Usage:
    # Basic
    python -m test.vllm_neuron.utils.logit_test_flow \
        --model-id meta-llama/Llama-3.1-8B-Instruct \
        --vllm-args '{"tensor_parallel_size": 8}'

    # With on-device sampling
    python -m test.vllm_neuron.utils.logit_test_flow \
        --model-id meta-llama/Llama-3.1-8B-Instruct \
        --vllm-args '{"tensor_parallel_size": 8, "additional_config": {"neuron_config": {"on_device_sampling_config": {"all_greedy": true}}}}'

    # Offline serving (using LLM() directly)
    python -m test.vllm_neuron.utils.logit_test_flow \
        --model-id meta-llama/Llama-3.1-8B-Instruct \
        --vllm-args '{"tensor_parallel_size": 8}' \
        --use-offline-serving
"""

import gc
import glob
import json
import numpy as np
import os
import shutil
import subprocess
from collections import defaultdict
import time
from typing import Any, Dict, List, Optional

import torch
from openai import OpenAI
from transformers import AutoConfig, AutoTokenizer
from vllm import LLM

# Debug logits base directory (uses shared memory for fast I/O)
DEBUG_LOGITS_BASE = "/tmp/vllm_debug_logits"


def _get_debug_logits_dir(server_port: int) -> str:
    """Get port-specific debug logits directory for test isolation."""
    return os.path.join(DEBUG_LOGITS_BASE, f"port_{server_port}")


from vllm_neuron.accuracy.logit_validation import (
    logit_validation,
    multi_prompt_logit_validation,
)
from test.vllm_neuron.utils.logit_test_utils import (
    create_offline_vllm_generate_fn,
    generate_three_way_reference_logits,
)
from test.utils.storage import get_model_checkpoint

# Default vLLM args applied if not overridden by caller
DEFAULT_VLLM_ARGS = {
    "max_model_len": 256,
    "tensor_parallel_size": 8,
    "max_logprobs": -1,
    "logprobs_mode": "raw_logits",
    "max_num_seqs": 1,
    # TODO: re-enable it when it is fixed
    "enable_prefix_caching": False,
    "additional_config": {
        "neuron_config": {
            "on_device_sampling_config": None,
        }
    },
}


def _wait_for_sentinels_next_step(
    logits_dir: str,
    expected_count: int,
    dp_rank: int = 0,
    timeout: float = 60.0,
) -> int:
    """Return ``max(step) + 1`` once all warmup completion sentinels exist.

    Waiting for one ``done_*`` sentinel per warmup request is a deterministic
    barrier: each is written after that request's final step file, so once all
    are present every step file is on disk and the seed cannot race the writer.

    Args:
        logits_dir: Directory the server writes step files and sentinels to.
        expected_count: Number of sentinels to wait for (one per warmup req).
        dp_rank: Data parallel rank whose files to read.
        timeout: Max seconds to wait; raises on expiry rather than seeding low.

    Returns:
        Next step to seed the client counter with; ``0`` if no warmup requests.
    """
    if expected_count == 0:
        return 0

    sentinel_glob = os.path.join(logits_dir, f"done_*_dp{dp_rank}")
    deadline = time.time() + timeout
    while True:
        sentinels = glob.glob(sentinel_glob)
        if len(sentinels) >= expected_count:
            break
        if time.time() > deadline:
            available = glob.glob(os.path.join(logits_dir, "*"))
            raise RuntimeError(
                f"Timed out after {timeout}s waiting for warmup completion "
                f"sentinels: found {len(sentinels)}/{expected_count} in "
                f"{logits_dir}.\nAvailable: {available}\n"
                f"Ensure debug_logits_dir is set and warmup uses ignore_eos so "
                f"each request reaches max_tokens and emits a sentinel."
            )
        time.sleep(0.01)

    existing = glob.glob(os.path.join(logits_dir, f"step_*_dp{dp_rank}.bin"))
    if not existing:
        return 0
    return max(int(os.path.basename(f).split("_")[1]) for f in existing) + 1


def _send_warmup_requests(
    client,
    model_checkpoint: str,
    tokenizer,
    warmup_prompts: List[str],
    warmup_decode_length: int,
    server_port: int,
    logits_dir: Optional[str] = None,
) -> int:
    """Send warm-up requests to fill the KV cache before validation.

    Fire-and-forget — no logit collection or HF comparison. Their only
    purpose is to occupy KV cache blocks so that subsequent test requests
    experience eviction and produce non-contiguous physical block tables.

    Debug logit files are cleaned up after each request to avoid filling
    /dev/shm with unused data.

    Args:
        logits_dir: Directory the server writes its step_*.bin debug-logit
            files to. Defaults to ``None`` (this module's ``/tmp`` dir). Tests
            on ``simple_server.start_server`` MUST pass the server's actual dir
            (``server_utils._get_debug_logits_dir``, under ``/dev/shm``), or this
            scan reads an empty dir, returns ``next_step=0``, and seeds the step
            counter to a warmup file instead of the first real request.

    Returns:
        The server's next step counter value (i.e. the step number of the
        next file the server will write).  The caller hands this to
        generate_fn so its client-side counter starts in lockstep with the
        server.  Obtained via the ``_wait_for_sentinels_next_step`` barrier.
    """
    if logits_dir is None:
        logits_dir = _get_debug_logits_dir(server_port)
    for i, prompt in enumerate(warmup_prompts):
        input_ids = tokenizer.encode(prompt, add_special_tokens=False)
        print(
            f"[Warmup] Request {i + 1}/{len(warmup_prompts)}: "
            f"{len(input_ids)} prompt tokens, decode {warmup_decode_length}"
        )
        # ignore_eos so each request reaches max_tokens and emits its sentinel
        # (greedy decode would stop early, leaving none for the barrier).
        response = client.completions.create(
            model=model_checkpoint,
            prompt=[input_ids],
            max_tokens=warmup_decode_length,
            temperature=0.0,
            extra_body={"ignore_eos": True},
        )
        actual_tokens = (
            response.usage.completion_tokens if response.usage else "unknown"
        )
        print(f"[Warmup] Request {i + 1}: generated {actual_tokens} tokens")

    # Barrier: wait for all warmup sentinels before seeding.
    next_step = _wait_for_sentinels_next_step(logits_dir, len(warmup_prompts))
    # Only the two known file patterns: a bare "*" would also match any
    # subdirectory and os.remove would raise IsADirectoryError.
    for pattern in ("step_*", "done_*"):
        for f in glob.glob(os.path.join(logits_dir, pattern)):
            if os.path.isfile(f):
                os.remove(f)
    return next_step


def run_logit_test_flow(
    model_id: str,
    prompts: List[str],
    vllm_args: Dict[str, Any],
    output_length: int = 16,
    shared_storage_dir: Optional[str] = None,
    test_two_way: bool = False,
    test_multi_prompt: bool = False,
    use_offline_serving: bool = False,
    server_port: int = 8000,
    server_timeout: int = 600,
    test_name: Optional[str] = None,
    output_path: str = "./",
    tol_map: Optional[Dict[str, tuple]] = None,
    divergence_difference_tol: Optional[float] = None,
    divergence_n_ulps: Optional[int] = 1,
    mantissa_bits: int = 7,
    quant_scale_paths: Optional[Dict[str, str]] = None,
    warmup_prompts: Optional[List[str]] = None,
    warmup_decode_length: int = 1000,
    aggregate_config: Optional[Dict[str, Any]] = None,
    reference_model_id: Optional[str] = None,
):
    """Run logit validation comparing vLLM output against HuggingFace reference.

    Computes reference logits from HF, then runs vLLM with the given config and
    compares. Supports two validation modes (enable at least one):
      - two_way: per-prompt logit comparison between HF and vLLM
      - multi_prompt: cross-prompt logit accuracy check between HF and vLLM (using 3-way comparison)

    Both validation modes can be enabled simultaneously.
        When both are enabled, the first prompt will be used for two-way comparison.
        And all the prompts will be used for multi-prompt validation

    By default, uses online serving (OpenAI-compatible server). Pass
    use_offline_serving=True to use LLM() directly instead.

    Example:
        Basic two-way validation with online serving (default)::

            >>> from test.vllm_neuron.utils.logit_test_flow import run_logit_test_flow
            >>> vllm_args = {
            ...     "max_model_len": 256,
            ...     "tensor_parallel_size": 8,
            ...     "max_logprobs": -1,
            ...     "logprobs_mode": "raw_logits",
            ...     "max_num_seqs": 1,
            ...     "additional_config": {
            ...         "neuron_config": {
            ...             "on_device_sampling_config": None,
            ...             "num_batched_tokens_buckets": [256],
            ...             "num_seqs_buckets": [1],
            ...         }
            ...     },
            ... }
            >>> results = run_logit_test_flow(
            ...     model_id="meta-llama/Llama-3.1-8B-Instruct",
            ...     prompts=["In the field of machine learning,"],
            ...     vllm_args=vllm_args,
            ...     test_two_way=True,
            ... )
            >>> assert results["two_way"], "Validation failed"

        Multi-prompt validation with offline serving::

            >>> results = run_logit_test_flow(
            ...     model_id="meta-llama/Llama-3.1-8B-Instruct",
            ...     prompts=["Prompt 1", "Prompt 2"],
            ...     vllm_args=vllm_args,
            ...     test_multi_prompt=True,
            ...     use_offline_serving=True,
            ... )
            >>> assert results["multi_prompt"], "Validation failed"

        With on-device sampling::

            >>> vllm_args_ods = {
            ...     "max_model_len": 256,
            ...     "tensor_parallel_size": 8,
            ...     "max_logprobs": -1,
            ...     "logprobs_mode": "raw_logits",
            ...     "max_num_seqs": 1,
            ...     "additional_config": {
            ...         "neuron_config": {
            ...             "on_device_sampling_config": {"all_greedy": True},
            ...             "num_batched_tokens_buckets": [256],
            ...             "num_seqs_buckets": [1],
            ...         }
            ...     }
            ... }
            >>> results = run_logit_test_flow(
            ...     model_id="meta-llama/Llama-3.1-8B-Instruct",
            ...     prompts=["Test prompt"],
            ...     vllm_args=vllm_args_ods,
            ...     test_two_way=True,
            ...     use_offline_serving=True,
            ... )

    Args:
        model_id: HuggingFace model ID or local path. Used for reference logits
            and resolved to a checkpoint path via shared_storage_dir if provided.
        prompts: Prompt strings to generate from.
        vllm_args: Full LLM() kwargs dict passed directly to vLLM. Callers own
            the entire config — no defaults are merged. Must include keys like
            max_model_len, tensor_parallel_size, max_num_seqs, etc.
        output_length: Number of tokens to generate per prompt.
        shared_storage_dir: Shared model storage path. If set, model_id is
            resolved to a checkpoint under this directory.
        test_two_way: Enable two-way (HF vs vLLM) logit validation.
        test_multi_prompt: Enable multi-prompt logit consistency validation.
        use_offline_serving: Use LLM() directly instead of launching an
            OpenAI-compatible server (default is online serving).
        server_port: Port for the online serving server.
        server_timeout: Max seconds to wait for server startup.
        test_name: Name used for log files. Defaults to None (no log file).
        output_path: Directory for output files (logs, etc.). Defaults to './'.
        tol_map: Custom tolerance map for logit validation. Dict mapping top-k
            values to (atol, rtol) tuples. Keys: "5", "50", "1000", "all".
            Example: {"5": (1e-5, 0.015), "50": (1e-5, 0.04), "1000": (1e-5, 0.05)}.
            Defaults to None (uses default tolerances from constants.py).
        divergence_difference_tol: Maximum acceptable normalized logit difference
            when the target's top token diverges from the reference. Defaults to
            None (uses DEFAULT_DIVERGENCE_DIFFERENCE_TOLERANCE from constants.py).
        quant_scale_paths: Optional dict mapping scale names to tensor key
            templates with a {layer} placeholder for loading calibrated KV
            cache scales from the checkpoint. If None, scales default to 1.0.
            Example: {"k_scale": "model.layers.{layer}.self_attn.k_scale",
                       "v_scale": "model.layers.{layer}.self_attn.v_scale"}
        warmup_prompts: Optional list of prompt strings to send before
            validation. These are fire-and-forget — no HF reference is
            computed and no logits are collected. Used to fill the KV cache
            and trigger eviction so that subsequent test prompts get
            non-contiguous physical block tables. Only used with online
            serving.
        warmup_decode_length: Number of tokens to generate per warmup
            prompt. Longer values fill more KV cache blocks per request.
            Defaults to 1000.

    Returns:
        Dict with boolean results keyed by validation type, e.g.
        {"two_way": True, "multi_prompt": False}.

    TODO: Support n-layer model
    TODO: Support 3-way validation
    TODO: Add chat template support
    """
    batch_size = vllm_args.get("max_num_seqs", 1)
    kv_cache_dtype = vllm_args.get("kv_cache_dtype", "auto")
    model_checkpoint, model_config, tokenizer = _setup_model_and_tokenizer(
        model_id, shared_storage_dir
    )

    # Apply architecture-level hf_overrides to model_config so the reference
    # model matches vLLM config (e.g., num_hidden_layers truncation).
    # Keys like quantization_config are vLLM-engine overrides and must NOT be
    # forwarded — they corrupt HF's from_pretrained quantization handling
    # (e.g., GPT-OSS tests set quantization_config={} which strips quant_method).
    _VLLM_ONLY_OVERRIDE_KEYS = {"quantization_config"}
    hf_overrides = vllm_args.get("hf_overrides", {})
    for key, value in hf_overrides.items():
        if key not in _VLLM_ONLY_OVERRIDE_KEYS and key in model_config.to_dict():
            setattr(model_config, key, value)

    # Resolve a separate reference checkpoint when the target checkpoint layout
    # differs from the HF reference. Qwen3-ASR is the case: the target reads the
    # original thinker.* checkpoint, but the HF golden loads the -hf conversion.
    reference_checkpoint = None
    reference_config = None
    if reference_model_id is not None:
        reference_checkpoint, reference_config, _ = _setup_model_and_tokenizer(
            reference_model_id, shared_storage_dir
        )

    cached_reference_logits = _get_reference_logits(
        model_id,
        model_checkpoint,
        model_config,
        tokenizer,
        prompts,
        output_length,
        batch_size,
        kv_cache_dtype=kv_cache_dtype,
        quant_scale_paths=quant_scale_paths,
        reference_model_id=reference_model_id,
        reference_checkpoint=reference_checkpoint,
        reference_config=reference_config,
    )

    # Inject model and dtype into vllm_args
    # Some models (e.g. gpt-oss) don't set torch_dtype in config; default to bfloat16
    resolved_dtype = model_config.torch_dtype or torch.bfloat16
    final_args = {
        "model": model_checkpoint,
        "dtype": resolved_dtype,
        **vllm_args,
    }
    if use_offline_serving:
        # Disable async_scheduling for offline serving so logprobs are returned.
        final_args["async_scheduling"] = False

    print(f"final_args: {final_args}")

    if use_offline_serving:
        llm = _create_llm(final_args)
        generate_fn = create_offline_vllm_generate_fn(llm, output_length)
        process = None
    else:
        # Clear port-specific debug logits directory before server startup
        _clear_debug_logits(server_port)
        process, client = _start_online_server(
            final_args, server_port, server_timeout, test_name, output_path
        )
        llm = None

        # Send warmup requests to fill KV cache before validation.
        # Warmup returns the server's next step counter so generate_fn can
        # start its client-side counter in lockstep.
        initial_step = 0
        if warmup_prompts:
            initial_step = _send_warmup_requests(
                client,
                model_checkpoint,
                tokenizer,
                warmup_prompts,
                warmup_decode_length,
                server_port,
            )

        generate_fn = _create_online_generate_fn(
            client,
            model_checkpoint,
            tokenizer,
            output_length,
            server_port,
            initial_step=initial_step,
        )

    results = {}

    try:
        if test_two_way:
            input_ids = [
                list(ids) for ids in cached_reference_logits["input_ids"][0]
            ] * batch_size
            expected = cached_reference_logits["fp32_logits"][0].repeat(
                1, batch_size, 1
            )
            passed = logit_validation(
                input_ids=input_ids,
                generate_fn=generate_fn,
                expected_logits=expected,
                colorize=True,
                tol_map=tol_map,
                divergence_difference_tol=divergence_difference_tol,
                divergence_n_ulps=divergence_n_ulps,
                mantissa_bits=mantissa_bits,
            )
            results["two_way"] = passed
            print(
                f"Two-way validation (bs={batch_size}): {'PASSED' if passed else 'FAILED'}"
            )

        if test_multi_prompt:
            if llm:
                llm.reset_prefix_cache()
                llm.reset_mm_cache()
            gc.collect()

            prompts_input_ids = [
                [list(ids) for ids in prompt]
                for prompt in cached_reference_logits["input_ids"]
            ]
            expected = cached_reference_logits["dtype_logits"]
            baseline = cached_reference_logits["fp32_logits"]
            result = multi_prompt_logit_validation(
                prompts_input_ids=prompts_input_ids,
                generate_fn=generate_fn,
                prompts_expected_logits=expected,
                prompts_baseline_logits=baseline,
                colorize=True,
                replicate_to_batch_size=batch_size,
                tol_map=tol_map,
                divergence_difference_tol=divergence_difference_tol,
                divergence_n_ulps=divergence_n_ulps,
                mantissa_bits=mantissa_bits,
                aggregate_config=aggregate_config,
            )
            results["multi_prompt"] = result.passed
            results["multi_prompt_sigma_ratio"] = result.aggregate_metrics.get(
                "agg_sigma_ratio"
            )
            print(
                f"Multi-prompt validation (bs={batch_size}): {'PASSED' if result.passed else 'FAILED'}"
            )

    finally:
        if llm:
            llm.llm_engine.engine_core.shutdown()
        if process:
            process.terminate()
            process.wait(timeout=10)
        # Clean up debug logits directory after test (only used in online serving)
        if not use_offline_serving:
            _clear_debug_logits(server_port)

    return results


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base, returning a new dict."""
    result = base.copy()
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def _setup_model_and_tokenizer(model_id, shared_storage_dir):
    """Setup model checkpoint, config, and tokenizer."""
    model_checkpoint = get_model_checkpoint(
        model_id, shared_storage_dir=shared_storage_dir
    )
    model_config = AutoConfig.from_pretrained(model_checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model_checkpoint, model_config, tokenizer


def _resolve_num_hidden_layers(config) -> int:
    """Return num_hidden_layers from a flat or a nested reference config.

    Some multimodal configs nest the text config. Qwen3-VL nests it under
    text_config. Qwen3-ASR nests it under thinker_config.text_config. Check
    the nested locations first. Then use the top-level attribute.

    Usage:
        n = _resolve_num_hidden_layers(AutoConfig.from_pretrained(path))
    """
    text_config = getattr(config, "text_config", None)
    if text_config is None:
        thinker_config = getattr(config, "thinker_config", None)
        text_config = getattr(thinker_config, "text_config", None)
    if text_config is not None and hasattr(text_config, "num_hidden_layers"):
        return text_config.num_hidden_layers
    return config.num_hidden_layers


def _get_reference_logits(
    model_id,
    model_checkpoint,
    model_config,
    tokenizer,
    prompts,
    output_length,
    batch_size,
    kv_cache_dtype="auto",
    quant_scale_paths=None,
    reference_model_id=None,
    reference_checkpoint=None,
    reference_config=None,
):
    """Get or compute reference logits.

    By default the HF reference is the same checkpoint as the target. A model
    whose target checkpoint layout differs from the HF reference passes
    ``reference_model_id`` / ``reference_checkpoint`` / ``reference_config`` to
    load the golden from a different checkpoint. Qwen3-ASR is the case: the
    target reads the original ``thinker.*`` checkpoint, but the HF golden loads
    the ``-hf`` conversion (its own config, so rope is correct).
    """
    from vllm_neuron.utils.golden_cache import get_or_compute_goldens
    import transformers

    # Resolve the reference model. Default to the target checkpoint.
    ref_model_id = reference_model_id or model_id
    ref_checkpoint = reference_checkpoint or model_checkpoint
    ref_config = reference_config if reference_config is not None else model_config

    resolved_dtype = ref_config.torch_dtype or torch.bfloat16

    num_hidden_layers = _resolve_num_hidden_layers(ref_config)

    key_config = {
        "model": ref_model_id.replace("/", "_"),
        "dtype": str(resolved_dtype).split(".")[-1],
        "output_length": output_length,
        "prompts": prompts,
        "kv_cache_dtype": kv_cache_dtype,
        "num_hidden_layers": num_hidden_layers,
        # Every input that affects the computed goldens is part of this key,
        # and the prompts are fixed text with no runtime RNG, so a cached
        # payload stays valid across torch versions. Opting out of
        # torch-version keying lets previously cached goldens keep resolving
        # instead of forcing a multi-hour CPU recompute of the reference
        # model on every torch uplift.
        "torch_independent": True,
    }

    def compute_fn():
        return generate_three_way_reference_logits(
            ref_checkpoint,
            resolved_dtype,
            output_length,
            prompts,
            tokenizer,
            kv_cache_dtype=kv_cache_dtype,
            quant_scale_paths=quant_scale_paths,
            config=ref_config,
        )

    return get_or_compute_goldens(
        key_config,
        compute_fn,
        metadata={"framework_version": f"transformers-{transformers.__version__}"},
    )


def _clear_debug_logits(server_port: int):
    """Clear port-specific debug logits directory before test run."""
    logits_dir = _get_debug_logits_dir(server_port)
    # Remove the port-specific directory AND the parent if needed, since
    # either may be owned by a different user from a previous test run.
    for path in [logits_dir, DEBUG_LOGITS_BASE]:
        if os.path.exists(path):
            try:
                shutil.rmtree(path)
            except PermissionError:
                import subprocess

                subprocess.run(["sudo", "rm", "-rf", path], check=True)
    os.makedirs(logits_dir, exist_ok=True)


def _read_debug_logits_file(path: str) -> tuple[np.ndarray, list[int], list[int]]:
    """Read a single debug logits file.

    Binary format:
        Header (16 bytes): num_items (int64), vocab_size (int64)
        Per item: batch_idx (int64), position_id (int64), logits (float32[vocab_size])

    Returns:
        Tuple of (logits array [num_items, vocab_size], batch_indices, position_ids)
    """
    with open(path, "rb") as f:
        header = np.fromfile(f, dtype=np.int64, count=2)
        num_items, vocab_size = int(header[0]), int(header[1])

        batch_indices = []
        position_ids = []
        logits_list = []
        for _ in range(num_items):
            batch_idx = int(np.fromfile(f, dtype=np.int64, count=1)[0])
            position_id = int(np.fromfile(f, dtype=np.int64, count=1)[0])
            logits = np.fromfile(f, dtype=np.float32, count=vocab_size)
            batch_indices.append(batch_idx)
            position_ids.append(position_id)
            logits_list.append(logits)

    return np.stack(logits_list, axis=0), batch_indices, position_ids


def _collect_debug_logits(
    num_steps: int,
    start_step: int,
    batch_size: int,
    server_port: int,
    dp_rank: int = 0,
    timeout: float = 30.0,
    min_position_id: int | None = None,
) -> tuple[torch.Tensor, int]:
    """Collect and consolidate logits from debug logits files.

    Reads logits with (batch_idx, position_id) metadata and consolidates them
    by sorting on position_id. This handles varying batch sizes between prefill
    (may be 1 per request) and decode (batched) phases.

    With segmented prefill, intermediate prefill chunks write debug logit files
    at positions before the final prompt position.  Setting ``min_position_id``
    filters these out so only the final-prefill and decode logits are collected.

    Args:
        num_steps: Expected number of generation steps (output_length)
        start_step: Starting step number (server step counter persists across requests)
        batch_size: Expected batch size (number of requests)
        server_port: Server port for directory isolation
        dp_rank: Data parallel rank to read from
        timeout: Max seconds to wait for files
        min_position_id: If set, discard entries with position_id below this
            value.  For segmented prefill set this to ``prompt_len - 1`` so
            that intermediate chunk logits are skipped while the last-chunk
            logit (which *is* the first decode logit) is kept.

    Returns:
        Tuple of (logits tensor [num_steps, batch_size, vocab_size], num_files_read)
    """
    logits_dir = _get_debug_logits_dir(server_port)
    start_time = time.time()

    # Collect all (batch_idx, position_id, logits) entries from debug logits files.
    # Duplicates are kept so the consolidation below can preserve last-write-wins
    # semantics, but they must not count toward expected_total.
    all_entries = []  # list of (batch_idx, position_id, logits)
    unique_positions: set[tuple[int, int]] = set()
    expected_total = num_steps * batch_size
    step = start_step
    vocab_size = None

    while len(unique_positions) < expected_total:
        file_path = os.path.join(logits_dir, f"step_{step}_dp{dp_rank}.bin")

        # Wait for file to appear (atomic rename ensures it's complete).
        # With spec decode, fewer files may contain enough entries, so
        # check entry count on timeout before raising.
        while not os.path.exists(file_path):
            elapsed = time.time() - start_time
            if elapsed > timeout:
                if len(unique_positions) >= expected_total:
                    break
                available = glob.glob(os.path.join(logits_dir, "*.bin"))
                raise RuntimeError(
                    f"Debug logits file not written by worker: {file_path}\n"
                    f"Timed out after {timeout}s. Collected "
                    f"{len(unique_positions)}/{expected_total} unique positions "
                    f"from {len(all_entries)} entries.\n"
                    f"Available files: {available}\n"
                    f"Ensure debug_logits_dir is set in additional_config.neuron_config"
                )
            time.sleep(0.01)

        # File may not exist if we broke out of the wait loop with enough entries
        if not os.path.exists(file_path):
            break

        logits_np, batch_indices, position_ids = _read_debug_logits_file(file_path)
        vocab_size = logits_np.shape[-1]

        for i in range(len(batch_indices)):
            if min_position_id is not None and position_ids[i] < min_position_id:
                continue
            key = (batch_indices[i], position_ids[i])
            all_entries.append((batch_indices[i], position_ids[i], logits_np[i]))
            unique_positions.add(key)

        step += 1

    # Drain any trailing files this request wrote that we didn't need to
    # read to reach expected_total.  With min_position_id, intermediate
    # prefill-chunk files contribute zero qualifying entries, so the
    # files-read-to-entries-collected ratio isn't a clean integer and the
    # loop above can exit before the server's last file for this request.
    # completions.create() is synchronous, so the first missing step_{N}
    # is the true end.  Advancing `step` past them keeps the client counter
    # in lockstep with the server's monotonic counter so the next request
    # reads from the correct offset. Read these files too so a later duplicate
    # still wins during consolidation.
    while os.path.exists(os.path.join(logits_dir, f"step_{step}_dp{dp_rank}.bin")):
        file_path = os.path.join(logits_dir, f"step_{step}_dp{dp_rank}.bin")
        logits_np, batch_indices, position_ids = _read_debug_logits_file(file_path)
        vocab_size = logits_np.shape[-1]
        for i in range(len(batch_indices)):
            if min_position_id is not None and position_ids[i] < min_position_id:
                continue
            key = (batch_indices[i], position_ids[i])
            all_entries.append((batch_indices[i], position_ids[i], logits_np[i]))
            unique_positions.add(key)
        step += 1

    num_files_read = step - start_step

    # Sort by position_id and map to sequential output indices [0..num_steps-1].
    # Position_ids are absolute sequence positions (e.g. 26, 27, 28...) so we
    # cannot use them as array indices directly.
    by_batch = defaultdict(dict)
    for batch_idx, position_id, logits in all_entries:
        by_batch[batch_idx][position_id] = logits

    output = np.zeros((num_steps, batch_size, vocab_size), dtype=np.float32)
    for b in range(batch_size):
        sorted_logits = sorted(by_batch[b].items(), key=lambda x: x[0])
        for t, (_, logits) in enumerate(sorted_logits[:num_steps]):
            output[t, b] = logits

    return torch.from_numpy(output), num_files_read


def _create_online_generate_fn(
    client,
    model_checkpoint,
    tokenizer,
    output_length,
    server_port,
    initial_step: int = 0,
):
    """Create generate function for online serving.
    Reads raw logits from shared memory written by the server.

    initial_step must match the server's _debug_logits_step_counter at the
    point this function is called (e.g. the post-warmup value returned by
    _send_warmup_requests).  Thereafter the client counter advances purely
    via integer arithmetic inside _collect_debug_logits.
    """
    # Use model config's vocab_size (may differ from tokenizer due to padding)
    # This must match the golden cache which uses model output logits
    model_vocab_size = AutoConfig.from_pretrained(model_checkpoint).get_text_config().vocab_size
    # Track global step counter (server counter persists across requests)
    debug_logits_step_counter = [initial_step]

    # Note: Debug logits directory is cleared in run_logit_test_flow() before server startup

    def generate_fn(input_ids):
        prompt_len = len(input_ids[0])

        # Send all prompts in a single batched request so the server
        # processes them together (important for bs>1 to use the
        # warmed-up batched NEFF instead of triggering recompilation)
        response = client.completions.create(
            model=model_checkpoint,
            prompt=input_ids,
            max_tokens=output_length,
            temperature=0.0,
            extra_body={"return_token_ids": True},
        )

        # Extract actual tokens — server may return fewer than output_length
        # (e.g. EOS hit early).  Use actual count for debug logits collection,
        # mirroring the multiturn flow.
        tokens = []
        for choice in sorted(response.choices, key=lambda c: c.index):
            tokens.append(choice.token_ids)
        actual_token_count = len(tokens[0])

        if actual_token_count == 0:
            raise RuntimeError(
                f"Server generated 0 tokens for prompt of length {prompt_len}"
            )

        print(
            f"[generate_fn] prompt_len={prompt_len}, "
            f"actual_tokens={actual_token_count}/{output_length}, "
            f"start_step={debug_logits_step_counter[0]}"
        )

        # Filter out intermediate prefill chunk logits.
        # With segmented prefill each chunk writes a debug file;
        # only the last chunk's logit (at prompt_end - 1) and
        # subsequent decode logits are needed for validation.
        min_position_id = prompt_len - 1

        # Read raw logits from debug logits directory
        start_step = debug_logits_step_counter[0]
        batch_size = len(input_ids)
        logits, num_files_read = _collect_debug_logits(
            actual_token_count,
            start_step=start_step,
            batch_size=batch_size,
            server_port=server_port,
            dp_rank=0,
            timeout=60.0,
            min_position_id=min_position_id,
        )

        debug_logits_step_counter[0] += num_files_read
        logits = logits[:, :, :model_vocab_size]

        tokens = torch.tensor(tokens, dtype=torch.long)  # [batch_size, seq_len]

        # Save artifacts for post-run analysis
        artifact_dir = os.path.join(
            os.path.dirname(_get_debug_logits_dir(server_port)), "artifacts"
        )
        os.makedirs(artifact_dir, exist_ok=True)
        call_idx = debug_logits_step_counter[0]
        torch.save(logits, os.path.join(artifact_dir, f"logits_call{call_idx}.pt"))
        torch.save(tokens, os.path.join(artifact_dir, f"tokens_call{call_idx}.pt"))

        return logits, tokens

    return generate_fn


def _start_online_server(
    final_args, server_port, timeout=600, test_name=None, output_path="./"
):
    """Start vLLM OpenAI server and return client.
    TODO: make the command extendable with final_args
    """
    # Inject debug logits directory into additional_config for test isolation
    logits_dir = _get_debug_logits_dir(server_port)
    additional_config = final_args.get("additional_config", {}).copy()
    neuron_config = additional_config.get("neuron_config", {}).copy()
    neuron_config["debug_logits_dir"] = logits_dir
    additional_config["neuron_config"] = neuron_config

    cmd = [
        "python",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(final_args["model"]),
        "--max-num-seqs",
        str(final_args["max_num_seqs"]),
        "--max-model-len",
        str(final_args["max_model_len"]),
        "--tensor-parallel-size",
        str(final_args["tensor_parallel_size"]),
        "--dtype",
        str(final_args["dtype"]).split(".")[-1],
        "--max-logprobs",
        str(final_args["max_logprobs"]),
        "--logprobs-mode",
        str(final_args.get("logprobs_mode", "raw_logits")),
        "--return-tokens-as-token-ids",
        "--port",
        str(server_port),
    ]
    if not final_args.get("enable_prefix_caching", True):
        cmd.append("--no-enable-prefix-caching")
    if final_args.get("enable_expert_parallel", False):
        cmd.append("--enable-expert-parallel")
    if "max_num_batched_tokens" in final_args:
        cmd.extend(
            ["--max-num-batched-tokens", str(final_args["max_num_batched_tokens"])]
        )
    cmd.extend(["--additional-config", json.dumps(additional_config)])
    if "kv_cache_dtype" in final_args:
        cmd.extend(["--kv-cache-dtype", str(final_args["kv_cache_dtype"])])
    if "hf_overrides" in final_args:
        cmd.extend(["--hf-overrides", json.dumps(final_args["hf_overrides"])])
    if "speculative_config" in final_args:
        cmd.extend(
            ["--speculative-config", json.dumps(final_args["speculative_config"])]
        )
    if final_args.get("async_scheduling", False):
        cmd.append("--async-scheduling")
    elif "async_scheduling" in final_args:
        cmd.append("--no-async-scheduling")
    if "num_gpu_blocks_override" in final_args:
        cmd.extend(
            [
                "--num-gpu-blocks-override",
                str(final_args["num_gpu_blocks_override"]),
            ]
        )
    if "gpu_memory_utilization" in final_args:
        cmd.extend(
            ["--gpu-memory-utilization", str(final_args["gpu_memory_utilization"])]
        )

    print(f"Server command: {' '.join(cmd)}")
    log_dir = os.environ.get("VLLM_NEURON_TEST_LOG_DIR", output_path)
    log_filename = os.path.join(
        log_dir, f"server_out_{test_name}.log" if test_name else "server_out.log"
    )
    with open(log_filename, "w") as log_file:
        log_file.write(f"Command: {' '.join(cmd)}\n\n")
        log_file.flush()
        process = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    client = OpenAI(
        api_key="EMPTY",
        base_url=f"http://localhost:{server_port}/v1",
        timeout=float(timeout),
        max_retries=0,
    )

    poll_interval = 5
    print(f"Waiting for server to start (timeout={timeout}s)...")
    import socket

    for i in range(0, timeout, poll_interval):
        # Check if server process crashed
        exit_code = process.poll()
        if exit_code is not None:
            raise RuntimeError(
                f"Server process exited with code {exit_code}. Check logs: {log_filename}"
            )
        # Use raw socket check first to avoid noisy httpx exception tracebacks
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.settimeout(2)
            sock.connect(("localhost", server_port))
            sock.close()
            # Port is open — now verify the server is actually ready
            client.models.list()
            print(f"Server ready after ~{i + poll_interval}s")
            client.max_retries = 2
            return process, client
        except (socket.error, Exception):
            if (i + poll_interval) % 30 == 0:
                print(f"  Still waiting... {i + poll_interval}/{timeout}s")
            time.sleep(poll_interval)
        finally:
            sock.close()

    process.kill()
    raise RuntimeError(f"Server failed to start within {timeout}s")


def _create_llm(final_args):
    """Create vLLM instance from final args dict."""
    return LLM(**final_args)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run logit validation test flow")
    parser.add_argument("--model-id", required=True, help="Model ID")
    parser.add_argument(
        "--prompts", nargs="+", default=["In the field of machine learning,"]
    )
    parser.add_argument("--output-length", type=int, default=16)
    parser.add_argument("--shared-storage", default=None)
    parser.add_argument("--test-two-way", action="store_true")
    parser.add_argument("--test-multi-prompt", action="store_true")
    parser.add_argument("--use-offline-serving", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--server-timeout", type=int, default=600)
    parser.add_argument("--test-name", default=None)
    parser.add_argument(
        "--output-path", default="./", help="Directory for output files"
    )
    parser.add_argument(
        "--vllm-args",
        type=json.loads,
        default={},
        help="vLLM args as JSON dict. "
        'Example: --vllm-args \'{"tensor_parallel_size": 8, '
        '"additional_config": {"neuron_config": {"on_device_sampling_config": {"all_greedy": true}}}}\'',
    )
    args = parser.parse_args()

    cli_vllm_args = _deep_merge(DEFAULT_VLLM_ARGS, args.vllm_args)

    results = run_logit_test_flow(
        model_id=args.model_id,
        prompts=args.prompts,
        vllm_args=cli_vllm_args,
        output_length=args.output_length,
        shared_storage_dir=args.shared_storage,
        test_two_way=args.test_two_way,
        test_multi_prompt=args.test_multi_prompt,
        use_offline_serving=args.use_offline_serving,
        server_port=args.port,
        server_timeout=args.server_timeout,
        test_name=args.test_name,
        output_path=args.output_path,
    )

    all_passed = all(results.values())
    print(f"\nOverall: {'PASSED' if all_passed else 'FAILED'}")
    exit(0 if all_passed else 1)
