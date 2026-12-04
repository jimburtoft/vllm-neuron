# SPDX-License-Identifier: Apache-2.0
"""Server management utilities for online vLLM serving tests.

This module provides utilities for creating generation functions that communicate
with vLLM OpenAI-compatible servers. Debug logits directory management is handled
automatically.

Example:
    >>> from test.vllm_neuron.utils.server_utils import create_online_generate_fn
    >>>
    >>> # Create generate function
    >>> generate_fn = create_online_generate_fn(
    ...     "http://localhost:8000", 'meta-llama/Llama-3.2-1B', tokenizer, output_length=16, server_port=8000
    ... )
    >>>
    >>> # Use generate_fn in validation...
"""

import glob
import json
import logging
import os
import shlex
import shutil
import time
from collections import defaultdict

import numpy as np
import torch
from openai import OpenAI
from transformers import AutoConfig

logger = logging.getLogger(__name__)

# Debug logits base directory (uses shared memory for fast I/O)
DEBUG_LOGITS_BASE = "/dev/shm/vllm_debug_logits"


def _get_debug_logits_dir(server_port: int) -> str:
    """Get port-specific debug logits directory for test isolation."""
    return os.path.join(DEBUG_LOGITS_BASE, f"port_{server_port}")


def _clear_debug_logits(server_port: int):
    """Clear port-specific debug logits directory."""
    logits_dir = _get_debug_logits_dir(server_port)
    if os.path.exists(logits_dir):
        shutil.rmtree(logits_dir)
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

    Args:
        num_steps: Expected number of generation steps (output_length)
        start_step: Starting step number (server step counter persists across requests)
        batch_size: Expected batch size (number of requests)
        server_port: Server port for directory isolation
        dp_rank: Data parallel rank to read from
        timeout: Max seconds to wait for files
        min_position_id: If set, discard entries before this absolute sequence
            position. For segmented prefill, this is ``prompt_len - 1`` so
            intermediate chunk logits are ignored while the final prefill logit
            is kept as generation step 0.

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

    # The synchronous completion call has returned, so any immediately present
    # trailing files belong to this request. Drain them to keep the next request's
    # client-side step counter aligned with the server's monotonic counter. Read
    # these files too so a later duplicate still wins during consolidation.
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

    # Group by batch_idx and position_id. Duplicate positions can appear when
    # prefill/decode debug rows overlap; one logit per position is the validation
    # contract.
    by_batch = defaultdict(dict)
    for batch_idx, position_id, logits in all_entries:
        by_batch[batch_idx][position_id] = logits

    # Build output tensor [num_steps, batch_size, vocab_size]
    # Each batch's logits are sorted by position_id to get correct temporal order
    output = np.zeros((num_steps, batch_size, vocab_size), dtype=np.float32)
    for b in range(batch_size):
        sorted_logits = sorted(by_batch[b].items(), key=lambda x: x[0])
        for t, (_, logits) in enumerate(sorted_logits[:num_steps]):
            output[t, b] = logits

    return torch.from_numpy(output), num_files_read


def _collect_debug_logits_multi_dp(
    num_steps: int,
    start_steps: list[int],
    batch_size: int,
    server_port: int,
    dp_size: int,
    timeout: float = 60.0,
    min_position_id: int | None = None,
) -> tuple[torch.Tensor, list[int]]:
    """Collect debug logits from all DP ranks and merge by global batch_idx.

    When batch items are distributed across DP ranks, each rank writes files
    with the global batch_idx from the request ID. This function reads from
    all ranks and assembles a single [num_steps, batch_size, vocab] tensor.

    Args:
        num_steps: Expected number of generation steps per batch item.
        start_steps: Per-rank starting step counters (list of length dp_size).
        batch_size: Total batch size across all DP ranks.
        server_port: Server port for directory isolation.
        dp_size: Number of DP ranks.
        timeout: Max seconds to wait for all files.
        min_position_id: Discard entries before this position.

    Returns:
        Tuple of (logits tensor [num_steps, batch_size, vocab_size],
                  list of num_files_read per rank).
    """
    logits_dir = _get_debug_logits_dir(server_port)
    start_time = time.time()

    all_entries = []  # (batch_idx, position_id, logits)
    unique_positions: set[tuple[int, int]] = set()
    expected_total = num_steps * batch_size
    vocab_size = None
    steps = list(start_steps)  # mutable copy

    while len(unique_positions) < expected_total:
        elapsed = time.time() - start_time
        if elapsed > timeout:
            available = glob.glob(os.path.join(logits_dir, "*.bin"))
            raise RuntimeError(
                f"Timed out after {timeout}s collecting multi-DP logits. "
                f"Collected {len(unique_positions)}/{expected_total} unique "
                f"positions from {len(all_entries)} entries.\n"
                f"steps={steps}, start_steps={start_steps}\n"
                f"Available files: {available}"
            )

        found_any = False
        for dp_rank in range(dp_size):
            file_path = os.path.join(
                logits_dir, f"step_{steps[dp_rank]}_dp{dp_rank}.bin"
            )
            if os.path.exists(file_path):
                found_any = True
                logits_np, batch_indices, position_ids = _read_debug_logits_file(
                    file_path
                )
                vocab_size = logits_np.shape[-1]

                for i in range(len(batch_indices)):
                    if (
                        min_position_id is not None
                        and position_ids[i] < min_position_id
                    ):
                        continue
                    key = (batch_indices[i], position_ids[i])
                    all_entries.append(
                        (batch_indices[i], position_ids[i], logits_np[i])
                    )
                    unique_positions.add(key)
                steps[dp_rank] += 1

        if not found_any:
            time.sleep(0.01)

    # Drain any trailing files
    for dp_rank in range(dp_size):
        while os.path.exists(
            os.path.join(logits_dir, f"step_{steps[dp_rank]}_dp{dp_rank}.bin")
        ):
            file_path = os.path.join(
                logits_dir, f"step_{steps[dp_rank]}_dp{dp_rank}.bin"
            )
            logits_np, batch_indices, position_ids = _read_debug_logits_file(file_path)
            vocab_size = logits_np.shape[-1]
            for i in range(len(batch_indices)):
                if min_position_id is not None and position_ids[i] < min_position_id:
                    continue
                key = (batch_indices[i], position_ids[i])
                all_entries.append((batch_indices[i], position_ids[i], logits_np[i]))
                unique_positions.add(key)
            steps[dp_rank] += 1

    num_files_per_rank = [steps[r] - start_steps[r] for r in range(dp_size)]

    by_batch = defaultdict(dict)
    for batch_idx, position_id, logits in all_entries:
        by_batch[batch_idx][position_id] = logits

    output = np.zeros((num_steps, batch_size, vocab_size), dtype=np.float32)
    for b in range(batch_size):
        sorted_logits = sorted(by_batch[b].items(), key=lambda x: x[0])
        for t, (_, logits) in enumerate(sorted_logits[:num_steps]):
            output[t, b] = logits

    return torch.from_numpy(output), num_files_per_rank


def build_vllm_serve_cmd(final_args: dict) -> str:
    """Build a ``vllm serve`` command string for the ``start_server`` harness.

    Emits each served flag from the test's args dict. ``--port`` and the debug
    logits dir are intentionally omitted — ``start_server`` supplies both itself.
    """
    parts = [
        # Quote the model path: start_server runs the command through shlex.split,
        # so a path containing a space must stay a single argv token.
        f"vllm serve {shlex.quote(str(final_args['model']))}",
        f"--max-num-seqs {final_args['max_num_seqs']}",
        f"--max-model-len {final_args['max_model_len']}",
        f"--tensor-parallel-size {final_args['tensor_parallel_size']}",
        f"--dtype {str(final_args['dtype']).split('.')[-1]}",
        f"--max-logprobs {final_args['max_logprobs']}",
        f"--logprobs-mode {final_args.get('logprobs_mode', 'raw_logits')}",
        "--return-tokens-as-token-ids",
    ]
    if not final_args.get("enable_prefix_caching", True):
        parts.append("--no-enable-prefix-caching")
    if final_args.get("enable_expert_parallel", False):
        parts.append("--enable-expert-parallel")
    if "max_num_batched_tokens" in final_args:
        parts.append(f"--max-num-batched-tokens {final_args['max_num_batched_tokens']}")
    # JSON args are single-quoted so the shell passes each as one literal arg.
    additional_config = final_args.get("additional_config", {})
    parts.append(f"--additional-config '{json.dumps(additional_config)}'")
    if "kv_cache_dtype" in final_args:
        parts.append(f"--kv-cache-dtype {final_args['kv_cache_dtype']}")
    if "hf_overrides" in final_args:
        parts.append(f"--hf-overrides '{json.dumps(final_args['hf_overrides'])}'")
    if "speculative_config" in final_args:
        parts.append(
            f"--speculative-config '{json.dumps(final_args['speculative_config'])}'"
        )
    if final_args.get("async_scheduling", False):
        parts.append("--async-scheduling")
    elif "async_scheduling" in final_args:
        parts.append("--no-async-scheduling")
    if "num_gpu_blocks_override" in final_args:
        parts.append(
            f"--num-gpu-blocks-override {final_args['num_gpu_blocks_override']}"
        )
    if "gpu_memory_utilization" in final_args:
        parts.append(f"--gpu-memory-utilization {final_args['gpu_memory_utilization']}")
    return " ".join(parts)


def engine_request_counts(base_url: str) -> dict[str, float]:
    """Per-engine served-request counts from ``vllm:request_success_total``.

    ``vllm:request_success`` is vLLM's per-finished-request counter; the
    pinned vLLM's Prometheus logger labels every series with
    ``engine=<index>`` (``labelnames = ["model_name", "engine"]`` in
    ``v1/metrics/loggers.py``), which is what distinguishes replicas under
    ``--data-parallel-size > 1``. Callers should assert the returned dict is
    non-empty so a metric or label rename at a future pin fails loudly
    instead of producing a garbled engine key.
    """
    import requests

    metrics = requests.get(f"{base_url}/metrics", timeout=30).text
    counts: dict[str, float] = {}
    for line in metrics.splitlines():
        if not line.startswith("vllm:request_success_total"):
            continue
        # Skip series without the engine label: without this, the split
        # below would collapse every series into one garbled key and the
        # caller's non-empty assert could not catch a label rename.
        if 'engine="' not in line:
            continue
        engine = line.split('engine="', 1)[-1].split('"', 1)[0]
        counts[engine] = counts.get(engine, 0.0) + float(line.rsplit(" ", 1)[-1])
    return counts


def create_online_generate_fn(
    base_url: str,
    model_checkpoint: str,
    tokenizer,
    output_length: int,
    server_port: int,
    step_counter: "list[int] | None" = None,
    initial_step: int = 0,
    collect_timeout: float = 60.0,
    dp_size: int = 1,
):
    """Create generate function for online serving.

    The returned function calls the OpenAI API and reads raw logits from shared
    memory written by the server. Step counter is tracked internally across calls.

    Args:
        base_url: Server base URL (e.g., "http://localhost:8000")
        model_checkpoint: Model checkpoint path or ID
        tokenizer: HuggingFace tokenizer
        output_length: Number of tokens to generate
        server_port: Server port (used for debug logits directory)
        step_counter: Optional single-element list holding the server-side debug
            logits step counter. Defaults to ``None``, in which case each
            generate_fn owns a fresh internal ``[initial_step]``. Pass a shared list to
            persist the counter ACROSS multiple generate_fn instances, e.g. a
            multi-turn conversation where each turn builds a new generate_fn but
            the server keeps incrementing the same debug-logits step index. The list is
            mutated in place (counter advances by the number of debug files read).
            With ``dp_size > 1`` the list must hold one counter per DP rank.
        initial_step: Server-side step counter to start reading from. Callers
            that issue warm-up requests before validation should pass the
            post-warmup counter value (see ``send_warmup_requests``). Only used
            when ``step_counter`` is None.
        collect_timeout: Per-request timeout (seconds) passed to
            ``_collect_debug_logits`` when waiting for the server to flush debug
            logit files. Defaults to ``60.0``; multi-turn callers with long
            contexts (tens of thousands of prompt tokens) raise it to ``120.0``.
        dp_size: Replica data-parallel size of the server. When > 1, each
            engine writes its own ``step_*_dp{index}.bin`` stream (keyed by
            ``data_parallel_index``) and the internal DP load balancer decides
            which engine serves each request, so logits are collected from ALL
            ranks and merged by the global batch_idx encoded in the request ID
            (same mechanism as ``di_utils.create_di_debug_logits_generate_fn``).

    Returns:
        A generate_fn(input_ids) that returns (logits, tokens) tuple.
        - logits: torch.Tensor of shape [num_steps, batch_size, vocab_size]
        - tokens: torch.Tensor of shape [batch_size, seq_len] (device's actual sampled tokens)

    Example:
        >>> generate_fn = create_online_generate_fn("http://localhost:8000", 'meta-llama/Llama-3.2-1B', tokenizer, 16, 8000)
        >>> logits, tokens = generate_fn([[1, 2, 3], [4, 5, 6]])  # batch of 2 prompts
    """
    # Create OpenAI client
    client = OpenAI(
        api_key="EMPTY",
        base_url=f"{base_url}/v1",
        timeout=float(1800),
    )

    # Use model config's vocab_size (may differ from tokenizer due to padding)
    # This must match the golden cache which uses model output logits
    model_vocab_size = AutoConfig.from_pretrained(model_checkpoint).get_text_config().vocab_size
    # Multi-turn passes a shared counter so the debug step index stays in sync
    # across turns; otherwise use a fresh [initial_step] per rank.
    if step_counter is not None:
        if len(step_counter) != dp_size:
            raise ValueError(
                f"step_counter must hold one counter per DP rank: "
                f"got {len(step_counter)} counters for dp_size={dp_size}"
            )
        debug_logits_step_counter = step_counter
    else:
        debug_logits_step_counter = [initial_step] * dp_size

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

        # Get tokens from API response (device's actual sampled tokens)
        tokens = []
        for choice in sorted(response.choices, key=lambda c: c.index):
            tokens.append(choice.token_ids)
        actual_token_count = len(tokens[0])
        if actual_token_count == 0:
            raise RuntimeError(
                f"Server generated 0 tokens for prompt of length {prompt_len}"
            )

        logger.debug(
            "[generate_fn] prompt_len=%d, actual_tokens=%d/%d, start_step=%d",
            prompt_len,
            actual_token_count,
            output_length,
            debug_logits_step_counter[0],
        )

        # Read raw logits from debug logits directory. Segmented/chunked prefill
        # may write intermediate debug logits before the final prompt position;
        # validation wants the final prefill logit plus decode logits.
        batch_size = len(input_ids)
        if dp_size <= 1:
            logits, num_files_read = _collect_debug_logits(
                actual_token_count,
                start_step=debug_logits_step_counter[0],
                batch_size=batch_size,
                server_port=server_port,
                dp_rank=0,
                timeout=collect_timeout,
                min_position_id=prompt_len - 1,
            )
            debug_logits_step_counter[0] += num_files_read
        else:
            logits, num_files_per_rank = _collect_debug_logits_multi_dp(
                actual_token_count,
                start_steps=list(debug_logits_step_counter),
                batch_size=batch_size,
                server_port=server_port,
                dp_size=dp_size,
                timeout=collect_timeout,
                min_position_id=prompt_len - 1,
            )
            for rank in range(dp_size):
                debug_logits_step_counter[rank] += num_files_per_rank[rank]
        logits = logits[:, :, :model_vocab_size]

        tokens = torch.tensor(tokens, dtype=torch.long)  # [batch_size, seq_len]

        return logits, tokens

    return generate_fn


def _collect_jf_debug_logits(
    actual_token_count: int,
    start_step: int,
    server_port: int,
    prompt_len: int,
    dp_rank: int = 0,
    timeout: float = 120.0,
) -> tuple[list[dict], int]:
    """Collect logits from truly-sampled tokens (i.e. not including JF tokens).


    Collector aligns logits by write order:
    the worker's per-request debug position counter increments by exactly
    one per written logit, so ``position_id`` is strictly increasing across
    genuine decisions even though its absolute value drifts low on JF steps.
    Sorting on ``position_id`` recovers the true decision order, and
    (``step_{N}_dp{rank}.jf.json``) maps each decision
    onto its index in the realized output token stream.

    Args:
        actual_token_count: Length of the realized output token stream
        start_step: Server-side debug-logits step counter to start reading from.

    Returns:
        Tuple of ``(decisions, num_files_read)`` where ``decisions`` is a list
        (in output order) of dicts with keys:
            - ``output_idx``: index into the realized token stream that this
              logit predicts (for JF steps, the bonus token's index).
            - ``jf_width``: number of grammar-forced JF tokens preceding this
              decision's bonus (0 for a normal decode/prefill step).
            - ``logits``: raw ``float32`` logit vector (numpy) for the position.
    """

    logits_dir = _get_debug_logits_dir(server_port)
    min_position_id = prompt_len - 1
    start_time = time.time()

    # (position_id, jf_width, logits) per genuine decision, unordered.
    raw_decisions: list[tuple[int, int, np.ndarray]] = []
    emitted = 0
    step = start_step

    while emitted < actual_token_count:
        bin_path = os.path.join(logits_dir, f"step_{step}_dp{dp_rank}.bin")
        while not os.path.exists(bin_path):
            if time.time() - start_time > timeout:
                available = glob.glob(os.path.join(logits_dir, "*.bin"))
                raise RuntimeError(
                    f"JF debug logits file not written by worker: {bin_path}\n"
                    f"Timed out after {timeout}s. Emitted {emitted}/"
                    f"{actual_token_count} tokens from {len(raw_decisions)} "
                    f"genuine decisions.\nAvailable files: {available}\n"
                    f"Ensure debug_logits_dir is set in "
                    f"additional_config.neuron_config"
                )
            time.sleep(0.01)

        logits_np, batch_indices, position_ids = _read_debug_logits_file(bin_path)
        widths = _read_jf_sidecar(logits_dir, step, dp_rank)

        # emitted accumulates width+1 per row, so >1 request per step would
        # inflate it past actual_token_count. This collector is single-request.
        distinct_reqs = len(set(batch_indices))
        assert distinct_reqs <= 1, (
            f"_collect_jf_debug_logits supports batch_size=1 only "
            f"(received {distinct_reqs} distinct requests)"
        )

        for i in range(len(batch_indices)):
            if position_ids[i] < min_position_id:
                continue
            width = int(widths.get(str(batch_indices[i]), 0))
            raw_decisions.append((position_ids[i], width, logits_np[i]))
            emitted += width + 1

        step += 1

    num_files_read = step - start_step

    # Order by position_id (== sampled write order) and assign each
    # decision its output-token index by walking the realized stream.
    raw_decisions.sort(key=lambda d: d[0])
    decisions: list[dict] = []
    run = 0
    for position_id, width, logits in raw_decisions:
        decisions.append(
            {
                "output_idx": run + width,
                "jf_width": width,
                "position_id": int(position_id),
                "logits": logits,
            }
        )
        run += width + 1

    return decisions, num_files_read


def _read_jf_sidecar(logits_dir: str, step: int, dp_rank: int) -> dict:
    """Read a JF-width files"""
    jf_path = os.path.join(logits_dir, f"step_{step}_dp{dp_rank}.jf.json")
    if not os.path.exists(jf_path):
        return {}
    with open(jf_path) as f:
        return json.load(f)


def create_online_jf_generate_fn(
    base_url: str,
    model_checkpoint: str,
    output_length: int,
    server_port: int,
    regex: str,
    step_counter: "list[int] | None" = None,
    collect_timeout: float = 120.0,
    served_model: "str | None" = None,
):
    """Create a jump-forward-aware online generate function (batch_size=1) for logit tests.

    Args Explained:
        regex: Regex to constrain generation with (drives JF firing).
        step_counter: Optional single-element list holding the server-side debug
            step counter, shared across calls so sequential prompts stay aligned.
            Defaults to a fresh ``[0]``.

    Returns:
        A ``generate_fn(input_ids)`` (``input_ids`` a length-1 list of token-id
        lists) returning a dict with keys:
            - ``realized_tokens``: list[int] of generated token ids.
            - ``decisions``: list of per-step dicts (see
              ``_collect_jf_debug_logits``); ``logits`` trimmed to the model
              vocab size.
            - ``text``: the completion text (for regex assertions).
    """

    client = OpenAI(api_key="EMPTY", base_url=f"{base_url}/v1", timeout=float(1800))
    model_vocab_size = AutoConfig.from_pretrained(model_checkpoint).get_text_config().vocab_size
    request_model = served_model if served_model is not None else model_checkpoint
    debug_logits_step_counter = step_counter if step_counter is not None else [0]

    def generate_fn(input_ids):
        assert len(input_ids) == 1, (
            "create_online_jf_generate_fn supports batch_size=1 only "
            f"(got {len(input_ids)} prompts)"
        )
        prompt_len = len(input_ids[0])

        response = client.completions.create(
            model=request_model,
            prompt=input_ids,
            max_tokens=output_length,
            temperature=0.0,
            extra_body={
                "return_token_ids": True,
                "structured_outputs": {"regex": regex},
            },
        )
        choice = response.choices[0]
        realized_tokens = list(choice.token_ids)
        actual_token_count = len(realized_tokens)
        if actual_token_count == 0:
            raise RuntimeError(
                f"Server generated 0 tokens for prompt of length {prompt_len}"
            )

        start_step = debug_logits_step_counter[0]
        decisions, num_files_read = _collect_jf_debug_logits(
            actual_token_count,
            start_step=start_step,
            server_port=server_port,
            prompt_len=prompt_len,
            dp_rank=0,
            timeout=collect_timeout,
        )
        debug_logits_step_counter[0] += num_files_read

        for d in decisions:
            d["logits"] = d["logits"][:model_vocab_size]

        logger.debug(
            "[jf_generate_fn] prompt_len=%d, realized_tokens=%d, decisions=%d, "
            "jf_firings=%d, start_step=%d",
            prompt_len,
            actual_token_count,
            len(decisions),
            sum(1 for d in decisions if d["jf_width"] > 0),
            start_step,
        )

        return {
            "realized_tokens": realized_tokens,
            "decisions": decisions,
            "text": choice.text,
        }

    return generate_fn


def _await_quiescent_next_step(
    logits_dir: str,
    dp_rank: int = 0,
    stable_for: float = 0.5,
    timeout: float = 30.0,
    poll_interval: float = 0.02,
) -> int:
    """Return the server's next debug-logit step once the flush has quiesced.

    The completion HTTP call returns when generation finishes, but the worker
    writes its debug-logit files asynchronously, so the highest ``step_*`` file
    may still be climbing for a few ms after the response. Scanning
    ``max(present) + 1`` immediately can undercount by one (or more), which
    misaligns the client-side step counter against the server's monotonic
    counter. This polls the directory until the maximum step number is stable
    for ``stable_for`` seconds, then returns that maximum plus one.

    Args:
        logits_dir: Directory the server writes ``step_<n>_dp<rank>.bin`` to.
        dp_rank: Data-parallel rank whose files to scan.
        stable_for: Seconds the max step must stay unchanged to be considered
            settled.
        timeout: Max seconds to wait before returning the best value seen.
        poll_interval: Seconds between directory scans.

    Returns:
        The step number the next server-written file will use (``0`` if no
        warmup files were produced).

    Example:
        >>> _await_quiescent_next_step("/dev/shm/vllm_debug_logits/port_8000")
        1197
    """
    pattern = os.path.join(logits_dir, f"step_*_dp{dp_rank}.bin")

    def _max_step() -> int:
        files = glob.glob(pattern)
        if not files:
            return -1
        return max(int(os.path.basename(f).split("_")[1]) for f in files)

    start_time = time.time()
    last_max = _max_step()
    stable_since = time.time()
    while True:
        time.sleep(poll_interval)
        current_max = _max_step()
        if current_max != last_max:
            last_max = current_max
            stable_since = time.time()
        elif time.time() - stable_since >= stable_for:
            break
        if time.time() - start_time > timeout:
            break
    return last_max + 1


def send_warmup_requests(
    base_url: str,
    model_checkpoint: str,
    tokenizer,
    warmup_prompts: list,
    warmup_decode_length: int,
    server_port: int,
) -> int:
    """Send warm-up requests to fill the KV cache before validation.

    Fire-and-forget — no logit collection or HF comparison. Used by tests that
    need to churn the KV cache (e.g. eviction/non-contiguous block scenarios)
    before the actual validation requests.

    Debug logit files written during warm-up are wiped on exit so validation
    reads only files written by the real requests. Returns the server's next
    step counter so the caller can pass it as ``initial_step`` to
    :func:`create_online_generate_fn`.
    """
    client = OpenAI(
        api_key="EMPTY",
        base_url=f"{base_url}/v1",
        timeout=float(1800),
    )
    logits_dir = _get_debug_logits_dir(server_port)

    for i, prompt in enumerate(warmup_prompts):
        input_ids = tokenizer.encode(prompt, add_special_tokens=False)
        print(
            f"[Warmup] Request {i + 1}/{len(warmup_prompts)}: "
            f"{len(input_ids)} prompt tokens, decode {warmup_decode_length}"
        )
        response = client.completions.create(
            model=model_checkpoint,
            prompt=[input_ids],
            max_tokens=warmup_decode_length,
            temperature=0.0,
        )
        actual_tokens = (
            response.usage.completion_tokens if response.usage else "unknown"
        )
        print(f"[Warmup] Request {i + 1}: generated {actual_tokens} tokens")

    # The completion call returns when generation finishes, but the worker
    # flushes its final debug-logit file(s) asynchronously — the last file can
    # land on disk a few ms after the HTTP response. Snapshotting
    # ``max(present) + 1`` immediately can miss that final file and seed the
    # counter one step too low, so the first real request collects against a
    # filename the server has already passed and the collector times out. Fence
    # on quiescence before snapshotting.
    next_step = _await_quiescent_next_step(logits_dir)
    for f in glob.glob(os.path.join(logits_dir, "*.bin")):
        os.remove(f)
    return next_step
