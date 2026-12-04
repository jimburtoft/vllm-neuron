# SPDX-License-Identifier: Apache-2.0
"""Gemma4-E4B-it BF16 End-to-End Logit Validation Tests.

Follows the Gemma4-31B test (feat/gemma4-neuron-staging) and the start_server /
get_goldens_with_cache / multi_prompt_logit_validation pattern of the other
dense models.

Grid:
- Model: google/gemma-4-E4B-it (BF16 text decoder with per-layer input
  embeddings and KV sharing; the vision and audio towers are not loaded, and
  --limit-mm-per-prompt disables the multimodal inputs)
- Batch sizes: 1
- Tensor parallel sizes: 1, 2 (8 query heads; TP 4 is possible, TP 8 is not)
- Sequence lengths: 128 ... 8192

Set GEMMA4_E4B_CHECKPOINT to a local copy of the checkpoint to skip the
download.

Select subsets with markers:
    pytest test/models/gemma4/gemma4_e4b/bf16/e2e/test_logits.py -m "tp1 and seq1024"
Run all:
    pytest test/models/gemma4/gemma4_e4b/bf16/e2e/test_logits.py -v
"""

import os
import random

import pytest
import torch
from transformers import AutoConfig, AutoTokenizer

from test.utils.simple_server import get_log_dir, start_server
from test.utils.storage import get_model_checkpoint
from test.vllm_neuron.utils.logit_test_utils import (
    create_offline_vllm_generate_fn,
    get_goldens_with_cache,
)
from test.vllm_neuron.utils.server_utils import create_online_generate_fn
from test.vllm_neuron.utils.test_prompts import PROMPTS_2
from vllm import LLM
from vllm_neuron.accuracy.logit_validation import (
    DEFAULT_AGGREGATE_CONFIG,
    multi_prompt_logit_validation,
)

GEMMA4_E4B_MODEL_ID = "google/gemma-4-E4B-it"
_NO_MM = '{"image":0,"video":0,"audio":0}'

# Online (CPU-sampling) tolerance map, the same as Gemma4-31B.
ONLINE_TOL_MAP = {
    "5": (1e-5, 0.025),
    "50": (1e-5, 0.02),
    "1000": (1e-5, 0.03),
    "all": (1e-5, 0.05),
}

# On-device sampling (ODS) tolerance map, the same as Gemma4-31B and the dense
# qwen3 ports. Gemma4's final logits are soft-capped (tanh(x/30)*30).
ODS_TOL_MAP = {
    "5": (1e-5, 0.025),
    "50": (1e-5, 0.04),
    "1000": (1e-5, 0.06),
    "all": (1e-5, 0.065),
}

# Three-way aggregate acceptance, the same as Gemma4-31B: the Gemma4 bf16 CPU
# reference is itself far from fp32 at a few generation steps, so only the
# sigma-ratio cutoff is relaxed (default 1.0).
GEMMA4_AGGREGATE_CONFIG = {
    **DEFAULT_AGGREGATE_CONFIG,
    "agg_sigma_ratio_threshold": 1.25,
}

RANDOM_SEED = 42


@pytest.fixture(autouse=True)
def set_random_seeds():
    torch.manual_seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(GEMMA4_E4B_MODEL_ID, id="gemma4-e4b", marks=pytest.mark.gemma4_e4b)
    ],
)
def model_id(request):
    return request.param


@pytest.fixture(
    scope="module", params=[pytest.param(1, id="bs1", marks=pytest.mark.bs1)]
)
def max_num_seqs(request):
    return request.param


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(1, id="tp1", marks=pytest.mark.tp1),
        pytest.param(2, id="tp2", marks=pytest.mark.tp2),
    ],
)
def tp_size(request):
    return request.param


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(128, id="seq128", marks=pytest.mark.seq128),
        pytest.param(256, id="seq256", marks=pytest.mark.seq256),
        pytest.param(1024, id="seq1024", marks=pytest.mark.seq1024),
        pytest.param(2048, id="seq2048", marks=pytest.mark.seq2048),
        pytest.param(8192, id="seq8192", marks=pytest.mark.seq8192),
    ],
)
def seq_len(request):
    return request.param


pytestmark = [pytest.mark.full_model_test, pytest.mark.gemma4]


def _checkpoint(model_id: str) -> str:
    """The checkpoint dir: GEMMA4_E4B_CHECKPOINT when set, else the resolver."""
    local = os.environ.get("GEMMA4_E4B_CHECKPOINT")
    if local:
        return local
    return get_model_checkpoint(model_id)


def _setup(model_id):
    model_checkpoint = _checkpoint(model_id)
    model_config = AutoConfig.from_pretrained(model_checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model_checkpoint, model_config, tokenizer


# At TP 1 the weights take 15.15 GiB of the 24 GiB of a logical core (the
# per-layer embedding table alone is 5.6 GiB). The compile-time HBM check of the
# decode graph counts the KV pool three times: as an input, as an output, and
# as a scratch copy of a pooled buffer. The default KV pool does not fit, and
# 12288 blocks (3 GiB, 24.15 GB in total) also fails. 10240 blocks (2.5 GiB) fit.
# The block count gives this size only at block size 16, so set the block size too.
_TP1_KV_BLOCKS = 10240
_TP1_BLOCK_SIZE = 16


def _kv_pool_args(tp_size: int) -> str:
    if tp_size != 1:
        return ""
    return f"--block-size {_TP1_BLOCK_SIZE} --num-gpu-blocks-override {_TP1_KV_BLOCKS}"


def _neuron_config(seq_len, max_num_seqs, ods: bool):
    ods_cfg = '{"all_greedy": true}' if ods else "null"
    return f"""'{{
                "neuron_config": {{
                    "quantization": "bf16",
                    "on_device_sampling_config": {ods_cfg},
                    "num_batched_tokens_buckets": [{seq_len}],
                    "num_seqs_buckets": [{max_num_seqs}]
                }}
            }}'"""


def _validate(generate_fn, cached_goldens, max_num_seqs, tol_map):
    prompts_input_ids = [
        [list(ids) for ids in prompt] for prompt in cached_goldens["input_ids"]
    ]
    return multi_prompt_logit_validation(
        prompts_input_ids=prompts_input_ids,
        generate_fn=generate_fn,
        prompts_expected_logits=cached_goldens["dtype_logits"],
        prompts_baseline_logits=cached_goldens["fp32_logits"],
        colorize=True,
        replicate_to_batch_size=max_num_seqs,
        tol_map=tol_map,
        aggregate_config=GEMMA4_AGGREGATE_CONFIG,
    )


def _goldens(model_id, model_checkpoint, model_config, tokenizer):
    return get_goldens_with_cache(
        model_id, model_checkpoint, model_config, tokenizer, PROMPTS_2, output_length=16
    )


# ============================================================================
# Online Serving Tests (On-Device Sampling)
# ============================================================================


@pytest.mark.online_serving
@pytest.mark.on_device_sampling
@pytest.mark.multi_prompt
@pytest.mark.timeout(7200)
def test_online_multi_prompt_logit_validation(
    model_id, max_num_seqs, tp_size, seq_len, request
):
    """Validate logits across multiple prompts in online mode with ODS."""
    model_checkpoint, model_config, tokenizer = _setup(model_id)
    cached_goldens = _goldens(model_id, model_checkpoint, model_config, tokenizer)

    server = start_server(
        f"""
        vllm serve {model_checkpoint}
            --dtype bfloat16
            --max-model-len {seq_len}
            --max-num-batched-tokens {seq_len}
            --tensor-parallel-size {tp_size}
            {_kv_pool_args(tp_size)}
            --max-num-seqs {max_num_seqs}
            --return-tokens-as-token-ids
            --no-enable-prefix-caching
            --limit-mm-per-prompt '{_NO_MM}'
            --additional-config {_neuron_config(seq_len, max_num_seqs, ods=True)}
        """,
        timeout=3600,
        log_file=f"{get_log_dir()}/vllm_server_{request.node.name}.txt",
        debug_logits=True,
    )
    port = int(server.base_url.split(":")[-1])
    try:
        generate_fn = create_online_generate_fn(
            server.base_url, model_checkpoint, tokenizer, 16, port
        )
        result = _validate(generate_fn, cached_goldens, max_num_seqs, ODS_TOL_MAP)
        assert result.passed, "Online multi-prompt logit validation failed"
    finally:
        server.stop()


# ============================================================================
# Sanity Tests -- Offline Serving and CPU sampling
# Minimal config: seq_len=1024, TP=1, bs=1
# ============================================================================

_SANITY_SEQ_LEN = 1024
_SANITY_TP_SIZE = int(os.environ.get("GEMMA4_E4B_SANITY_TP", "1"))
_SANITY_BATCH_SIZE = 1


@pytest.mark.offline_serving
@pytest.mark.on_device_sampling
def test_offline(request):
    """Sanity test for offline serving with on-device sampling."""
    model_checkpoint, model_config, tokenizer = _setup(GEMMA4_E4B_MODEL_ID)
    cached_goldens = _goldens(
        GEMMA4_E4B_MODEL_ID, model_checkpoint, model_config, tokenizer
    )

    llm = LLM(
        model=model_checkpoint,
        dtype="bfloat16",
        max_model_len=_SANITY_SEQ_LEN,
        max_num_batched_tokens=_SANITY_SEQ_LEN,
        tensor_parallel_size=_SANITY_TP_SIZE,
        max_logprobs=-1,
        logprobs_mode="raw_logits",
        max_num_seqs=_SANITY_BATCH_SIZE,
        enable_prefix_caching=False,
        async_scheduling=False,
        limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0},
        num_gpu_blocks_override=_TP1_KV_BLOCKS if _SANITY_TP_SIZE == 1 else None,
        block_size=_TP1_BLOCK_SIZE if _SANITY_TP_SIZE == 1 else None,
        additional_config={
            "neuron_config": {
                "quantization": "bf16",
                "on_device_sampling_config": {"all_greedy": True},
                "num_batched_tokens_buckets": [_SANITY_SEQ_LEN],
                "num_seqs_buckets": [_SANITY_BATCH_SIZE],
            }
        },
    )
    try:
        generate_fn = create_offline_vllm_generate_fn(llm, 16)
        result = _validate(generate_fn, cached_goldens, _SANITY_BATCH_SIZE, ODS_TOL_MAP)
        assert result.passed, "Offline ODS sanity test failed"
    finally:
        llm.llm_engine.engine_core.shutdown()


@pytest.mark.online_serving
def test_online_cpu_sampling(request):
    """Sanity test for online serving without on-device sampling (CPU sampling)."""
    model_checkpoint, model_config, tokenizer = _setup(GEMMA4_E4B_MODEL_ID)
    cached_goldens = _goldens(
        GEMMA4_E4B_MODEL_ID, model_checkpoint, model_config, tokenizer
    )

    server = start_server(
        f"""
        vllm serve {model_checkpoint}
            --dtype bfloat16
            --max-model-len {_SANITY_SEQ_LEN}
            --max-num-batched-tokens {_SANITY_SEQ_LEN}
            --tensor-parallel-size {_SANITY_TP_SIZE}
            {_kv_pool_args(_SANITY_TP_SIZE)}
            --max-logprobs -1
            --logprobs-mode raw_logits
            --max-num-seqs {_SANITY_BATCH_SIZE}
            --return-tokens-as-token-ids
            --no-enable-prefix-caching
            --no-async-scheduling
            --limit-mm-per-prompt '{_NO_MM}'
            --additional-config {_neuron_config(_SANITY_SEQ_LEN, _SANITY_BATCH_SIZE, ods=False)}
        """,
        timeout=3600,
        log_file=f"{get_log_dir()}/vllm_server_{request.node.name}.txt",
        debug_logits=True,
    )
    port = int(server.base_url.split(":")[-1])
    try:
        generate_fn = create_online_generate_fn(
            server.base_url, model_checkpoint, tokenizer, 16, port
        )
        result = _validate(
            generate_fn, cached_goldens, _SANITY_BATCH_SIZE, ONLINE_TOL_MAP
        )
        assert result.passed, "Online CPU-sampling sanity test failed"
    finally:
        server.stop()
