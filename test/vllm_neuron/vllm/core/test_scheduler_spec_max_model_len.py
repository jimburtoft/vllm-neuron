# SPDX-License-Identifier: Apache-2.0
"""An async spec-decode request must not stall at max_model_len.

Near max_model_len NeuronAsyncScheduler turns spec off for a request and the base
scheduler gives it at most ``max_model_len - num_computed_tokens - 1`` tokens a step.
With async output placeholders that reaches 0 before ``check_stop`` sees
``num_tokens >= max_model_len``: the request is never scheduled again and never
finished (seen on trn2 with DFlash K=7, mml 8192, 6029-token prompts).
``_clamp_spec_max_tokens`` limits ``max_tokens`` at admission so the request ends
on ``max_tokens`` first.
"""

import json

import pytest
import torch
from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

from vllm_neuron.vllm.core.scheduler import NeuronAsyncScheduler

BLOCK = 16
NUM_SPEC = 3
MML = 512


@pytest.fixture
def vllm_config(tmp_path):
    from transformers import LlamaConfig

    hf = LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=128,
        max_position_embeddings=1024,
    )
    (tmp_path / "config.json").write_text(json.dumps(hf.to_dict()))
    model_config = ModelConfig(
        model=str(tmp_path),
        tokenizer_mode="skip",
        skip_tokenizer_init=True,
        max_model_len=MML,
    )
    cache_config = CacheConfig(
        block_size=BLOCK, cache_dtype="auto", enable_prefix_caching=False
    )
    cache_config.num_gpu_blocks = 200
    return VllmConfig(
        model_config=model_config,
        cache_config=cache_config,
        scheduler_config=SchedulerConfig(
            max_num_seqs=8,
            max_num_batched_tokens=MML,
            max_model_len=MML,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
        ),
    )


def _scheduler(vllm_config):
    kv_cache_config = KVCacheConfig(
        num_blocks=200,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            )
        ],
    )
    sched = NeuronAsyncScheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK,
        log_stats=False,
    )
    sched.num_spec_tokens = NUM_SPEC
    sched._spec_token_placeholders = [-1] * NUM_SPEC
    return sched


def _request(request_id: str, prompt: int, max_tokens: int) -> Request:
    init_none_hash(sha256)
    return Request(
        request_id=request_id,
        prompt_token_ids=list(range(prompt)),
        sampling_params=SamplingParams(max_tokens=max_tokens),
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


def _run(sched, req, max_steps=400):
    """Drive one async step at a time; every draft is accepted (worst case)."""
    for _ in range(max_steps):
        if req.is_finished():
            return True
        out = sched.schedule()
        if out.total_num_scheduled_tokens == 0 and not req.is_finished():
            # Nothing scheduled: give the stalled-request check a few tries.
            continue
        n = out.num_scheduled_tokens.get(req.request_id, 0)
        if n == 0:
            continue
        drafts = out.scheduled_spec_decode_tokens.get(req.request_id, [])
        is_prefill = req.num_computed_tokens - n < req.num_prompt_tokens
        sampled = [7] if is_prefill and not drafts else [7] * (1 + len(drafts))
        sched.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=[req.request_id],
                req_id_to_index={req.request_id: 0},
                sampled_token_ids=[sampled],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
    return req.is_finished()


def test_clamp_limits_max_tokens_below_spec_cutoff(vllm_config):
    sched = _scheduler(vllm_config)
    req = _request("a", 400, 200)
    sched.add_request(req)
    limit = MML - 3 - 2 * NUM_SPEC - 64
    assert req.max_tokens == limit - 400
    assert req.sampling_params.max_tokens == limit - 400


def test_clamp_keeps_requests_that_fit(vllm_config):
    sched = _scheduler(vllm_config)
    req = _request("a", 100, 50)
    sched.add_request(req)
    assert req.max_tokens == 50


def test_clamp_is_off_without_spec(vllm_config):
    sched = _scheduler(vllm_config)
    sched.num_spec_tokens = 0
    req = _request("a", 400, 200)
    sched.add_request(req)
    assert req.max_tokens == 200


def test_clamp_env_off(vllm_config, monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_SPEC_CLAMP_MAX_TOKENS", "0")
    sched = _scheduler(vllm_config)
    req = _request("a", 400, 200)
    sched.add_request(req)
    assert req.max_tokens == 200


def test_clamp_margin_env(vllm_config, monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_SPEC_CLAMP_MARGIN", "0")
    sched = _scheduler(vllm_config)
    req = _request("a", 400, 200)
    sched.add_request(req)
    assert req.max_tokens == MML - 3 - 2 * NUM_SPEC - 400


def test_request_near_max_model_len_finishes(vllm_config):
    sched = _scheduler(vllm_config)
    req = _request("a", 400, 200)
    sched.add_request(req)
    assert _run(sched, req)
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert req.num_tokens <= MML


def test_stuck_request_at_max_model_len_is_finished_and_reported(vllm_config):
    """Reproduce the trn2 state: computed at max_model_len - 1 with unsettled
    placeholders, spec off. The step schedules nothing; the request must finish
    length-capped and the client must get a LENGTH output for it."""
    from vllm.v1.engine import FinishReason

    sched = _scheduler(vllm_config)
    req = _request("a", 400, 100)
    sched.add_request(req)
    out = sched.schedule()  # prefill
    sched.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=["a"],
            req_id_to_index={"a": 0},
            sampled_token_ids=[[7]],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    # Force the stuck state seen on hardware.
    req._async_spec_disabled = True
    req.spec_token_ids = []
    req.num_computed_tokens = MML - 1
    req.num_output_placeholders = 21
    out = sched.schedule()
    assert out.total_num_scheduled_tokens == 0
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert req not in sched.running
    eco = sched.update_from_output(
        out,
        ModelRunnerOutput(
            req_ids=[],
            req_id_to_index={},
            sampled_token_ids=[],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    outs = [o for e in eco.values() for o in e.outputs if o.request_id == "a"]
    assert outs and outs[-1].finish_reason == FinishReason.LENGTH
