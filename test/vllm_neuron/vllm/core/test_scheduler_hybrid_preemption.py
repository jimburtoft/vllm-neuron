# SPDX-License-Identifier: Apache-2.0
"""Preemption and admission of a hybrid (recurrent + attention) model in the Neuron scheduler.

The tests use the real ``NeuronScheduler`` and ``NeuronAsyncScheduler``, the
real vLLM ``KVCacheManager``, and a hybrid cache layout like the synthetic GDN
model: three recurrent-state groups and one attention group in one block pool.
A fake runner returns one sampled token for each request that finishes its
prompt, so the requests run to completion.
"""

from __future__ import annotations

import json
from collections import deque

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
    MambaSpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_neuron.vllm.core.scheduler import NeuronAsyncScheduler, NeuronScheduler

MAX_MODEL_LEN = 1024
ATTENTION_BLOCK = 64
CHUNK = 512
NUM_STATE_GROUPS = 3
# One request at MAX_MODEL_LEN takes 16 attention blocks and one page in each
# state group. 34 blocks (the null block included) hold 1.94 such requests.
SMALL_POOL = 34


def _vllm_config(
    tmp_path, *, num_blocks: int, apc: bool, async_scheduling: bool
) -> VllmConfig:
    from transformers import LlamaConfig

    hf = LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=256,
        max_position_embeddings=MAX_MODEL_LEN,
    )
    (tmp_path / "config.json").write_text(json.dumps(hf.to_dict()))
    model_config = ModelConfig(
        model=str(tmp_path), tokenizer_mode="skip", skip_tokenizer_init=True
    )
    cache_config = CacheConfig(
        block_size=ATTENTION_BLOCK,
        cache_dtype="auto",
        enable_prefix_caching=apc,
        mamba_cache_mode="align" if apc else "none",
    )
    cache_config.num_gpu_blocks = num_blocks
    return VllmConfig(
        model_config=model_config,
        cache_config=cache_config,
        scheduler_config=SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=CHUNK,
            max_model_len=MAX_MODEL_LEN,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
            async_scheduling=async_scheduling,
        ),
    )


def _kv_cache_config(
    num_blocks: int, *, apc: bool, speculative_blocks: int = 0
) -> KVCacheConfig:
    attention = FullAttentionSpec(
        block_size=ATTENTION_BLOCK,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.bfloat16,
    )
    state = MambaSpec(
        block_size=ATTENTION_BLOCK if apc else MAX_MODEL_LEN,
        shapes=((4, 64),),
        dtypes=(torch.bfloat16,),
        mamba_cache_mode="align" if apc else "none",
        num_speculative_blocks=speculative_blocks,
    )
    groups = [
        KVCacheGroupSpec([f"layers.{i}.linear_attn"], state)
        for i in range(NUM_STATE_GROUPS)
    ]
    groups.append(KVCacheGroupSpec(["layers.3.self_attn"], attention))
    return KVCacheConfig(
        num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
    )


def _scheduler(
    tmp_path, *, num_blocks=SMALL_POOL, apc=False, async_scheduling=False, lookahead=0
):
    vllm_config = _vllm_config(
        tmp_path, num_blocks=num_blocks, apc=apc, async_scheduling=async_scheduling
    )
    cls = NeuronAsyncScheduler if async_scheduling else NeuronScheduler
    block_size = ATTENTION_BLOCK if apc else MAX_MODEL_LEN
    scheduler = cls(
        vllm_config=vllm_config,
        kv_cache_config=_kv_cache_config(
            num_blocks, apc=apc, speculative_blocks=lookahead
        ),
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=block_size,
        hash_block_size=ATTENTION_BLOCK,
        log_stats=False,
    )
    # Neuron serves hybrid models on MRv2. The scheduler then sends a resumed
    # request as a new request with its full history.
    scheduler.use_v2_model_runner = True
    # A speculative step allocates slots for its draft tokens, and each state
    # group holds one page for each draft token.
    scheduler.num_lookahead_tokens = lookahead
    return scheduler


def _request(request_id: str, prompt: list[int], max_tokens: int) -> Request:
    init_none_hash(sha256)
    return Request(
        request_id=request_id,
        prompt_token_ids=list(prompt),
        sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
        pooling_params=None,
        block_hasher=get_request_block_hasher(ATTENTION_BLOCK, sha256),
    )


class FakeRunner:
    """Drive a scheduler step by step and count what it does.

    With asynchronous scheduling, the engine schedules step N + 1 before it
    applies the output of step N. The runner keeps that order.
    """

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.depth = 2 if scheduler.scheduler_config.async_scheduling else 1
        self.in_flight: deque = deque()
        self.steps = 0
        self.empty_steps = 0
        self.max_consecutive_empty = 0
        self._consecutive_empty = 0
        self.preempted: list[str] = []
        self.finished: dict[str, list[int]] = {}

    def _output(self, scheduler_output, samples):
        req_ids = list(scheduler_output.num_scheduled_tokens)
        return ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={rid: i for i, rid in enumerate(req_ids)},
            sampled_token_ids=[[200] if samples[rid] else [] for rid in req_ids],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )

    def _apply_oldest(self):
        scheduler_output, samples = self.in_flight.popleft()
        outputs = self.scheduler.update_from_output(
            scheduler_output, self._output(scheduler_output, samples)
        )
        for engine_outputs in outputs.values():
            for output in engine_outputs.outputs:
                if output.finish_reason is not None:
                    self.finished[output.request_id] = list(output.new_token_ids)

    def step(self):
        scheduler_output = self.scheduler.schedule()
        self.steps += 1
        self.preempted.extend(sorted(scheduler_output.preempted_req_ids or ()))
        if scheduler_output.total_num_scheduled_tokens == 0:
            self.empty_steps += 1
            self._consecutive_empty += 1
            self.max_consecutive_empty = max(
                self.max_consecutive_empty, self._consecutive_empty
            )
        else:
            self._consecutive_empty = 0
        samples = {
            rid: not self.scheduler.requests[rid].is_prefill_chunk
            for rid in scheduler_output.num_scheduled_tokens
        }
        self.in_flight.append((scheduler_output, samples))
        if len(self.in_flight) >= self.depth:
            self._apply_oldest()
        return scheduler_output

    def run(self, max_steps: int) -> bool:
        """Step until every request finishes. Return False at the step limit."""
        while self.scheduler.has_unfinished_requests() or self.in_flight:
            if self.steps >= max_steps:
                return False
            if self.scheduler.has_unfinished_requests():
                self.step()
            else:
                self._apply_oldest()
        return True


def _prompts(lengths, seed=7):
    import random

    rng = random.Random(seed)
    return [[rng.randrange(9, 256) for _ in range(n)] for n in lengths]


def _add(scheduler, lengths, max_tokens, prefix=None):
    requests = []
    for i, prompt in enumerate(_prompts(lengths)):
        if prefix is not None:
            prompt = prefix + prompt
        request = _request(f"r{i}", prompt, max_tokens)
        scheduler.add_request(request)
        requests.append(request)
    return requests


def _lift_admission_cap(scheduler):
    """Remove the worst-case KV admission cap, as a changed admission rule would."""
    scheduler._max_kv_concurrent = scheduler.max_num_seqs


SCHEDULING = pytest.mark.parametrize(
    "async_scheduling", [False, True], ids=["sync", "async"]
)


@SCHEDULING
@pytest.mark.parametrize("reserve_full_prompt", [True, False], ids=["full", "chunk"])
def test_a_prefill_without_kv_blocks_lets_the_decodes_run(
    tmp_path, async_scheduling, reserve_full_prompt
):
    """A prefill that the KV cache refuses must not hold back the decodes.

    Each of the 4 requests needs about one max_model_len of KV, and the pool
    holds fewer than 2. With the admission cap lifted, the base scheduler
    refuses the second prefill (``full``), or preempts it at its second chunk
    (``chunk``). The decodes hold the blocks it needs. Before the fix, each step
    hid the decodes again and scheduled nothing, so the engine looped.
    """
    scheduler = _scheduler(tmp_path, async_scheduling=async_scheduling)
    scheduler.scheduler_reserve_full_isl = reserve_full_prompt
    _lift_admission_cap(scheduler)
    requests = _add(scheduler, (870, 860, 850, 840), max_tokens=150)
    runner = FakeRunner(scheduler)

    assert runner.run(max_steps=2000), (
        f"No progress: {runner.empty_steps} of {runner.steps} steps were empty."
    )
    assert runner.max_consecutive_empty <= 1
    assert all(r.num_output_tokens == 150 for r in requests)
    if not reserve_full_prompt:
        assert runner.preempted, "The chunked admission did not preempt."


@SCHEDULING
def test_a_preempted_decode_resumes_as_a_cold_prefill(tmp_path, async_scheduling):
    """A decode that the KV cache preempts comes back with its full history.

    Two requests decode together until the pool runs out. The base scheduler
    preempts the last request in ``running``. The Neuron scheduler puts the
    decodes that a prefill step hid after the prefill, so this can be the older
    request. MRv2 receives it again as a new request at token 0, with the
    prompt and every token it generated, so the runner starts its recurrent
    state cold.
    """
    scheduler = _scheduler(tmp_path, async_scheduling=async_scheduling)
    _lift_admission_cap(scheduler)
    requests = _add(scheduler, (300, 300), max_tokens=600)
    runner = FakeRunner(scheduler)
    resumed = []
    original_step = runner.step

    def step():
        output = original_step()
        for new in output.scheduled_new_reqs:
            if scheduler.requests[new.req_id].num_preemptions:
                resumed.append(new)
        return output

    runner.step = step
    assert runner.run(max_steps=4000)
    assert runner.preempted
    assert sorted(new.req_id for new in resumed) == sorted(runner.preempted)
    for new in resumed:
        request = scheduler.requests.get(new.req_id) or next(
            r for r in requests if r.request_id == new.req_id
        )
        assert new.num_computed_tokens == 0
        assert len(new.prefill_token_ids) > 300
        assert list(new.prefill_token_ids[:300]) == request.prompt_token_ids
    assert all(r.num_output_tokens == 600 for r in requests)


@SCHEDULING
@pytest.mark.parametrize("apc", [False, True], ids=["fixed", "align-apc"])
@pytest.mark.parametrize("lookahead", [0, 2], ids=["no-draft", "draft2"])
def test_the_admission_cap_prevents_preemption(
    tmp_path, async_scheduling, apc, lookahead
):
    """With the worst-case admission cap, no request is preempted.

    The cap admits a request only when the pool holds max_model_len for every
    request that holds KV. This keeps a small pool from preempting. The
    allocation of the draft slots stops at max_model_len, and the cap counts
    the draft pages of the state groups.
    """
    scheduler = _scheduler(
        tmp_path, apc=apc, async_scheduling=async_scheduling, lookahead=lookahead
    )
    assert scheduler._max_kv_concurrent == 1
    prefix = _prompts((256,), seed=3)[0] if apc else None
    lengths = (360, 300, 200, 100, 50)
    requests = _add(scheduler, lengths, max_tokens=400, prefix=prefix)
    runner = FakeRunner(scheduler)

    assert runner.run(max_steps=4000)
    assert runner.preempted == []
    assert runner.max_consecutive_empty <= 1
    assert all(r.num_output_tokens == 400 for r in requests)


@SCHEDULING
def test_reset_prefix_cache_preempts_a_running_hybrid_request(
    tmp_path, async_scheduling
):
    """``reset_prefix_cache(reset_running_requests=True)`` preempts on Neuron.

    vLLM also calls it from ``pause_scheduler(mode="keep", clear_cache=True)``.
    The admission cap cannot stop this preemption, so MRv2 must resume a
    hybrid request correctly. The request comes back cold with its history.
    """
    scheduler = _scheduler(tmp_path, async_scheduling=async_scheduling)
    requests = _add(scheduler, (700,), max_tokens=100)
    runner = FakeRunner(scheduler)
    while requests[0].num_output_tokens < 20:
        runner.step()

    assert scheduler.reset_prefix_cache(reset_running_requests=True)
    output = runner.step()
    assert output.preempted_req_ids == {"r0"}
    (new,) = output.scheduled_new_reqs
    assert new.req_id == "r0" and new.num_computed_tokens == 0
    assert list(new.prefill_token_ids[:700]) == requests[0].prompt_token_ids
    assert runner.run(max_steps=1000)
    assert requests[0].num_output_tokens == 100
