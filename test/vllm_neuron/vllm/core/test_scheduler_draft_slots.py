# SPDX-License-Identifier: Apache-2.0
"""A DFlash prefill chunk must keep max_num_batched_tokens tokens.

vLLM removes K draft slots from the input budget of each request (DFlash with K
speculative tokens). Without a correction, a prefill chunk has
max_num_batched_tokens - K tokens, and the next chunk starts in the middle of a
KV block. The segmented prefill attention on the device then reads incorrect
prior KV, and the first output token is incorrect.
"""

import json
from types import SimpleNamespace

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
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_neuron.vllm.core.scheduler import NeuronAsyncScheduler, NeuronScheduler

BLOCK = 32
CHUNK = 512
NUM_SPEC = 15
NUM_BLOCKS = 400


def _spec_config(slots: int) -> SimpleNamespace:
    return SimpleNamespace(
        method="dflash",
        num_speculative_tokens=NUM_SPEC,
        num_speculative_tokens_per_batch_size=None,
        max_num_new_slots_for_drafting=slots,
        use_dflash=lambda: True,
        use_eagle=lambda: False,
        use_eagle_block_drop=lambda: False,
        use_dspark=lambda: False,
        uses_draft_model=lambda: False,
        use_multi_module_mtp=lambda: False,
    )


def _vllm_config(tmp_path, chunk: int = CHUNK) -> VllmConfig:
    from transformers import LlamaConfig

    hf = LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=128,
        max_position_embeddings=8192,
    )
    (tmp_path / "config.json").write_text(json.dumps(hf.to_dict()))
    model_config = ModelConfig(
        model=str(tmp_path), tokenizer_mode="skip", skip_tokenizer_init=True
    )
    cache_config = CacheConfig(
        block_size=BLOCK, cache_dtype="auto", enable_prefix_caching=False
    )
    cache_config.num_gpu_blocks = NUM_BLOCKS
    return VllmConfig(
        model_config=model_config,
        cache_config=cache_config,
        scheduler_config=SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=chunk,
            max_model_len=8192,
            enable_chunked_prefill=True,
            is_encoder_decoder=False,
        ),
    )


def _scheduler(cls, vllm_config: VllmConfig, slots: int, chunk: int = CHUNK):
    # Attach the draft config after VllmConfig validation. A real DFlash config
    # needs a draft checkpoint, and the scheduler reads only these fields.
    object.__setattr__(vllm_config, "speculative_config", _spec_config(slots))
    vllm_config.scheduler_config.max_num_scheduled_tokens = chunk
    kv_cache_config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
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
    return cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=BLOCK,
        log_stats=False,
    )


def _request(request_id: str, num_tokens: int) -> Request:
    init_none_hash(sha256)
    return Request(
        request_id=request_id,
        prompt_token_ids=list(range(num_tokens)),
        sampling_params=SamplingParams(max_tokens=4),
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


def _prefill_chunks(sched, request_id: str, prompt_len: int) -> list[int]:
    chunks = []
    while sum(chunks) < prompt_len:
        out = sched.schedule()
        n = out.num_scheduled_tokens[request_id]
        chunks.append(n)
        done = sum(chunks) >= prompt_len
        sched.update_from_output(
            out,
            ModelRunnerOutput(
                req_ids=[request_id],
                req_id_to_index={request_id: 0},
                sampled_token_ids=[[7]] if done else [[]],
                logprobs=None,
                prompt_logprobs_dict={},
                pooler_output=[],
            ),
        )
    return chunks


@pytest.mark.parametrize("cls", [NeuronScheduler, NeuronAsyncScheduler])
def test_dflash_prefill_chunks_keep_the_full_chunk(cls, tmp_path):
    vllm_config = _vllm_config(tmp_path)
    sched = _scheduler(cls, vllm_config, slots=NUM_SPEC)
    prompt_len = 2 * CHUNK + 100
    sched.add_request(_request("r", prompt_len))

    chunks = _prefill_chunks(sched, "r", prompt_len)

    assert chunks == [CHUNK, CHUNK, 100]
    # Each later chunk starts on a KV block boundary.
    assert all(c % BLOCK == 0 for c in chunks[:-1])
    # The engine config does not change. The workers read it.
    assert vllm_config.scheduler_config.max_num_batched_tokens == CHUNK


def test_no_draft_slots_keep_the_budget(tmp_path):
    vllm_config = _vllm_config(tmp_path)
    sched = _scheduler(NeuronScheduler, vllm_config, slots=0)
    assert sched.scheduler_config is vllm_config.scheduler_config
    assert sched.scheduler_config.max_num_batched_tokens == CHUNK


@pytest.mark.parametrize("cls", [NeuronScheduler, NeuronAsyncScheduler])
@pytest.mark.parametrize(
    "chunk,slots",
    [
        (2048, NUM_SPEC),  # DFlash, K = 15: without the fix the chunk is 2033
        (2048, 4),  # P-EAGLE, K = 5: K - 1 draft slots, chunk 2044
        (4096, NUM_SPEC),  # chunk 4081
    ],
)
def test_every_later_chunk_starts_on_a_kv_block(cls, chunk, slots, tmp_path):
    """The segmented prefill kernel needs a block-aligned prior length.

    On the NKI simulator, ``attention_segmented_cte`` at block 32 with a 512-row
    chunk gives a max error of 3.27 against fp32 at prior 497 and 0.027 at prior
    512, so a chunk that is not a block multiple corrupts the next chunk.
    """
    vllm_config = _vllm_config(tmp_path, chunk=chunk)
    sched = _scheduler(cls, vllm_config, slots=slots, chunk=chunk)
    prompt_len = chunk + 100
    sched.add_request(_request("r", prompt_len))

    chunks = _prefill_chunks(sched, "r", prompt_len)

    assert chunks == [chunk, 100], (
        f"draft slots {slots} cut the chunk to {chunks[0]} "
        f"(prior {chunks[0]} % {BLOCK} = {chunks[0] % BLOCK})"
    )
