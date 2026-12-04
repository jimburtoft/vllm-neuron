# SPDX-License-Identifier: Apache-2.0
"""NeuronScheduler ends a prefill chunk that the encoder cut on a KV block.

The base scheduler ends a chunk at the start of a multimodal item that the
encoder cannot take in this step. Segmented prefill attention needs the next
chunk to start on a KV block, so the Neuron scheduler moves the end back to a
block boundary. If that boundary is the chunk start, the encoder also takes the
cut item, so that the chunk never has 0 tokens. Most tests stub the base
method and check the result. One test runs the vLLM base method, so that a
change of its cut rule or its result fails that test.

Run:
    pytest test/unit/test_scheduler_chunk_alignment.py -v
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_neuron.vllm.core.scheduler import NeuronScheduler

BLOCK = 32
SHARD_EMBEDS = 7680
SHARD_TOKENS = 7930  # one shard placeholder: embeds plus timestamps and markers
# The duplicate encoder inputs, the last value of the base result.
DUPLICATES = [7]


def _request(items: list[tuple[int, int, int]], num_prompt_tokens: int):
    """A request with (offset, length, embeds) for each multimodal item."""
    features = [
        SimpleNamespace(mm_position=SimpleNamespace(offset=offset, length=length))
        for offset, length, _ in items
    ]
    embeds = [e for _, _, e in items]
    return SimpleNamespace(
        request_id="req-0",
        num_prompt_tokens=num_prompt_tokens,
        mm_features=features,
        get_num_encoder_embeds=lambda i: embeds[i],
    )


def _scheduler(cache_size: int | None = 2 * SHARD_EMBEDS) -> NeuronScheduler:
    sched = NeuronScheduler.__new__(NeuronScheduler)
    sched.block_size = BLOCK
    manager = (
        SimpleNamespace()
        if cache_size is None
        else SimpleNamespace(cache_size=cache_size)
    )
    sched.encoder_cache_manager = manager
    sched._align_cut_prefill_chunks = True
    sched._single_shot_prefill = False
    return sched


def _shards(count: int, start: int = 15):
    items = [
        (start + k * SHARD_TOKENS, SHARD_TOKENS, SHARD_EMBEDS) for k in range(count)
    ]
    return items, start + count * SHARD_TOKENS + 20


@pytest.fixture
def base(monkeypatch):
    """Make the base method return the given token count, with one scheduled input.

    ``result["new_tokens"]`` is a token count, or a function of the encoder
    budget.
    """
    result = {}

    def fake(self, request, num_computed, num_new, budget, shift=0):
        new_tokens = result["new_tokens"]
        if callable(new_tokens):
            new_tokens = new_tokens(budget)
        return [0], new_tokens, 0, [], DUPLICATES

    monkeypatch.setattr(Scheduler, "_try_schedule_encoder_inputs", fake)
    return result


def _schedule(sched, request, num_computed, num_new, shift=0):
    return sched._try_schedule_encoder_inputs(
        request, num_computed, num_new, SHARD_EMBEDS, shift
    )


def test_shard_cut_moves_back_to_a_block(base):
    items, total = _shards(5)
    request = _request(items, total)
    # The encoder takes shard 0 only, so the base cut is at shard 1 (7945).
    base["new_tokens"] = items[1][0]
    result = _schedule(_scheduler(), request, 0, 8192)
    scheduled, new_tokens, budget, external, duplicates = result
    assert items[1][0] % BLOCK != 0
    assert new_tokens == items[1][0] - items[1][0] % BLOCK == 7936
    # The other values of the base result pass through.
    assert (scheduled, budget, external, duplicates) == ([0], 0, [], DUPLICATES)


def test_later_shard_cut_keeps_the_chunk_start_aligned(base):
    items, total = _shards(5)
    request = _request(items, total)
    num_computed = 7936  # the previous chunk ended on a block
    base["new_tokens"] = items[2][0] - num_computed
    _, new_tokens, *_ = _schedule(_scheduler(), request, num_computed, 8192)
    assert (num_computed + new_tokens) % BLOCK == 0
    assert num_computed + new_tokens <= items[2][0]


def test_chunk_that_is_not_cut_is_kept(base):
    items, total = _shards(5)
    base["new_tokens"] = 8192
    _, new_tokens, *_ = _schedule(_scheduler(), _request(items, total), 0, 8192)
    assert new_tokens == 8192


def test_cut_on_a_block_is_kept(base):
    items = [(0, 4096, 1024), (4096, 4096, 1024)]
    base["new_tokens"] = 4096
    _, new_tokens, *_ = _schedule(_scheduler(), _request(items, 9000), 0, 8192)
    assert new_tokens == 4096


def test_last_chunk_is_kept(base):
    items = [(0, 1000, 256)]
    base["new_tokens"] = 1007
    _, new_tokens, *_ = _schedule(_scheduler(), _request(items, 1007), 0, 8192)
    assert new_tokens == 1007


def test_cut_for_another_reason_is_kept(base, caplog):
    # No item starts at the cut, so the base cut is not the encoder cut.
    items = [(0, 1000, 256)]
    base["new_tokens"] = 1500
    with caplog.at_level(logging.WARNING, logger="vllm_neuron.vllm.core.scheduler"):
        _, new_tokens, *_ = _schedule(_scheduler(), _request(items, 5000), 0, 8192)
    assert new_tokens == 1500
    assert "not a multiple of the KV block size" not in caplog.text


def test_cut_outside_an_item_ignores_the_cache_size(base):
    # Item 0 ends at 100, item 1 starts at 205. The block boundary 192 is
    # after item 0, so item 0 finishes in this step.
    items = [(0, 100, 25), (205, 1000, 250)]
    base["new_tokens"] = 205
    sched = _scheduler(cache_size=10)
    _, new_tokens, *_ = _schedule(sched, _request(items, 5000), 0, 8192)
    assert new_tokens == 192


def test_small_cache_keeps_the_cut_and_warns(base, caplog):
    # The block boundary falls inside shard 0. Shard 0 and shard 1 do not fit
    # the cache together, so the move would stop the request forever.
    items, total = _shards(3)
    base["new_tokens"] = items[1][0]
    sched = _scheduler(cache_size=SHARD_EMBEDS)
    with caplog.at_level(logging.WARNING, logger="vllm_neuron.vllm.core.scheduler"):
        _, new_tokens, *_ = _schedule(sched, _request(items, total), 0, 8192)
    assert new_tokens == items[1][0]
    assert "not a multiple of the KV block size" in caplog.text


def test_unknown_cache_manager_keeps_the_cut(base):
    items, total = _shards(3)
    base["new_tokens"] = items[1][0]
    sched = _scheduler(cache_size=None)
    _, new_tokens, *_ = _schedule(sched, _request(items, total), 0, 8192)
    assert new_tokens == items[1][0]


def test_lookahead_shift_finds_the_cut_item(base):
    items, total = _shards(3)
    shift = 3
    base["new_tokens"] = items[1][0] - shift
    _, new_tokens, *_ = _schedule(_scheduler(), _request(items, total), 0, 8192, shift)
    assert new_tokens == (items[1][0] - shift) - (items[1][0] - shift) % BLOCK


def test_chunk_that_would_be_empty_encodes_the_cut_item(base):
    # A resumed request starts at 7936, inside shard 0 (an APC hit), and shard 0
    # is no longer in the encoder cache. The encoder takes shard 0, and the base
    # cuts at shard 1 (7945). Moving that end back gives 7936, the chunk start.
    # The encoder then also takes shard 1, and the chunk ends before shard 2.
    items, total = _shards(5)
    num_computed = 7936
    base["new_tokens"] = lambda budget: (
        (items[1][0] if budget < 2 * SHARD_EMBEDS else items[2][0]) - num_computed
    )
    _, new_tokens, budget, _, duplicates = _schedule(
        _scheduler(), _request(items, total), num_computed, 8192
    )
    end = num_computed + new_tokens
    assert end == items[2][0] - items[2][0] % BLOCK
    assert budget == 0
    assert duplicates == DUPLICATES


def test_chunk_that_cannot_take_the_cut_item_keeps_the_cut(base, caplog):
    # The encoder cannot take the cut item even with more budget. The chunk keeps
    # the base end and warns. It never gets 0 tokens.
    items = [(10, 1000, 256), (1010, 1000, 256)]
    base["new_tokens"] = 10
    with caplog.at_level(logging.WARNING, logger="vllm_neuron.vllm.core.scheduler"):
        _, new_tokens, *_ = _schedule(_scheduler(), _request(items, 5000), 0, 8192)
    assert new_tokens == 10
    assert "not a multiple of the KV block size" in caplog.text


def test_engine_without_segmented_prefill_keeps_the_base_result(base):
    items, total = _shards(5)
    base["new_tokens"] = items[1][0]
    sched = _scheduler()
    sched._align_cut_prefill_chunks = False
    sched._single_shot_prefill = False
    _, new_tokens, *_ = _schedule(sched, _request(items, total), 0, 8192)
    assert new_tokens == items[1][0]


def _budget_scheduler(cached: set[int]):
    """A base method that takes the items of the window until the budget ends."""

    def fake(self, request, num_computed, num_new, budget, shift=0):
        end = num_computed + num_new + shift
        scheduled = []
        for i, feature in enumerate(request.mm_features):
            start = feature.mm_position.offset
            if start + feature.mm_position.length <= num_computed or start >= end:
                continue
            if i in cached:
                continue
            embeds = request.get_num_encoder_embeds(i)
            if embeds > budget:
                return scheduled, max(start - num_computed - shift, 0), budget, [], []
            budget -= embeds
            scheduled.append(i)
        return scheduled, num_new, budget, [], []

    return fake


def test_resumed_request_progresses_on_block_boundaries(monkeypatch):
    # A request resumes at 7936 from the prefix cache, with an empty encoder
    # cache and a budget of one shard per step. Each step must make progress,
    # and each later step must start on a KV block.
    cached: set[int] = set()
    monkeypatch.setattr(
        Scheduler, "_try_schedule_encoder_inputs", _budget_scheduler(cached)
    )
    items, total = _shards(5)
    request = _request(items, total)
    sched = _scheduler()
    num_computed = 7936
    for _ in range(10):
        if num_computed == total:
            break
        scheduled, new_tokens, *_ = _schedule(
            sched, request, num_computed, min(8192, total - num_computed)
        )
        assert new_tokens > 0
        cached.update(scheduled)
        num_computed += new_tokens
        assert num_computed % BLOCK == 0 or num_computed == total
    assert num_computed == total


@pytest.mark.parametrize(
    "max_num_batched_tokens,encoder_only,expected",
    [(8192, False, True), (49152, False, False), (8192, True, False)],
)
def test_alignment_needs_segmented_prefill(
    max_num_batched_tokens, encoder_only, expected
):
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=49152,
            multimodal_config=SimpleNamespace(mm_encoder_only=encoder_only),
        ),
        additional_config={},
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_num_batched_tokens),
        cache_config=SimpleNamespace(cache_dtype="auto"),
    )
    assert NeuronScheduler._needs_chunk_alignment(vllm_config) is expected


def _vllm_request(items: list[tuple[int, int, int]], num_prompt_tokens: int):
    """A vLLM Request with one video item for each (offset, length, _)."""
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    features = [
        MultiModalFeatureSpec(
            data=None,
            modality="video",
            identifier=f"shard-{k}",
            mm_position=PlaceholderRange(offset=offset, length=length),
        )
        for k, (offset, length, _) in enumerate(items)
    ]
    return Request(
        request_id="req-0",
        prompt_token_ids=[0] * num_prompt_tokens,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        mm_features=features,
    )


def _vllm_scheduler(cache_size: int) -> NeuronScheduler:
    """A NeuronScheduler with the vLLM encoder cache manager and no stub."""
    from vllm.v1.core.encoder_cache_manager import EncoderCacheManager

    sched = _scheduler(cache_size=None)
    sched.encoder_cache_manager = EncoderCacheManager(cache_size=cache_size)
    sched.is_encoder_decoder = False
    sched.scheduler_config = SimpleNamespace(disable_chunked_mm_input=False)
    sched.ec_connector = None
    return sched


def test_vllm_base_method_cuts_at_the_item_and_the_cut_moves_to_a_block():
    # Without is_embed, each placeholder token is an embedding, so one shard
    # has SHARD_TOKENS embeddings. The encoder budget holds one shard.
    items, total = _shards(3)
    budget = SHARD_TOKENS
    base = Scheduler._try_schedule_encoder_inputs(
        _vllm_scheduler(4 * SHARD_TOKENS), _vllm_request(items, total), 0, 16384, budget
    )
    # The base method takes shard 0 and ends the chunk at the start of shard 1.
    assert base == ([0], items[1][0], 0, [], [])
    assert items[1][0] % BLOCK != 0

    result = _vllm_scheduler(4 * SHARD_TOKENS)._try_schedule_encoder_inputs(
        _vllm_request(items, total), 0, 16384, budget
    )
    assert result == ([0], items[1][0] - items[1][0] % BLOCK, 0, [], [])
