# SPDX-License-Identifier: Apache-2.0
"""A multimodal prompt is never split into chunks when prefill is single-shot.

Without segmented prefill (``kv_segment_size_buckets`` unset and not defaulted on,
because ``max_num_batched_tokens >= max_model_len``), a later prefill chunk attends
only its own tokens. Upstream still splits a prompt when the encoder cache cannot
take its item yet, so the Neuron scheduler defers the whole request instead.
"""

import pytest
from vllm.v1.core.sched.scheduler import Scheduler

from test.vllm_neuron.vllm.core.test_scheduler_spec_padding import (
    _request,
    _scheduler,
)
from vllm_neuron.vllm.core.scheduler import NeuronAsyncScheduler, NeuronScheduler

# Reuse the vllm_config fixture of the spec-padding tests.
pytest_plugins = ["test.vllm_neuron.vllm.core.test_scheduler_spec_padding"]

CLASSES = [NeuronScheduler, NeuronAsyncScheduler]


def _fake_upstream(monkeypatch, scheduled):
    """Make the base scheduler schedule ``scheduled`` of the requested tokens."""

    def fake(self, request, num_computed_tokens, num_new_tokens, budget, shift=0):
        return [], min(scheduled, num_new_tokens), budget, [], []

    monkeypatch.setattr(Scheduler, "_try_schedule_encoder_inputs", fake)


def _single_shot(vllm_config):
    """max_num_batched_tokens >= max_model_len: segmented prefill stays off."""
    vllm_config.scheduler_config.max_num_batched_tokens = (
        vllm_config.model_config.max_model_len
    )
    return vllm_config


@pytest.mark.parametrize("cls", CLASSES)
def test_split_is_deferred_when_single_shot(cls, vllm_config, monkeypatch):
    sched = _scheduler(cls, _single_shot(vllm_config))
    assert sched._single_shot_prefill
    _fake_upstream(monkeypatch, 3)
    result = sched._try_schedule_encoder_inputs(_request("r", 300), 0, 300, 1000)
    assert result[1] == 0
    assert len(result) == 5


@pytest.mark.parametrize("cls", CLASSES)
def test_full_schedule_is_untouched(cls, vllm_config, monkeypatch):
    sched = _scheduler(cls, _single_shot(vllm_config))
    _fake_upstream(monkeypatch, 300)
    assert (
        sched._try_schedule_encoder_inputs(_request("r", 300), 0, 300, 1000)[1] == 300
    )


@pytest.mark.parametrize("cls", CLASSES)
def test_split_is_kept_with_segmented_prefill(cls, vllm_config, monkeypatch):
    vllm_config = _single_shot(vllm_config)
    vllm_config.additional_config = {
        "neuron_config": {"kv_segment_size_buckets": [512]}
    }
    sched = _scheduler(cls, vllm_config)
    assert not sched._single_shot_prefill and sched._align_cut_prefill_chunks
    _fake_upstream(monkeypatch, 3)
    # The split is kept: segmented prefill attends to the earlier chunk. This
    # request has no item at the cut, so the KV-block alignment does not move it
    # (test_scheduler_chunk_alignment covers the alignment).
    assert sched._try_schedule_encoder_inputs(_request("r", 300), 0, 300, 1000)[1] == 3


@pytest.mark.parametrize("cls", CLASSES)
def test_chunk_that_does_not_finish_prompt_is_untouched(cls, vllm_config, monkeypatch):
    """A caller-cut chunk (for example long_prefill_token_threshold) is not deferred.

    The cut is a different split. The init warning covers it, and this method
    leaves it as the caller scheduled it.
    """
    sched = _scheduler(cls, _single_shot(vllm_config))
    _fake_upstream(monkeypatch, 3)
    result = sched._try_schedule_encoder_inputs(_request("r", 300), 0, 100, 1000)
    assert result[1] == 3


@pytest.mark.parametrize("cls", CLASSES)
def test_finished_prompt_is_untouched(cls, vllm_config, monkeypatch):
    """A request past its prompt (a decode step) is not deferred."""
    sched = _scheduler(cls, _single_shot(vllm_config))
    _fake_upstream(monkeypatch, 1)
    result = sched._try_schedule_encoder_inputs(_request("r", 300), 300, 4, 1000)
    assert result[1] == 1


def test_single_shot_flag_follows_segmented_prefill_decision(vllm_config):
    """The deferral uses the same decision as the chunk alignment, never both."""
    sched = _scheduler(NeuronScheduler, _single_shot(vllm_config))
    assert sched._single_shot_prefill and not sched._align_cut_prefill_chunks
