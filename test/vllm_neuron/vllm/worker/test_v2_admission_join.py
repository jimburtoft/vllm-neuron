# SPDX-License-Identifier: Apache-2.0
"""Model Runner V2: prefill-graph admissions skip the async-output join at TP=1.

The join reads the previous step's output back before a new request's prefill so
every TP rank completes its lazy sampling collective. With one TP rank (and no
cross-DP collectives) there is nothing to complete; the runner keeps spare state
rows instead, so the new request takes a slot that no in-flight graph touches.
"""

from types import SimpleNamespace

import pytest

from vllm_neuron.vllm.worker.neuron_model_runner_v2 import NeuronModelRunnerV2


def _runner(tp=1, pp=1, dp=1, async_sched=True, dp_coll=False):
    r = object.__new__(NeuronModelRunnerV2)
    r.use_async_scheduling = async_sched
    r._dp_collectives_active = lambda: dp_coll
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp, pipeline_parallel_size=pp, data_parallel_size=dp
        )
    )
    return r, cfg


@pytest.mark.parametrize(
    "kw,expected",
    [
        ({}, True),
        ({"dp": 8}, True),
        ({"tp": 2}, False),
        ({"pp": 2}, False),
        ({"async_sched": False}, False),
        ({"dp": 8, "dp_coll": True}, False),
    ],
)
def test_gate(monkeypatch, kw, expected):
    monkeypatch.delenv("VLLM_NEURON_V2_ADMISSION_JOIN", raising=False)
    r, cfg = _runner(**kw)
    assert r._resolve_skip_admission_join(cfg) is expected


def test_env_keeps_join(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_V2_ADMISSION_JOIN", "1")
    r, cfg = _runner()
    assert r._resolve_skip_admission_join(cfg) is False


def _drain_runner(skip):
    r = object.__new__(NeuronModelRunnerV2)
    r.use_async_scheduling = True
    r._is_pooling = False
    r._skip_admission_join = skip
    r._pure_producer = False
    r._speculator = None
    r._last_async_output = object()
    r.drained = 0

    def _force():
        r.drained += 1

    r._force_drain_async_output = _force
    return r


def _prefill_admission():
    return SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="a")],
        num_scheduled_tokens_padded={"a": 39},
        finished_req_ids=set(),
        preempted_req_ids=None,
    )


def test_prefill_admission_skips_join_at_tp1():
    r = _drain_runner(skip=True)
    r._drain_async_output_for_new_request_join(_prefill_admission())
    assert r.drained == 0
    assert r._defers_superseded_retire(_prefill_admission()) is True


def test_prefill_admission_joins_otherwise():
    r = _drain_runner(skip=False)
    r._drain_async_output_for_new_request_join(_prefill_admission())
    assert r.drained == 1
    assert r._defers_superseded_retire(_prefill_admission()) is False
