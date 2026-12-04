# SPDX-License-Identifier: Apache-2.0
"""State-machine test: a second request arrives on a DI decode engine with async spec decode.

The sequence is the one that the Gemma4 DI runs show before a request runs with no
accepted draft:

1. Request A arrives on an idle decode engine. Its first decode step is the DI
   bootstrap: a 1-token step on the non-spec graph, then placeholder drafts.
2. A runs spec decode steps.
3. Request B arrives. B has no drafts on its first step, so the runner strips the
   drafts of the whole batch (``_maybe_strip_spec_for_nonspec_step``) or drops them
   (``_drop_transition_spec_decode_if_cache_incomplete``). The scheduler still
   counted ``1 + K`` tokens for A.
4. The next step was scheduled before the scheduler applied the stripped output.
   A's positions are ``K`` too far, and the stripped step's sampled future is 1-D,
   so the old on-device correction was a no-op. The target and the MTP drafter both
   use that correction.

The test drives the real runner methods for each step: the strip, the output
record, the correction inputs and the real correction function. Before the fix,
A's corrected position at step 4 is ``K`` too far, and the test fails.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

K = 4


def _runner(req_ids):
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    runner = Mock(spec=NeuronModelRunner)
    runner.use_async_scheduling = True
    runner.device = torch.device("cpu")
    runner.speculative_config = Mock(num_speculative_tokens=K)
    runner.async_execution_buffer = {}
    runner.input_batch = Mock(req_ids=list(req_ids), num_reqs=len(req_ids))
    runner._get_partial_prefill_req_ids = Mock(return_value=set())
    runner._cache_async_spec_transition_drafts = Mock()
    runner._futures_drafts_only = None
    for name in (
        "_note_async_spec_step",
        "_maybe_strip_spec_for_nonspec_step",
        "_generate_model_runner_output",
        "_get_prev_spec_tensors_for_on_device_correction",
        "_prev_output_already_applied",
        "_prev_dropped_correction",
        "_remap_prev_sampled_by_req_id",
    ):
        setattr(runner, name, getattr(NeuronModelRunner, name).__get__(runner))
    return runner


def _scheduler_output(step_id, last_applied, tokens, drafts):
    """A scheduler output with the step stamps of NeuronScheduler._stamp_step."""
    return SimpleNamespace(
        _neuron_step_id=step_id,
        _neuron_last_applied_step=last_applied,
        num_scheduled_tokens=dict(tokens),
        num_scheduled_tokens_padded=dict(tokens),
        total_num_scheduled_tokens=sum(tokens.values()),
        scheduled_spec_decode_tokens={r: [-1] * n for r, n in drafts.items() if n},
    )


def _finish_step(runner, so, req_ids, sampled, draft_token_ids=None):
    """Record this step's output in the async buffer, as sample_tokens does."""
    runner.input_batch.req_ids = list(req_ids)
    runner.input_batch.num_reqs = len(req_ids)
    runner._draft_token_ids = draft_token_ids
    runner._generate_model_runner_output(
        Mock(sampled_token_ids=sampled, logprobs_tensors=None),
        list(req_ids),
        {r: i for i, r in enumerate(req_ids)},
        None,
        so,
    )


def _corrected_first_positions(runner, req_ids, positions):
    """Run the real correction on this step's scheduler positions (1 + K per row)."""
    from vllm_neuron.functional.spec_decode_correction import (
        correct_spec_decode_positions_and_slot_mapping,
    )

    runner.input_batch.req_ids = list(req_ids)
    runner.input_batch.num_reqs = len(req_ids)
    rows = len(req_ids)
    metadata = Mock(bonus_logits_indices=torch.zeros(rows, dtype=torch.int64))
    prev_sampled, prev_num_draft = (
        runner._get_prev_spec_tensors_for_on_device_correction(metadata)
    )
    flat = [p + i for p in positions for i in range(1 + K)]
    meta = {
        "layer": {
            "block_table_tensor": torch.zeros(rows, 8, dtype=torch.int32),
            "block_size": 64,
        }
    }
    fixed, _ = correct_spec_decode_positions_and_slot_mapping(
        torch.tensor(flat, dtype=torch.int32),
        meta,
        prev_sampled,
        prev_num_draft,
        torch.arange(rows).repeat_interleave(1 + K),
        vocab_size=1000,
    )
    return fixed.reshape(rows, 1 + K)[:, 0].tolist()


def _run_until_b_arrives(runner, step8_last_applied=6):
    """Steps 5 to 8: A bootstrap, A spec decode, then B arrives and the batch is stripped.

    Returns the scheduler output of step 8.
    """
    pad = [[0] * K]
    # Step 5: A bootstrap. One token on the non-spec graph at position 99, then
    # placeholder drafts (a Python list, as in the DI bootstrap path).
    so5 = _scheduler_output(5, 3, {"A": 1}, {"A": 0})
    runner._note_async_spec_step(so5)
    _finish_step(runner, so5, ["A"], torch.tensor([11], dtype=torch.int32), pad)

    # Step 6: A verifies the placeholder drafts at position 100. The scheduler
    # counted 1 token for step 5, so its position is exact.
    so6 = _scheduler_output(6, 4, {"A": 1 + K}, {"A": K})
    runner._note_async_spec_step(so6)
    assert _corrected_first_positions(runner, ["A"], [100]) == [100]
    _finish_step(
        runner,
        so6,
        ["A"],
        torch.tensor([[12, -1, -1, -1, -1]], dtype=torch.int32),
        torch.zeros(1, 1 + K, dtype=torch.int32),
    )

    # Step 7: one-step lag. The scheduler gives 105, and the device removes the 4
    # rejected placeholder drafts of step 6.
    so7 = _scheduler_output(7, 5, {"A": 1 + K}, {"A": K})
    runner._note_async_spec_step(so7)
    assert _corrected_first_positions(runner, ["A"], [105]) == [101]
    _finish_step(
        runner,
        so7,
        ["A"],
        torch.tensor([[13, 14, 15, 16, 17]], dtype=torch.int32),
        torch.zeros(1, 1 + K, dtype=torch.int32),
    )

    # Step 8: B arrives. A has K placeholder drafts and B has none, so the batch is
    # mixed and the runner strips it to the non-spec graph. A runs 1 token at its
    # true position 106 and B recomputes its last prompt token at 199.
    so8 = _scheduler_output(
        8, step8_last_applied, {"A": 1 + K, "B": 1}, {"A": K, "B": 0}
    )
    runner._note_async_spec_step(so8)
    runner.input_batch.req_ids = ["A", "B"]
    runner.input_batch.num_reqs = 2
    runner._maybe_strip_spec_for_nonspec_step(so8, True, False)
    assert so8.scheduled_spec_decode_tokens == {}
    assert so8.num_scheduled_tokens == {"A": 1, "B": 1}
    _finish_step(
        runner, so8, ["A", "B"], torch.tensor([21, 31], dtype=torch.int32), pad * 2
    )
    return so8


class TestSecondArrivalOnADecodeEngine:
    def test_the_step_after_the_strip_runs_at_the_true_positions(self):
        """THE TEST THAT FAILS WITHOUT THE FIX.

        Step 9 was scheduled before step 8's output was applied. The scheduler
        counted 1 + K tokens for A in step 8 and gives 106 + 1 + K = 111. Step 8 ran
        one token, so A's true position is 107. B had no drafts in step 8, so its
        position 200 is exact.
        """
        runner = _runner(["A"])
        _run_until_b_arrives(runner)

        runner._note_async_spec_step(
            _scheduler_output(9, 7, {"A": 1 + K, "B": 1 + K}, {"A": K, "B": K})
        )
        assert _corrected_first_positions(runner, ["A", "B"], [111, 200]) == [
            107,
            200,
        ]

    def test_a_strip_that_the_scheduler_applied_is_not_removed_twice(self):
        """The scheduler applied step 8's output before step 9, so 107 is exact."""
        runner = _runner(["A"])
        _run_until_b_arrives(runner)

        runner._note_async_spec_step(
            _scheduler_output(9, 8, {"A": 1 + K, "B": 1 + K}, {"A": K, "B": K})
        )
        assert _corrected_first_positions(runner, ["A", "B"], [107, 200]) == [
            107,
            200,
        ]

    def test_the_step_after_the_correction_is_the_normal_one_step_lag(self):
        """Step 10 corrects by the rejections of step 9 only, as in steady state."""
        runner = _runner(["A"])
        _run_until_b_arrives(runner)
        so9 = _scheduler_output(9, 7, {"A": 1 + K, "B": 1 + K}, {"A": K, "B": K})
        runner._note_async_spec_step(so9)
        # Step 9 verified placeholder drafts: every draft is rejected.
        _finish_step(
            runner,
            so9,
            ["A", "B"],
            torch.tensor(
                [[22, -1, -1, -1, -1], [32, -1, -1, -1, -1]], dtype=torch.int32
            ),
            torch.zeros(2, 1 + K, dtype=torch.int32),
        )
        # The scheduler applied step 8 (minus K for A) before step 10:
        # A = 107 + 1 + K = 112 and B = 200 + 1 + K = 205. Both remove K.
        runner._note_async_spec_step(
            _scheduler_output(10, 8, {"A": 1 + K, "B": 1 + K}, {"A": K, "B": K})
        )
        assert _corrected_first_positions(runner, ["A", "B"], [112, 205]) == [
            108,
            201,
        ]

    def test_the_ab_switch_restores_the_old_correction(self, monkeypatch):
        """With the A/B switch at 0, step 9 keeps the old K-position error."""
        monkeypatch.setenv("VLLM_NEURON_ASYNC_SPEC_DROP_FIX", "0")
        runner = _runner(["A"])
        _run_until_b_arrives(runner)

        runner._note_async_spec_step(
            _scheduler_output(9, 7, {"A": 1 + K, "B": 1 + K}, {"A": K, "B": K})
        )
        assert _corrected_first_positions(runner, ["A", "B"], [111, 200]) == [
            111,
            200,
        ]


class TestSchedulerStepStamps:
    @pytest.mark.parametrize("applied_first", [False, True])
    def test_each_output_names_its_step_and_the_last_applied_step(self, applied_first):
        from vllm_neuron.vllm.core.scheduler import NeuronScheduler

        sched = SimpleNamespace(_step_id=0, _last_applied_step=0)
        first = SimpleNamespace()
        NeuronScheduler._stamp_step(sched, first)
        if applied_first:
            # The scheduler had nothing else to schedule, so it waited for step 1.
            NeuronScheduler._note_applied_step(sched, first)
        second = SimpleNamespace()
        NeuronScheduler._stamp_step(sched, second)

        assert (first._neuron_step_id, first._neuron_last_applied_step) == (1, 0)
        assert second._neuron_step_id == 2
        assert second._neuron_last_applied_step == (1 if applied_first else 0)
