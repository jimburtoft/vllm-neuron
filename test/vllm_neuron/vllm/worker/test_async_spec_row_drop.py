# SPDX-License-Identifier: Apache-2.0
"""State-machine test: a request joins a busy DI decode engine with async spec decode.

A request that joins a decode engine has no cached drafts on its first decode
step. Before the row drop, ``_drop_transition_spec_decode_if_cache_incomplete``
removed the drafts of the full batch for that step. With
``VLLM_NEURON_ASYNC_SPEC_ROW_DROP=1``, only the joining rows verify
placeholder drafts, which greedy verification always rejects. The other rows keep
their cached drafts.

The test drives the real runner methods for each step: the drop decision, the
fill of the target inputs and the drafts, the real on-device rejection sampler, the
output record, and the real position correction of the next step. A toy target
gives the greedy token of each position from a known continuation of each request.
"""

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

K = 4
# The token that a toy target gives after a wrong input token.
GARBAGE = 7


def _runner(req_ids):
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    runner = Mock(spec=NeuronModelRunner)
    runner.use_async_scheduling = True
    runner.is_spec_decode = True
    runner.on_device_sampling = True
    runner.device = torch.device("cpu")
    runner.speculative_config = Mock(
        num_speculative_tokens=K, rejection_sample_method="standard"
    )
    runner.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_consumer=True)
    )
    runner.async_execution_buffer = {}
    runner.input_batch = Mock(req_ids=list(req_ids), num_reqs=len(req_ids))
    runner.requests = {}
    runner._async_spec_transition_full_draft_cache = {}
    runner._batch_composition_changed = False
    runner._get_partial_prefill_req_ids = Mock(return_value=set())
    runner._futures_drafts_only = None
    for name in (
        "_note_async_spec_step",
        "_drop_transition_spec_decode_if_cache_incomplete",
        "_can_drop_missing_rows_only",
        "_missing_async_spec_transition_cache_req_ids",
        "_get_cached_transition_draft_pieces",
        "_row_drop_placeholder_row",
        "_fill_transition_input_and_spec_metadata_from_cache",
        "_consume_async_spec_transition_cache",
        "_cache_async_spec_transition_drafts",
        "_prune_async_spec_transition_cache",
        "_uses_async_spec_transition_cache",
        "_maybe_strip_spec_for_nonspec_step",
        "_local_step_forces_nonspec",
        "_fallback_fixup_row_width",
        "_generate_model_runner_output",
        "_get_prev_spec_tensors_for_on_device_correction",
        "_prev_output_already_applied",
        "_prev_dropped_correction",
        "_remap_prev_sampled_by_req_id",
    ):
        setattr(runner, name, getattr(NeuronModelRunner, name).__get__(runner))
    return runner


def _truth(req_id):
    """The greedy continuation of a request: the token at each absolute position."""
    base = 100 * (1 + ord(req_id[0]) - ord("A"))
    return [base + (p % 97) for p in range(512)]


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


def _set_batch(runner, req_ids):
    runner.input_batch.req_ids = list(req_ids)
    runner.input_batch.num_reqs = len(req_ids)
    runner.requests = {r: None for r in req_ids}


def _draft_rows(req_ids, positions, correct):
    """``[bs, 1 + K]`` drafter output: the next input token, then K drafts.

    ``correct[r]`` drafts of request ``r`` are right, and the rest are wrong.
    ``positions[r]`` is the position of the next input token.
    """
    rows = []
    for r in req_ids:
        t, p = _truth(r), positions[r]
        drafts = [t[p + 1 + j] if j < correct[r] else GARBAGE + 1 for j in range(K)]
        rows.append([t[p]] + drafts)
    return torch.tensor(rows, dtype=torch.int32)


def _finish_step(runner, so, req_ids, sampled, draft_token_ids):
    """Record this step's output in the async buffer, as sample_tokens does."""
    _set_batch(runner, req_ids)
    runner._draft_token_ids = draft_token_ids
    runner._generate_model_runner_output(
        Mock(sampled_token_ids=sampled, logprobs_tensors=None),
        list(req_ids),
        {r: i for i, r in enumerate(req_ids)},
        None,
        so,
    )


def _cpu_input_ids(req_ids, positions):
    """The CPU-built input IDs: the token at each row's position, then K placeholders."""
    flat = []
    for r in req_ids:
        flat += [_truth(r)[positions[r]]] + [-1] * K
    return torch.tensor(flat, dtype=torch.int32)


def _metadata(num_reqs):
    from vllm_neuron.nn.rejection_sampler import MAX_SPEC_LEN

    assert K <= MAX_SPEC_LEN
    return SimpleNamespace(
        num_draft_tokens=[K] * num_reqs,
        max_spec_len=K,
        cu_num_draft_tokens=torch.arange(1, num_reqs + 1, dtype=torch.int32) * K,
        draft_token_ids=torch.zeros(num_reqs * K, dtype=torch.int32),
        bonus_logits_indices=torch.zeros(num_reqs, dtype=torch.int64),
    )


def _toy_target(input_ids, req_ids, positions):
    """Greedy target tokens of the verify graph, ``1 + K`` for each row.

    The token after input index ``j`` is right only if every input of the row up to
    ``j`` is right (causal attention). Else it is GARBAGE.
    """
    out = []
    ids = input_ids.view(len(req_ids), 1 + K).tolist()
    for row, r in enumerate(req_ids):
        t, p = _truth(r), positions[r]
        ok = True
        for j in range(1 + K):
            ok = ok and ids[row][j] == t[p + j]
            out.append(t[p + j + 1] if ok else GARBAGE)
    return torch.tensor(out, dtype=torch.int32)


def _strip_reference(req_ids, positions):
    """The target token of each row when the full batch runs one token per row."""
    return [_truth(r)[positions[r] + 1] for r in req_ids]


def _verify(runner, so, req_ids, positions):
    """Run one batch-change verify step. Return the rejection output ``[bs, 1 + K]``."""
    from vllm_neuron.nn.rejection_sampler import rejection_sampler

    _set_batch(runner, req_ids)
    metadata = _metadata(len(req_ids))
    input_ids = runner._fill_transition_input_and_spec_metadata_from_cache(
        _cpu_input_ids(req_ids, positions), metadata
    )
    target = _toy_target(input_ids, req_ids, positions)
    return rejection_sampler(metadata, target), input_ids, metadata


def _corrected_first_positions(runner, req_ids, positions):
    """Run the real correction on this step's scheduler positions (1 + K per row)."""
    from vllm_neuron.functional.spec_decode_correction import (
        correct_spec_decode_positions_and_slot_mapping,
    )

    _set_batch(runner, req_ids)
    rows = len(req_ids)
    metadata = Mock(bonus_logits_indices=torch.zeros(rows, dtype=torch.int64))
    prev_sampled, prev_num_draft = (
        runner._get_prev_spec_tensors_for_on_device_correction(metadata)
    )
    flat = [p + i for p in positions for i in range(1 + K)]
    meta = {
        "layer": {
            "block_table_tensor": torch.zeros(rows, 16, dtype=torch.int32),
            "block_size": 64,
        }
    }
    fixed, _ = correct_spec_decode_positions_and_slot_mapping(
        torch.tensor(flat, dtype=torch.int32),
        meta,
        prev_sampled,
        prev_num_draft,
        torch.arange(rows).repeat_interleave(1 + K),
        vocab_size=100000,
    )
    return fixed.reshape(rows, 1 + K)[:, 0].tolist()


def _accepted(row):
    return sum(1 for t in row.tolist() if t != -1) - 1


# Busy engine: three requests in spec decode. Request A has all K drafts right,
# C has 2, D has none.
BUSY = ["A", "C", "D"]
CORRECT = {"A": K, "C": 2, "D": 0, "B": 3, "E": 1}


def _busy_engine(runner, positions):
    """Step 10: the busy batch runs one spec step. Its drafts fill the cache.

    The output of step 10 is all valid, so the correction of step 11 is a no-op for
    the busy rows. ``positions`` are the step-11 positions of the busy rows.
    """
    so10 = _scheduler_output(10, 9, {r: 1 + K for r in BUSY}, {r: K for r in BUSY})
    runner._note_async_spec_step(so10)
    sampled = torch.tensor(
        [_truth(r)[positions[r] - K : positions[r] + 1] for r in BUSY],
        dtype=torch.int32,
    )
    _finish_step(runner, so10, BUSY, sampled, _draft_rows(BUSY, positions, CORRECT))


def _join(runner, step_id, last_applied, req_ids, positions):
    """A batch-change step where the scheduler gives every request K placeholders."""
    so = _scheduler_output(
        step_id, last_applied, {r: 1 + K for r in req_ids}, {r: K for r in req_ids}
    )
    runner._note_async_spec_step(so)
    runner._batch_composition_changed = True
    runner._drop_transition_spec_decode_if_cache_incomplete(so)
    return so


class TestOneJoinOnABusyEngine:
    POS = {"A": 120, "C": 200, "D": 300, "B": 49}

    def _run_join(self, runner):
        _busy_engine(runner, self.POS)
        req_ids = BUSY + ["B"]
        so = _join(runner, 11, 9, req_ids, self.POS)
        return so, req_ids

    def test_only_the_joining_row_loses_its_drafts(self):
        runner = _runner(BUSY)
        so, req_ids = self._run_join(runner)

        # The step stays a spec step with the scheduler's counts.
        assert set(so.scheduled_spec_decode_tokens) == set(req_ids)
        assert so.num_scheduled_tokens == {r: 1 + K for r in req_ids}
        assert so.total_num_scheduled_tokens == len(req_ids) * (1 + K)
        assert runner._async_spec_row_drop_req_ids == {"B"}
        assert runner._async_spec_dropped_drafts == {}
        _set_batch(runner, req_ids)
        assert runner._local_step_forces_nonspec(so) is False
        # Every row keeps the 1 + K width, so the async token fixup maps each row.
        assert runner._fallback_fixup_row_width(so) == 1 + K

        out, input_ids, metadata = _verify(runner, so, req_ids, self.POS)
        rows = input_ids.view(len(req_ids), 1 + K).tolist()
        b_first = _truth("B")[self.POS["B"]]
        # The joining row runs its CPU-built token, and its draft inputs repeat it.
        assert rows[3] == [b_first] * (1 + K)
        # The rejection sampler gets -1 drafts for the joining row only.
        drafts = metadata.draft_token_ids.view(len(req_ids), K).tolist()
        assert drafts[3] == [-1] * K
        assert all(t != -1 for row in drafts[:3] for t in row)
        # The embedding gets a token in the vocabulary in each live slot.
        assert all(t >= 0 for row in rows for t in row)

        # The busy rows accept their cached drafts. The joining row accepts none.
        assert [_accepted(r) for r in out] == [K, 2, 0, 0]
        # The target token of every row is the token of the full-batch strip.
        assert out[:, 0].tolist() == _strip_reference(req_ids, self.POS)
        assert out[3].tolist() == [_truth("B")[self.POS["B"] + 1]] + [-1] * K

    def test_the_next_step_corrects_every_row_by_its_rejections(self):
        """Step 12 was scheduled before step 11's output was applied."""
        runner = _runner(BUSY)
        so, req_ids = self._run_join(runner)
        out, _, _ = _verify(runner, so, req_ids, self.POS)
        _finish_step(
            runner,
            so,
            req_ids,
            out,
            _draft_rows(
                req_ids,
                {r: self.POS[r] + 1 + _accepted(out[i]) for i, r in enumerate(req_ids)},
                CORRECT,
            ),
        )
        assert runner.async_execution_buffer["prev_dropped_drafts"] == {}

        runner._note_async_spec_step(
            _scheduler_output(
                12, 10, {r: 1 + K for r in req_ids}, {r: K for r in req_ids}
            )
        )
        sched = [self.POS[r] + 1 + K for r in req_ids]
        # A accepted K, C 2, D 0 and B 0. B removes its K placeholder drafts.
        assert _corrected_first_positions(runner, req_ids, sched) == [
            self.POS["A"] + 1 + K,
            self.POS["C"] + 3,
            self.POS["D"] + 1,
            self.POS["B"] + 1,
        ]

    def test_an_applied_output_is_not_corrected_twice(self):
        """The scheduler applied step 11's output before step 12."""
        runner = _runner(BUSY)
        so, req_ids = self._run_join(runner)
        out, _, _ = _verify(runner, so, req_ids, self.POS)
        _finish_step(runner, so, req_ids, out, _draft_rows(req_ids, self.POS, CORRECT))
        runner._note_async_spec_step(
            _scheduler_output(
                12, 11, {r: 1 + K for r in req_ids}, {r: K for r in req_ids}
            )
        )
        true = [self.POS[r] + 1 + _accepted(out[i]) for i, r in enumerate(req_ids)]
        assert _corrected_first_positions(runner, req_ids, true) == true

    def test_the_placeholder_draft_is_rejected_when_the_target_repeats_the_input(self):
        """A target token can equal the repeated input token. The -1 draft never does."""
        from vllm_neuron.nn.rejection_sampler import rejection_sampler

        runner = _runner(BUSY)
        so, req_ids = self._run_join(runner)
        _set_batch(runner, req_ids)
        metadata = _metadata(len(req_ids))
        input_ids = runner._fill_transition_input_and_spec_metadata_from_cache(
            _cpu_input_ids(req_ids, self.POS), metadata
        )
        # A target that predicts the input token at every position of every row.
        out = rejection_sampler(metadata, input_ids.clone())
        assert _accepted(out[3]) == 0
        assert out[3, 0].item() == input_ids[3 * (1 + K)].item()

    def test_the_cached_rows_are_consumed(self):
        runner = _runner(BUSY)
        so, req_ids = self._run_join(runner)
        _verify(runner, so, req_ids, self.POS)
        assert runner._async_spec_transition_full_draft_cache == {}


class TestNearSimultaneousJoins:
    POS = {"A": 120, "C": 200, "D": 300, "B": 49, "E": 77}

    def test_two_joins_in_the_same_step(self):
        runner = _runner(BUSY)
        _busy_engine(runner, self.POS)
        req_ids = BUSY + ["B", "E"]
        so = _join(runner, 11, 9, req_ids, self.POS)
        assert runner._async_spec_row_drop_req_ids == {"B", "E"}
        assert set(so.scheduled_spec_decode_tokens) == set(req_ids)

        out, _, _ = _verify(runner, so, req_ids, self.POS)
        assert [_accepted(r) for r in out] == [K, 2, 0, 0, 0]
        assert out[:, 0].tolist() == _strip_reference(req_ids, self.POS)

        _finish_step(runner, so, req_ids, out, _draft_rows(req_ids, self.POS, CORRECT))
        runner._note_async_spec_step(
            _scheduler_output(
                12, 10, {r: 1 + K for r in req_ids}, {r: K for r in req_ids}
            )
        )
        sched = [self.POS[r] + 1 + K for r in req_ids]
        true = [self.POS[r] + 1 + _accepted(out[i]) for i, r in enumerate(req_ids)]
        assert _corrected_first_positions(runner, req_ids, sched) == true

    def test_joins_in_consecutive_steps(self):
        """B joins in step 11 and E in step 12. B has real drafts in step 12."""
        runner = _runner(BUSY)
        pos = dict(self.POS)
        _busy_engine(runner, pos)

        # Step 11: B joins.
        req11 = BUSY + ["B"]
        so11 = _join(runner, 11, 9, req11, pos)
        assert runner._async_spec_row_drop_req_ids == {"B"}
        out11, _, _ = _verify(runner, so11, req11, pos)
        assert [_accepted(r) for r in out11] == [K, 2, 0, 0]
        # The true step-12 positions. The drafter proposes from them for every row,
        # also for B, because step 11 ran the spec decode graph.
        pos12 = {r: pos[r] + 1 + _accepted(out11[i]) for i, r in enumerate(req11)}
        _finish_step(runner, so11, req11, out11, _draft_rows(req11, pos12, CORRECT))

        # Step 12: E joins. The scheduler has not applied step 11, so it counts
        # 1 + K for each step-11 row.
        req12 = req11 + ["E"]
        so12 = _join(runner, 12, 10, req12, {**pos12, "E": pos["E"]})
        assert runner._async_spec_row_drop_req_ids == {"E"}
        sched12 = [pos[r] + 1 + K for r in req11] + [pos["E"]]
        assert _corrected_first_positions(runner, req12, sched12) == [
            pos12[r] for r in req11
        ] + [pos["E"]]
        pos12["E"] = pos["E"]
        out12, _, metadata = _verify(runner, so12, req12, pos12)
        # B now verifies its real drafts (3 right). E verifies placeholders.
        assert [_accepted(r) for r in out12] == [K, 2, 0, 3, 0]
        assert metadata.draft_token_ids.view(len(req12), K)[4].tolist() == [-1] * K
        assert out12[:, 0].tolist() == _strip_reference(req12, pos12)
        pos13 = {r: pos12[r] + 1 + _accepted(out12[i]) for i, r in enumerate(req12)}
        _finish_step(runner, so12, req12, out12, _draft_rows(req12, pos13, CORRECT))

        # Step 13: no batch change. The scheduler has applied step 11 only.
        runner._note_async_spec_step(
            _scheduler_output(13, 11, {r: 1 + K for r in req12}, {r: K for r in req12})
        )
        sched13 = [pos12[r] + 1 + K for r in req12]
        assert _corrected_first_positions(runner, req12, sched13) == [
            pos13[r] for r in req12
        ]


class TestFullBatchStripStays:
    POS = {"A": 120, "C": 200, "D": 300, "B": 49}

    def _assert_full_strip(self, runner, so, req_ids):
        assert so.scheduled_spec_decode_tokens == {}
        assert so.num_scheduled_tokens == {r: 1 for r in req_ids}
        assert runner._async_spec_row_drop_req_ids == set()
        assert runner._async_spec_dropped_drafts == {r: K for r in req_ids}

    def test_the_ab_switch_restores_the_full_batch_strip(self, monkeypatch, caplog):
        monkeypatch.setenv("VLLM_NEURON_ASYNC_SPEC_ROW_DROP", "0")
        runner = _runner(BUSY)
        _busy_engine(runner, self.POS)
        req_ids = BUSY + ["B"]
        with caplog.at_level(logging.WARNING):
            so = _join(runner, 11, 9, req_ids, self.POS)
        self._assert_full_strip(runner, so, req_ids)
        assert "Missing async spec transition drafts" in caplog.text

    @pytest.mark.parametrize("case", ["cpu_sampling", "synthetic"])
    def test_an_unsafe_rejection_sampler_keeps_the_full_batch_strip(self, case):
        runner = _runner(BUSY)
        if case == "cpu_sampling":
            runner.on_device_sampling = False
        else:
            runner.speculative_config.rejection_sample_method = "synthetic"
        _busy_engine(runner, self.POS)
        req_ids = BUSY + ["B"]
        so = _join(runner, 11, 9, req_ids, self.POS)
        self._assert_full_strip(runner, so, req_ids)

    def test_a_request_without_drafts_keeps_the_full_batch_strip(self):
        runner = _runner(BUSY)
        _busy_engine(runner, self.POS)
        so = _scheduler_output(
            11,
            9,
            {**{r: 1 + K for r in BUSY + ["B"]}, "E": 1},
            {r: K for r in BUSY + ["B"]},
        )
        runner._note_async_spec_step(so)
        runner._batch_composition_changed = True
        runner._drop_transition_spec_decode_if_cache_incomplete(so)
        assert so.scheduled_spec_decode_tokens == {}
        assert runner._async_spec_row_drop_req_ids == set()
        assert runner._async_spec_dropped_drafts == {r: K for r in BUSY + ["B"]}

    def test_a_group_strip_after_a_row_drop_drops_every_row(self):
        """A DP peer votes non-spec after the row drop. Every row then runs 1 token."""
        runner = _runner(BUSY)
        _busy_engine(runner, self.POS)
        req_ids = BUSY + ["B"]
        so = _join(runner, 11, 9, req_ids, self.POS)
        assert runner._async_spec_row_drop_req_ids == {"B"}
        _set_batch(runner, req_ids)
        runner._maybe_strip_spec_for_nonspec_step(so, False, True)
        self._assert_full_strip(runner, so, req_ids)


# The ops that the batch-change fill already runs on the Neuron device in the
# full-batch path: a slice of a cached row, a cat of the rows, and a host-to-device
# copy. ``Tensor.repeat`` is not in this set. On the device, its copy into a
# strided view of the output fails with "Expected self.is_contiguous()".
_DEVICE_SAFE_OPS = {
    "aten._to_copy.default",
    "aten.slice.Tensor",
    "aten.cat.default",
}


def _device_op_guard():
    """A dispatch mode that records each op on a ``meta`` tensor outside the safe set.

    The ``meta`` device is the stand-in for the Neuron device. A CPU test cannot
    see a device-only failure, so this guard checks the op set instead.
    """
    from torch.utils._python_dispatch import TorchDispatchMode

    class _Guard(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.bad = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            tensors = [
                t for t in (*args, *kwargs.values(), out) if isinstance(t, torch.Tensor)
            ]
            for a in args:
                if isinstance(a, (list, tuple)):
                    tensors += [t for t in a if isinstance(t, torch.Tensor)]
            on_device = any(t.device.type == "meta" for t in tensors)
            if on_device and str(func) not in _DEVICE_SAFE_OPS:
                self.bad.append(str(func))
            return out

    return _Guard()


class TestPlaceholderRowDeviceOps:
    """The placeholder row must use only ops that the Neuron device supports.

    CI run 39846163293 failed on the device in each row-drop arm.
    ``first.repeat(1 + n_draft)`` on the device of the cached rows raised
    "Expected self.is_contiguous() to be true". The CPU tests passed because
    every tensor was on the CPU.
    """

    DEVICE = torch.device("meta")

    def test_the_placeholder_row_does_host_ops_and_one_copy(self):
        runner = _runner(BUSY)
        input_ids = torch.tensor(
            [9, -1, -1, -1, -1, 5, -1, -1, -1, -1], dtype=torch.int32
        )
        guard = _device_op_guard()
        with guard:
            full_row, drafts = runner._row_drop_placeholder_row(
                input_ids, 5, K, self.DEVICE
            )
        assert guard.bad == []
        assert full_row.device == self.DEVICE and drafts.device == self.DEVICE
        assert full_row.shape == (1 + K,) and drafts.shape == (K,)
        assert full_row.dtype == torch.int32 and drafts.dtype == torch.int32
        assert full_row.is_contiguous() and drafts.is_contiguous()

        # The same call on the CPU gives the values.
        full_row, drafts = runner._row_drop_placeholder_row(
            input_ids, 5, K, torch.device("cpu")
        )
        assert full_row.tolist() == [5] * (1 + K)
        assert drafts.tolist() == [-1] * K

    def test_the_join_pieces_use_device_safe_ops(self):
        """The cached rows are on the device. The placeholder row goes there too."""
        runner = _runner(BUSY)
        positions = {"A": 120, "C": 200, "D": 300, "B": 49}
        rows = _draft_rows(BUSY, positions, CORRECT)
        for i, r in enumerate(BUSY):
            runner._async_spec_transition_full_draft_cache[r] = rows[i].to(self.DEVICE)
        req_ids = BUSY + ["B"]
        guard = _device_op_guard()
        with guard:
            pieces = runner._get_cached_transition_draft_pieces(
                req_ids,
                [K] * len(req_ids),
                input_ids=_cpu_input_ids(req_ids, positions),
                row_drop_req_ids={"B"},
            )
        assert guard.bad == []
        full_flat, drafts_flat = pieces
        assert full_flat.device == self.DEVICE
        assert full_flat.shape == (len(req_ids) * (1 + K),)
        assert drafts_flat.shape == (len(req_ids) * K,)
