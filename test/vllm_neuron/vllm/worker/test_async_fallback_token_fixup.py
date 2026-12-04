# SPDX-License-Identifier: Apache-2.0
"""Tests for the async CPU-fallback token fixup.

The defect these cover: a CPU-built decode ``input_ids`` gathers ``token_ids_cpu`` at a
scheduler-advanced read cursor, but the write cursor only advances on the ranks and steps
that materialize an async output. On a rank that is not upstream's ``output_rank`` the gather
therefore reads a slot that rank never wrote, and a stale-but-valid token enters decode.

``test_fixup_overwrites_stale_gathered_token`` is the test that fails without the fix: it
builds the lagging-cursor state and asserts the submitted token is the one actually sampled.
"""

from contextlib import contextmanager, nullcontext
from unittest.mock import MagicMock, Mock

import pytest
import torch


def _stand_in_runner(runner):
    """Report the earlier swap path on a stand-in runner.

    The in-graph reorder needs a loaded model that declares it consumes the reorder
    arguments. A stand-in runner has no model, so these tests exercise the swap path that
    the runner used before the reorder existed.
    """
    runner._use_async_reorder = lambda: False
    # A stand-in is a Mock, so _batch_mutation_lock() would return a Mock and
    # `with` would raise. The lock only serialises this runner against its own
    # async-output thread, and a stand-in has no such thread, so a null context is
    # the faithful stand-in. See NeuronModelRunner._batch_mutation_lock.
    runner._batch_mutation_lock = nullcontext
    # The fixup reads its row width from this helper. A Mock would return a Mock.
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    runner._fallback_fixup_row_width = lambda scheduler_output: (
        NeuronModelRunner._fallback_fixup_row_width(runner, scheduler_output)
    )
    return runner


@pytest.fixture(autouse=True)
def mock_parallel_groups(monkeypatch):
    """Mock parallel state to avoid 'group is not initialized' errors."""
    import vllm.distributed.parallel_state as ps
    import vllm_neuron.vllm.worker.neuron_model_runner as nmr

    mock_tp = MagicMock()
    mock_tp.rank_in_group = 0
    monkeypatch.setattr(ps, "get_tp_group", MagicMock(return_value=mock_tp))
    monkeypatch.setattr(ps, "get_pp_group", MagicMock(return_value=None))
    monkeypatch.setattr(nmr, "get_tp_group", MagicMock(return_value=mock_tp))
    monkeypatch.setattr(nmr, "get_pp_group", MagicMock(return_value=None))


_PROMPT_LEN = 10


def _runner(req_ids, prev_req_ids, prev_sampled, num_computed=None):
    """A runner whose buffered async output holds ``prev_sampled`` for ``prev_req_ids``.

    ``num_computed`` is the per-row ``num_computed_tokens_cpu`` used by the
    real ``_is_decode_row`` bound below; it defaults to a fully-decoded batch
    (every row past its prompt). A row with ``num_computed < _PROMPT_LEN`` is a
    prefill / last-token-recompute row.
    """
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    model_runner_output = Mock()
    model_runner_output.req_ids = list(prev_req_ids)
    model_runner_output.sampled_token_ids = prev_sampled

    async_output = Mock()
    async_output.model_runner_output = model_runner_output
    async_output.is_all_partial_prefill = Mock(return_value=False)

    if num_computed is None:
        num_computed = [_PROMPT_LEN] * len(req_ids)

    runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
    runner.use_async_scheduling = True
    runner.async_execution_buffer = {"async_output": async_output}
    # The fixup asserts its caller materialized this step; these tests exercise
    # the post-materialize path, so satisfy the precondition explicitly.
    runner._async_output_materialized_this_step = True
    runner.input_batch = Mock()
    runner.input_batch.req_ids = list(req_ids)
    runner.input_batch.num_reqs = len(req_ids)
    runner.input_batch.num_computed_tokens_cpu = list(num_computed)
    runner.requests = {r: Mock(num_prompt_tokens=_PROMPT_LEN) for r in req_ids}
    # Bind the real validator so the fixup's post-write check is exercised
    # rather than swallowed by the Mock.
    runner.vocab_size = 1000
    runner.speculative_config = None
    runner._validate_token_ids = NeuronModelRunner._validate_token_ids.__get__(runner)
    # Bind both the per-row primitive AND the batch-wide _is_decode (which the fix
    # no longer calls) from the same request state, so a mutation that reinstates
    # the batch-wide veto is faithfully exercised rather than masked by a mock.
    runner._is_decode_row = NeuronModelRunner._is_decode_row.__get__(runner)
    runner._is_decode = NeuronModelRunner._is_decode.__get__(runner)
    runner._fallback_fixup_row_width = (
        NeuronModelRunner._fallback_fixup_row_width.__get__(runner)
    )
    runner._apply_async_fallback_token_fixup = (
        NeuronModelRunner._apply_async_fallback_token_fixup.__get__(runner)
    )
    return runner


def _decode_scheduler_output(req_ids, tokens_per_req=1, padded_per_req=None):
    """Scheduler output for the fixup. The gate reads the PADDED per-request
    count (``num_scheduled_tokens_padded``); ``padded_per_req`` may be a scalar
    or a per-req dict, and defaults to ``tokens_per_req`` (a decode row:
    padded == unpadded == 1)."""
    scheduler_output = Mock()
    scheduler_output.num_scheduled_tokens = {r: tokens_per_req for r in req_ids}
    if padded_per_req is None:
        scheduler_output.num_scheduled_tokens_padded = {
            r: tokens_per_req for r in req_ids
        }
    elif isinstance(padded_per_req, dict):
        scheduler_output.num_scheduled_tokens_padded = dict(padded_per_req)
    else:
        scheduler_output.num_scheduled_tokens_padded = {
            r: padded_per_req for r in req_ids
        }
    return scheduler_output


class TestApplyAsyncFallbackTokenFixup:
    def test_fixup_overwrites_stale_gathered_token(self):
        """THE TEST THAT FAILS WITHOUT THE FIX.

        Models an off-rank fallback step: the previous step sampled 42, but this rank's
        write cursor never advanced, so the host gather produced a stale 5. The submitted
        token must be 42.
        """
        runner = _runner(["req0"], ["req0"], [[42]])
        stale = torch.tensor([5], dtype=torch.int32)

        result = runner._apply_async_fallback_token_fixup(
            stale, _decode_scheduler_output(["req0"])
        )

        assert result.tolist() == [42]

    def test_fixup_maps_by_req_id_not_position(self):
        """condense() may reorder the batch between the two steps, so the token must
        follow its request rather than its slot."""
        runner = _runner(["reqB", "reqA"], ["reqA", "reqB"], [[11], [22]])
        stale = torch.tensor([0, 0], dtype=torch.int32)

        result = runner._apply_async_fallback_token_fixup(
            stale, _decode_scheduler_output(["reqB", "reqA"])
        )

        assert result.tolist() == [22, 11]

    def test_rows_absent_from_previous_step_keep_the_host_gather(self):
        """A newly admitted request has no previous-step token; add_request writes its
        history on every rank, so its gathered value is already correct."""
        runner = _runner(["req0", "reqNew"], ["req0"], [[42]])
        gathered = torch.tensor([5, 777], dtype=torch.int32)

        result = runner._apply_async_fallback_token_fixup(
            gathered, _decode_scheduler_output(["req0", "reqNew"])
        )

        assert result.tolist() == [42, 777]

    def test_padding_rows_are_untouched(self):
        """Decode batch padding appends zero rows past num_reqs; they must stay zero."""
        runner = _runner(["req0"], ["req0"], [[42]])
        padded = torch.tensor([5, 0, 0, 0], dtype=torch.int32)

        result = runner._apply_async_fallback_token_fixup(
            padded, _decode_scheduler_output(["req0"])
        )

        assert result.tolist() == [42, 0, 0, 0]

    def test_out_of_vocab_sampled_token_raises(self):
        """The sampler is not range-checked on the non-spec path, and these writes
        bypass the prep-time validation, so an out-of-vocab id must still raise
        rather than reach the embedding as a silent wrong row."""
        runner = _runner(["req0"], ["req0"], [[4242]])
        gathered = torch.tensor([5], dtype=torch.int32)

        with pytest.raises(ValueError, match="out of range"):
            runner._apply_async_fallback_token_fixup(
                gathered, _decode_scheduler_output(["req0"])
            )

    def test_in_vocab_sampled_token_does_not_raise(self):
        """Guards the validator's polarity: a legal id must pass through."""
        runner = _runner(["req0"], ["req0"], [[999]])
        gathered = torch.tensor([5], dtype=torch.int32)

        result = runner._apply_async_fallback_token_fixup(
            gathered, _decode_scheduler_output(["req0"])
        )

        assert result.tolist() == [999]

    def test_two_consecutive_steps_track_a_multi_step_cursor_gap(self):
        """The defect is a cursor that lags by more than one step: ranks off the
        output rank only advance token_ids_cpu on fallback steps. Each fallback
        must submit the token sampled immediately before it, not the one the
        stale host slot still holds."""
        runner = _runner(["req0"], ["req0"], [[42]])

        first = runner._apply_async_fallback_token_fixup(
            torch.tensor([5], dtype=torch.int32), _decode_scheduler_output(["req0"])
        )
        assert first.tolist() == [42]

        # Several steps later the host slot is staler still, and the buffer now
        # holds a newer sampled token.
        buffered = runner.async_execution_buffer["async_output"]
        buffered.model_runner_output.sampled_token_ids = [[77]]
        second = runner._apply_async_fallback_token_fixup(
            torch.tensor([5], dtype=torch.int32), _decode_scheduler_output(["req0"])
        )

        assert second.tolist() == [77]

    def test_input_ids_shorter_than_num_reqs_bails_out(self):
        """A short input_ids cannot be indexed per row; decline instead of IndexError."""
        runner = _runner(["req0", "req1"], ["req0", "req1"], [[42], [43]])
        short = torch.tensor([5], dtype=torch.int32)

        result = runner._apply_async_fallback_token_fixup(
            short, _decode_scheduler_output(["req0", "req1"])
        )

        assert result.tolist() == [5]

    def test_req_ids_beyond_num_reqs_are_not_written(self):
        """``req_ids`` may hold stale entries past ``num_reqs``; they own no row."""
        runner = _runner(["req0", "stale1"], ["req0", "stale1"], [[42], [99]])
        runner.input_batch.num_reqs = 1
        gathered = torch.tensor([5, 7], dtype=torch.int32)

        result = runner._apply_async_fallback_token_fixup(
            gathered, _decode_scheduler_output(["req0"])
        )

        assert result.tolist() == [42, 7]

    def test_padded_prefill_row_bails_out_on_the_padded_layout(self):
        """A 1-token prefill is padded to a bucket, so its row spans several
        input_ids slots and the row->request mapping no longer holds. The gate
        reads the PADDED count (not the unpadded 1), so the batch bails and the
        prompt row is never overwritten.

        A batch mixing this padded prefill with a real decode must bail on the
        whole batch: writing a decode token at its request *index* would land in
        the prefill's padding, since row-space != request-space once padded.
        """
        runner = _runner(
            ["reqP", "reqD"], ["reqD"], [[42]], num_computed=[9, _PROMPT_LEN]
        )
        # Layout: [reqP_prompt, reqP_pad, reqP_pad, reqP_pad, reqD_decode]
        padded = torch.tensor([7, 0, 0, 0, 5], dtype=torch.int32)

        result = runner._apply_async_fallback_token_fixup(
            padded,
            _decode_scheduler_output(
                ["reqP", "reqD"], padded_per_req={"reqP": 4, "reqD": 1}
            ),
        )

        assert result.tolist() == [7, 0, 0, 0, 5]

    def test_mixed_batch_corrects_decodes_and_preserves_a_one_token_prefill(self):
        """THE TEST THAT FAILS WITHOUT PER-ROW ELIGIBILITY.

        The isolated-decode bench connector admits a KV consumer at
        ``prompt_len - 1`` and the scheduler intentionally schedules it as a
        one-token row alongside genuine decodes. Its row is one token, so the
        batch keeps a clean 1:1 row->request layout, but the request is NOT in
        decode phase (num_computed < num_prompt).

        Before the fix the batch-wide ``_is_decode()`` returned False for the
        whole batch on account of that single row, so every genuine decode on a
        lagging rank kept its stale gathered token. The fix gates per row: the
        decode rows are corrected from the previous sampler output, and the
        one-token prefill row keeps its prompt token (it is not overwritten with
        the KV consumer's own previous sample).

        reqD is a decode (num_computed == prompt); reqK is the KV-consumer
        last-token recompute (num_computed == prompt - 1). Both are one-token
        rows. The gather is stale (5) for reqD; the previous step sampled 42.
        """
        runner = _runner(
            ["reqD", "reqK"],
            ["reqD", "reqK"],
            [[42], [99]],
            num_computed=[_PROMPT_LEN, _PROMPT_LEN - 1],
        )
        gathered = torch.tensor([5, 7], dtype=torch.int32)

        result = runner._apply_async_fallback_token_fixup(
            gathered, _decode_scheduler_output(["reqD", "reqK"])
        )

        # Decode row corrected to the sampled token; KV-consumer row untouched.
        assert result.tolist() == [42, 7]

    def test_multi_token_rows_bail_out(self):
        """With more than one token per row the row->request mapping no longer holds
        (prefill, or spec decode's 1+num_spec), so the fixup must decline rather than
        misattribute a token."""
        runner = _runner(["req0"], ["req0"], [[42]])
        gathered = torch.tensor([5, 6], dtype=torch.int32)

        result = runner._apply_async_fallback_token_fixup(
            gathered, _decode_scheduler_output(["req0"], tokens_per_req=2)
        )

        assert result.tolist() == [5, 6]

    def test_unmaterialized_device_future_is_left_alone(self):
        """If sampled_token_ids is still a tensor the materialize declined; reading it
        would force the future, so the fixup must decline."""
        runner = _runner(["req0"], ["req0"], torch.tensor([42], dtype=torch.int32))
        gathered = torch.tensor([5], dtype=torch.int32)

        result = runner._apply_async_fallback_token_fixup(
            gathered, _decode_scheduler_output(["req0"])
        )

        assert result.tolist() == [5]

    def test_empty_previous_sample_is_left_alone(self):
        """A request whose previous-step sample was dropped (partial prefill, skip-emit)
        contributes no token."""
        runner = _runner(["req0"], ["req0"], [[]])
        gathered = torch.tensor([5], dtype=torch.int32)

        result = runner._apply_async_fallback_token_fixup(
            gathered, _decode_scheduler_output(["req0"])
        )

        assert result.tolist() == [5]

    def test_no_buffered_output_is_left_alone(self):
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        runner.async_execution_buffer = {}
        runner._async_output_materialized_this_step = True
        runner._apply_async_fallback_token_fixup = (
            NeuronModelRunner._apply_async_fallback_token_fixup.__get__(runner)
        )
        gathered = torch.tensor([5], dtype=torch.int32)

        result = runner._apply_async_fallback_token_fixup(
            gathered, _decode_scheduler_output(["req0"])
        )

        assert result.tolist() == [5]

    def test_calling_without_materializing_this_step_raises(self):
        """The fixup's precondition is enforced, not merely documented.

        Reading back a previous step's token requires that this step materialized
        the async output. A caller that skipped the materialize would otherwise
        get a silent no-op and proceed on stale tokens.
        """
        runner = _runner(["req0"], ["req0"], [[42]])
        runner._async_output_materialized_this_step = False
        gathered = torch.tensor([5], dtype=torch.int32)

        with pytest.raises(AssertionError, match="_materialize_pending_async_output"):
            runner._apply_async_fallback_token_fixup(
                gathered, _decode_scheduler_output(["req0"])
            )

    def test_spec_decode_bonus_token_is_the_last_accepted(self):
        """After a spec step the row's next input is the LAST token of the accepted run,
        not the first."""
        runner = _runner(["req0"], ["req0"], [[7, 8, 9]])
        gathered = torch.tensor([5], dtype=torch.int32)

        result = runner._apply_async_fallback_token_fixup(
            gathered, _decode_scheduler_output(["req0"])
        )

        assert result.tolist() == [9]


class TestReachedOnTheDecliningStep:
    """The fixup is unconditional: no env var, no opt-out."""

    def _drive_execute_model(
        self,
        monkeypatch,
        swap_declines=True,
        real_fixup=False,
        stale_token=5,
        sampled_token=42,
        dcp_rank=0,
        events=None,
    ):
        """Drive execute_model once down the async path.

        ``real_fixup`` binds the production fixup instead of a pass-through mock,
        so the caller can assert on the token actually submitted to the forward.
        ``stale_token`` is what the host gather returns on the re-prep (the
        lagging-cursor value); ``sampled_token`` is what the previous step's
        sampler output holds. ``dcp_rank`` sets the rank this worker reports.
        ``events``, when given, gets "kv" when the KV connector context is
        entered (upstream starts the loads there) and "forward" at the forward.
        """
        from vllm_neuron.vllm.worker import neuron_model_runner as nmr
        from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

        pending_output = Mock()
        pending_output.get_output = Mock()
        pending_output.is_all_partial_prefill = Mock(return_value=False)
        pending_output.model_runner_output = Mock()
        pending_output.model_runner_output.req_ids = ["req0"]
        pending_output.model_runner_output.sampled_token_ids = [[sampled_token]]

        runner = _stand_in_runner(Mock(spec=NeuronModelRunner))
        runner.model = object()
        runner.mm_encoder_only = False
        runner.mm_language_model_only = False
        runner.execute_model_state = None
        runner.use_async_scheduling = True
        # Non-producer decode runner: materialize must run (not be skipped).
        runner._pure_producer = False
        runner.async_execution_buffer = {
            "async_output": pending_output,
            "futures_sampled_token_ids": torch.tensor([123], dtype=torch.int32),
            "prev_req_ids_ordered": ["req0"],
        }
        runner._materialize_pending_async_output = (
            NeuronModelRunner._materialize_pending_async_output.__get__(runner)
        )
        # Returning the same object signals "swap declined" (the CPU-fallback
        # path); returning a different tensor signals the device future was
        # accepted, which must skip the fixup entirely.
        runner._maybe_swap_async_input_ids = Mock(
            side_effect=(lambda ids: ids)
            if swap_declines
            else (lambda ids: torch.full_like(ids, 55))
        )
        runner._fill_transition_input_and_spec_metadata_from_cache = Mock(
            side_effect=lambda input_ids, spec_decode_metadata: input_ids
        )
        if real_fixup:
            runner._validate_token_ids = NeuronModelRunner._validate_token_ids.__get__(
                runner
            )
            runner.speculative_config = None
            # req0 is a genuine decode row (num_computed == num_prompt), so the
            # per-row eligibility check admits it and the fixup runs.
            runner.requests = {"req0": Mock(num_prompt_tokens=1)}
            runner._is_decode_row = NeuronModelRunner._is_decode_row.__get__(runner)
            runner._apply_async_fallback_token_fixup = (
                NeuronModelRunner._apply_async_fallback_token_fixup.__get__(runner)
            )
        else:
            runner._apply_async_fallback_token_fixup = Mock(
                side_effect=lambda ids, _so: ids
            )
        runner._batch_composition_changed = False
        runner._update_states = Mock()
        runner._is_decode = Mock(return_value=True)
        runner._register_requests_for_replacement = Mock()
        runner._drop_transition_spec_decode_if_cache_incomplete = Mock()
        runner._async_steps = 0
        runner._sync_fallback_steps = 0
        runner.input_batch = Mock()
        runner.input_batch.req_ids = ["req0"]
        runner.input_batch.num_reqs = 1
        # req0 has computed all its prompt tokens: a genuine decode row for the
        # per-row eligibility check bound in the real_fixup branch above.
        runner.input_batch.num_computed_tokens_cpu = [1]
        runner.device = torch.device("cpu")
        runner.vocab_size = 128
        runner.on_device_sampling = True
        runner.neuron_config = Mock(enable_structured_outputs=False)
        runner.encoder_neuron_config = None
        runner.supports_mm_inputs = False
        runner._get_grammar_bitmask = Mock(return_value=None)
        runner._build_noop_logit_mask = Mock(return_value=None)
        runner._pad_logit_mask_for_decode = Mock(side_effect=lambda mask, _: mask)
        runner.vllm_config = Mock()
        runner.maybe_get_kv_connector_output = Mock(return_value=nullcontext(None))
        runner._kv_cache_dump_context = Mock(return_value=nullcontext())
        runner._execute_model_forward = Mock(
            return_value=(torch.tensor([7], dtype=torch.int32), None, None)
        )
        if events is not None:

            @contextmanager
            def _kv_context(_scheduler_output):
                events.append("kv")
                yield None

            runner.maybe_get_kv_connector_output = _kv_context
            runner._execute_model_forward.side_effect = lambda *_a, **_k: (
                events.append("forward")
                or (torch.tensor([7], dtype=torch.int32), None, None)
            )

        # The rank this worker reports. Only rank 0 is upstream's output_rank at
        # TP>1/PP=1, so a non-zero value models a lagging-cursor worker.
        runner.rank = dcp_rank
        runner._cp_rank = dcp_rank

        positions = torch.arange(1)
        # Second entry is the re-prep after materialize: it carries the value the
        # host gather produced. Under the defect that is the STALE token, because
        # this rank's write cursor never advanced past it.
        prepared = [
            (
                torch.zeros(1, dtype=torch.int32),
                positions,
                positions,
                {},
                None,
                None,
                {},
            ),
            (
                torch.full((1,), stale_token, dtype=torch.int32),
                positions,
                positions,
                {},
                None,
                None,
                {},
            ),
        ]
        runner._prepare_model_input = Mock(
            side_effect=lambda _so, **kw: prepared.pop(0)
        )

        scheduler_output = Mock()
        scheduler_output.num_scheduled_tokens = {"req0": 1}
        scheduler_output.num_scheduled_tokens_padded = {"req0": 1}
        scheduler_output.total_num_scheduled_tokens = 1
        scheduler_output.scheduled_new_reqs = []
        scheduler_output.scheduled_cached_reqs = Mock(req_ids=["req0"])

        monkeypatch.setattr(nmr, "set_forward_context", lambda *_a: nullcontext())

        NeuronModelRunner.execute_model(runner, scheduler_output)
        return runner

    def test_declining_step_applies_the_fixup_with_no_env_var_set(self, monkeypatch):
        """Goal: the correction is reached with nothing configured.

        Expected value: derived from the code path, not from a golden — on a
        declining async step the fixup must be invoked exactly once. The env var
        is explicitly unset so the assertion cannot be satisfied by inherited
        environment.

        A failure means the call site was re-gated behind a flag, or removed, and
        the stale-token defect is live again for every deployment that has not
        opted in. Replaces the former flag-gating pair.
        """
        monkeypatch.delenv("VLLM_NEURON_ASYNC_FALLBACK_TOKEN_FIXUP", raising=False)
        runner = self._drive_execute_model(monkeypatch)
        runner._apply_async_fallback_token_fixup.assert_called_once()

    def test_a_stray_opt_out_env_var_cannot_disable_the_fixup(self, monkeypatch):
        """Goal: prove the variable was removed, not merely defaulted on.

        Expected value: the fixup is still invoked once even with the retired
        name set to "0" — the value a stale runbook or launch script would carry.

        A failure means someone reintroduced the variable as a kill switch, so an
        old launch script can silently reinstate the defect.
        """
        monkeypatch.setenv("VLLM_NEURON_ASYNC_FALLBACK_TOKEN_FIXUP", "0")
        runner = self._drive_execute_model(monkeypatch)
        runner._apply_async_fallback_token_fixup.assert_called_once()

    def test_accepted_device_future_still_skips_the_fixup(self, monkeypatch):
        """Goal: bound the fix — unconditional does not mean on every step.

        Expected value: zero invocations when the device-future swap is accepted.
        That step never consults host token history, so there is nothing to
        correct. With the env-var guard gone this is the only assertion keeping
        the fixup off the steady-state async path.

        A failure means the correction leaked out of the CPU-fallback branch and
        is now rewriting input_ids on steps whose tokens were never stale — a
        performance and correctness risk on the hot path.
        """
        monkeypatch.delenv("VLLM_NEURON_ASYNC_FALLBACK_TOKEN_FIXUP", raising=False)
        runner = self._drive_execute_model(monkeypatch, swap_declines=False)
        runner._apply_async_fallback_token_fixup.assert_not_called()

    def test_submitted_token_is_the_sampled_one_not_the_stale_gather(self, monkeypatch):
        """Goal: end-to-end proof that the stale read is actually corrected.

        This drives execute_model with the REAL fixup bound, not a pass-through
        mock, so the assertion is on the token that reaches the forward rather
        than on the fact that a function was called.

        How the expected value is derived: independently of the code under test.
        The previous step's sampler output is injected as ``sampled_token=42``,
        and the re-prep's host gather is injected as ``stale_token=5`` — the
        lagging-cursor value. 42 is therefore the correct token by construction,
        from the input we chose, not from whatever the implementation produced.

        Pass criteria: the tensor handed to _execute_model_forward carries 42.

        A failure means a request's decode step submitted a token it never
        sampled. Because a stale slot still holds a valid vocabulary id, nothing
        raises — the model silently conditions on the wrong token, which is the
        exact silent-corruption signature this fix exists to remove.
        """
        monkeypatch.delenv("VLLM_NEURON_ASYNC_FALLBACK_TOKEN_FIXUP", raising=False)
        runner = self._drive_execute_model(
            monkeypatch, real_fixup=True, stale_token=5, sampled_token=42
        )

        submitted = runner._execute_model_forward.call_args.args[0]
        assert submitted.tolist() == [42]

    def test_corrected_token_differs_from_the_stale_value(self, monkeypatch):
        """Goal: reject an implementation that writes *something* but not the
        sampled token.

        The previous test asserts equality with the sampled id. This one asserts
        the complementary half — the submitted token is no longer the stale id —
        so a future change that, say, zero-fills or writes a padding value cannot
        pass by accident. Both halves are needed because the defect's signature
        is "a valid but wrong id", which an equality check alone can mask if the
        two values are ever made to coincide.

        How the expected value is derived: from the injected inputs. The gather
        returns 5 and the sampler returned 42, chosen distinct so the two
        assertions cannot both hold vacuously.

        A failure means the fixup ran but did not restore the sampled token.
        """
        monkeypatch.delenv("VLLM_NEURON_ASYNC_FALLBACK_TOKEN_FIXUP", raising=False)
        runner = self._drive_execute_model(
            monkeypatch, real_fixup=True, stale_token=5, sampled_token=42
        )

        submitted = runner._execute_model_forward.call_args.args[0]
        assert submitted.tolist() != [5]
        assert submitted.tolist() == [42]

    def test_correction_holds_on_a_worker_that_is_not_output_rank(self, monkeypatch):
        """Goal: cover the rank that the defect actually affects.

        Upstream materializes async output on ``output_rank`` alone (rank 0 at
        TP>1/PP=1), so only the OTHER ranks accumulate a lagging write cursor.
        This drives the same end-to-end fallback with the worker reporting
        rank 3.

        How the expected value is derived: as above, from the injected sampler
        output (42) against an injected stale gather (5).

        Scope limit, stated rather than implied: the fixup keys its writes by
        ``req_id`` and reads only the buffered sampler output, so its logic is
        rank-independent by construction — rank appears nowhere in it. This test
        therefore pins that no rank-conditional behaviour is ever introduced; it
        does NOT reproduce the multi-rank divergence itself, which needs several
        real workers sharing an executor and is out of scope for a CPU unit test.
        The measured multi-rank evidence lives in the PR description.

        A failure means the correction became rank-dependent, which would leave
        exactly the off-output_rank workers — the only affected ones — unfixed.
        """
        monkeypatch.delenv("VLLM_NEURON_ASYNC_FALLBACK_TOKEN_FIXUP", raising=False)
        runner = self._drive_execute_model(
            monkeypatch, real_fixup=True, stale_token=5, sampled_token=42, dcp_rank=3
        )

        submitted = runner._execute_model_forward.call_args.args[0]
        assert submitted.tolist() == [42]


def _spec_scheduler_output(drafts_by_req):
    """Scheduler output of a spec decode step: ``1 + d`` tokens for each request."""
    from types import SimpleNamespace

    width = {r: 1 + d for r, d in drafts_by_req.items()}
    return SimpleNamespace(
        num_scheduled_tokens=dict(width),
        num_scheduled_tokens_padded=dict(width),
        scheduled_spec_decode_tokens={
            r: [-1] * d for r, d in drafts_by_req.items() if d
        },
    )


class TestSpecRowFixup:
    """The first token of each spec row after a step that ran without its drafts.

    The DI decode engine strips the drafts of a whole batch when a request arrives.
    The next step is a spec step, and the host gather reads each row at the
    scheduler offset. That offset counts the stripped drafts, so the gathered first
    token is stale. The first token must be the token that the stripped step
    sampled.
    """

    def test_each_spec_row_starts_with_the_previous_sampled_token(self):
        """THE TEST THAT FAILS WITHOUT THE FIX: the old fixup left spec rows alone."""
        runner = _runner(["A", "B"], ["A", "B"], [[21], [31]])
        gathered = torch.tensor([-1, 7, 7, 7, 7, -1, 8, 8, 8, 8], dtype=torch.int32)

        result = runner._apply_async_fallback_token_fixup(
            gathered, _spec_scheduler_output({"A": 4, "B": 4})
        )

        # Only the first token of each row changes. The rejection sampler checks
        # the drafts against the spec metadata, not against these slots.
        assert result.tolist() == [21, 7, 7, 7, 7, 31, 8, 8, 8, 8]

    def test_a_spec_row_after_a_spec_step_takes_the_last_accepted_token(self):
        runner = _runner(["A"], ["A"], [[5, 6, 9]])
        gathered = torch.tensor([-1, 0, 0, 0, 0], dtype=torch.int32)

        result = runner._apply_async_fallback_token_fixup(
            gathered, _spec_scheduler_output({"A": 4})
        )

        assert result.tolist() == [9, 0, 0, 0, 0]

    def test_mixed_draft_counts_bail_out(self):
        """Rows of different widths have no simple row offset, so nothing changes."""
        runner = _runner(["A", "B"], ["A", "B"], [[21], [31]])
        gathered = torch.tensor([-1, 7, 7, 7, 7, 3], dtype=torch.int32)

        result = runner._apply_async_fallback_token_fixup(
            gathered, _spec_scheduler_output({"A": 4, "B": 0})
        )

        assert result.tolist() == [-1, 7, 7, 7, 7, 3]

    def test_the_ab_switch_restores_the_old_bail_out(self, monkeypatch):
        monkeypatch.setenv("VLLM_NEURON_ASYNC_SPEC_DROP_FIX", "0")
        runner = _runner(["A"], ["A"], [[21]])
        gathered = torch.tensor([-1, 7, 7, 7, 7], dtype=torch.int32)

        result = runner._apply_async_fallback_token_fixup(
            gathered, _spec_scheduler_output({"A": 4})
        )

        assert result.tolist() == [-1, 7, 7, 7, 7]


class TestNoEnvVar:
    def test_the_retired_env_var_is_not_declared(self):
        """The variable is gone from envs.py, not just unused.

        Replaces the former default-off/reads-the-environment pair. A leftover
        declaration would invite a future caller to re-gate the fix.
        """
        import vllm_neuron.envs as envs_mod

        assert "VLLM_NEURON_ASYNC_FALLBACK_TOKEN_FIXUP" not in (
            envs_mod.environment_variables
        )
        with pytest.raises(AttributeError):
            envs_mod.VLLM_NEURON_ASYNC_FALLBACK_TOKEN_FIXUP
