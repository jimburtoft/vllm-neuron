# SPDX-License-Identifier: Apache-2.0
"""DFlash adaptive verify width (per request, per step, from the running acceptance).

Covers:

* The policy: environment parsing, the margin rule, the cost model, and the
  EMA updates.
* The scheduler: acceptance observed in ``update_from_output`` and the drafts
  trimmed to the chosen width at the start of ``schedule``.
* The V1 runner with the width changing every step: the step width, the async
  correction inputs (one ``[1, K + 1]`` shape, the previous step's width as
  the draft count), and the draft-future prefix.
* The target pads its rejection output to ``K + 1`` columns.
* The correction math: positions after a sequence of steps of different
  widths equal the true positions.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest test/vllm_neuron/vllm/spec_decode/test_dflash_adaptive_width.py
"""

import itertools
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_neuron.vllm.spec_decode.dflash_verify_width import (
    ADAPTIVE_ALPHA_ENV,
    ADAPTIVE_ENV,
    ADAPTIVE_MARGIN_ENV,
    ADAPTIVE_MODE_ENV,
    LONG_PROMPT_TOKENS_ENV,
    LONG_VERIFY_TOKENS_ENV,
    STEP_COSTS_ENV,
    VERIFY_WIDTHS_ENV,
    DFlashAdaptiveWidthPolicy,
    DFlashVerifyWidthPolicy,
    dflash_adaptive_width_policy,
    dflash_width_policy,
)

pytestmark = [pytest.mark.fast]

ENVS = (
    ADAPTIVE_ENV,
    VERIFY_WIDTHS_ENV,
    ADAPTIVE_MODE_ENV,
    ADAPTIVE_ALPHA_ENV,
    ADAPTIVE_MARGIN_ENV,
    STEP_COSTS_ENV,
    LONG_PROMPT_TOKENS_ENV,
    LONG_VERIFY_TOKENS_ENV,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ENVS:
        monkeypatch.delenv(name, raising=False)


def _config(method="dflash", k=15, max_num_seqs=1):
    return SimpleNamespace(
        speculative_config=SimpleNamespace(method=method, num_speculative_tokens=k),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
    )


COSTS = ((3, 17.0), (7, 21.0), (11, 24.0), (15, 27.0))
MARGIN = DFlashAdaptiveWidthPolicy(15, (3, 7, 11, 15), costs_ms=COSTS)
COST = DFlashAdaptiveWidthPolicy(15, (3, 7, 11, 15), mode="cost", costs_ms=COSTS)


# ---------------------------------------------------------------------------
# Policy: environment
# ---------------------------------------------------------------------------


class TestPolicyEnv:
    def test_off_without_env(self):
        assert dflash_adaptive_width_policy(_config()) is None
        assert dflash_width_policy(_config()) is None

    def test_defaults(self, monkeypatch):
        monkeypatch.setenv(ADAPTIVE_ENV, "1")
        p = dflash_adaptive_width_policy(_config())
        assert p == DFlashAdaptiveWidthPolicy(15, (3, 7, 11, 15), costs_ms=COSTS)
        assert p.mode == "margin" and p.alpha == 0.3 and p.margin == 1.5
        assert p.extra_widths == (3, 7, 11)
        assert p.full_draft_output and p.pad_spec_output
        assert dflash_width_policy(_config()) == p

    def test_widths_above_k_dropped_and_k_added(self, monkeypatch):
        monkeypatch.setenv(ADAPTIVE_ENV, "1")
        monkeypatch.setenv(VERIFY_WIDTHS_ENV, "2, 5,9,15")
        p = dflash_adaptive_width_policy(_config(k=7))
        assert p.widths == (2, 5, 7)

    def test_prompt_length_rule_sets_the_start_width(self, monkeypatch):
        monkeypatch.setenv(ADAPTIVE_ENV, "1")
        monkeypatch.setenv(LONG_PROMPT_TOKENS_ENV, "2600")
        monkeypatch.setenv(LONG_VERIFY_TOKENS_ENV, "5")
        p = dflash_width_policy(_config())
        assert isinstance(p, DFlashAdaptiveWidthPolicy)
        assert p.start == DFlashVerifyWidthPolicy(15, 2600, 5)
        assert 5 in p.widths
        assert p.choose(None, 3000) == 5
        assert p.choose(None, 400) == 15

    def test_cost_mode_and_knobs(self, monkeypatch):
        monkeypatch.setenv(ADAPTIVE_ENV, "1")
        monkeypatch.setenv(ADAPTIVE_MODE_ENV, "cost")
        monkeypatch.setenv(ADAPTIVE_ALPHA_ENV, "0.5")
        monkeypatch.setenv(ADAPTIVE_MARGIN_ENV, "2")
        monkeypatch.setenv(STEP_COSTS_ENV, "15:30,3:10")
        p = dflash_adaptive_width_policy(_config())
        assert (p.mode, p.alpha, p.margin) == ("cost", 0.5, 2.0)
        assert p.costs_ms == ((3, 10.0), (15, 30.0))

    @pytest.mark.parametrize(
        "cfg,env,match",
        [
            (_config(method="eagle3"), {}, "needs a DFlash"),
            (_config(max_num_seqs=4), {}, "only max_num_seqs 1"),
            (_config(), {VERIFY_WIDTHS_ENV: "3,x"}, "comma-separated"),
            (_config(), {VERIFY_WIDTHS_ENV: "0,7"}, ">= 1"),
            (_config(), {ADAPTIVE_MODE_ENV: "fast"}, "must be one of"),
            (_config(), {ADAPTIVE_ALPHA_ENV: "0"}, r"\(0, 1\]"),
            (_config(), {ADAPTIVE_MARGIN_ENV: "-1"}, "> 0"),
            (_config(), {STEP_COSTS_ENV: "3-17"}, "must look like"),
            (_config(), {STEP_COSTS_ENV: "3:0"}, "positive"),
        ],
    )
    def test_refusals(self, monkeypatch, cfg, env, match):
        monkeypatch.setenv(ADAPTIVE_ENV, "1")
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        with pytest.raises(ValueError, match=match):
            dflash_adaptive_width_policy(cfg)

    def test_v2_runner_is_not_selected(self, monkeypatch):
        from vllm_neuron.vllm.model_runner_v2_policy import (
            _v2_dflash_unsupported_features,
        )

        cfg = SimpleNamespace(
            model_config=None,
            parallel_config=None,
            speculative_config=None,
            kv_transfer_config=None,
        )
        base = _v2_dflash_unsupported_features(cfg)
        monkeypatch.setenv(ADAPTIVE_ENV, "1")
        assert _v2_dflash_unsupported_features(cfg) == base + [
            "DFlash adaptive verify width"
        ]


# ---------------------------------------------------------------------------
# Policy: margin rule, cost model, EMA
# ---------------------------------------------------------------------------


class TestPolicyChoice:
    def test_starts_at_k(self):
        assert MARGIN.choose(None, 10) == 15
        assert MARGIN.choose(MARGIN.new_state(), 10) == 15
        assert COST.choose(COST.new_state(), 10) == 15

    @pytest.mark.parametrize(
        "ema,width",
        [(0.0, 3), (1.3, 3), (1.4, 7), (4.0, 7), (4.1, 11), (6.6, 11), (6.7, 15)],
    )
    def test_margin_rule(self, ema, width):
        # need = ceil(ema * 1.5) + 1; smallest width >= need, else 15.
        s = MARGIN.new_state()
        s.steps, s.ema_accepted = 1, ema
        assert MARGIN.choose(s, 10) == width

    def test_ema(self):
        s = MARGIN.new_state()
        MARGIN.observe(s, 15, 10)
        assert s.ema_accepted == 10.0
        MARGIN.observe(s, 15, 0)
        assert s.ema_accepted == pytest.approx(7.0)
        MARGIN.observe(s, 3, 9)  # clamped to the step's drafts
        assert s.ema_accepted == pytest.approx(0.3 * 3 + 0.7 * 7.0)
        assert s.steps == 3

    def test_fully_accepted_narrow_steps_widen_again(self):
        """No lock-in: a capped narrow step raises the EMA toward its width."""
        s = MARGIN.new_state()
        MARGIN.observe(s, 15, 1)
        widths = []
        for _ in range(12):
            w = MARGIN.choose(s, 10)
            widths.append(w)
            MARGIN.observe(s, w, w)  # every draft accepted
        assert widths[0] == 3
        assert widths[-1] == 15
        assert widths == sorted(widths)

    def test_cost_conditional_rates(self):
        s = COST.new_state()
        COST.observe(s, 7, 2)  # accept 1, 2; reject 3; 4..7 not reached
        a = COST.alpha
        assert s.cond_accept[:3] == pytest.approx([1.0, 1.0, 1.0 - a])
        assert s.cond_accept[3:] == [1.0] * 12

    def test_cost_expected_tokens(self):
        s = COST.new_state()
        s.cond_accept = [0.5] * 15
        assert COST.expected_tokens(s, 3) == pytest.approx(1 + 0.5 + 0.25 + 0.125)

    def test_cost_interpolation(self):
        assert COST.step_cost(5) == pytest.approx(19.0)
        assert COST.step_cost(13) == pytest.approx(25.5)
        assert COST.step_cost(1) == pytest.approx(15.0)

    def test_cost_low_acceptance_picks_narrow(self):
        s = COST.new_state()
        for _ in range(20):
            COST.observe(s, 15, 0)
        assert COST.choose(s, 10) == 3

    def test_cost_high_acceptance_picks_wide(self):
        s = COST.new_state()
        for _ in range(20):
            COST.observe(s, 15, 15)
        assert COST.choose(s, 10) == 15

    def test_cost_middle_acceptance(self):
        """tau about 5: the cost model prefers 7 over 15 (measured 013 regime)."""
        s = COST.new_state()
        s.steps = 1
        s.cond_accept = [0.8] * 15
        rates = {w: COST.expected_tokens(s, w) / COST.step_cost(w) for w in COST.widths}
        assert max(rates, key=rates.get) == COST.choose(s, 10)
        assert COST.choose(s, 10) in (7, 11)

    def test_compiled_width(self):
        assert [MARGIN.compiled_width(n) for n in (1, 3, 4, 8, 12, 15, 20)] == [
            3,
            3,
            7,
            11,
            15,
            15,
            15,
        ]


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------


def _scheduler(policy):
    from vllm_neuron.vllm.core.scheduler import NeuronAsyncScheduler

    sched = NeuronAsyncScheduler.__new__(NeuronAsyncScheduler)
    sched.num_spec_tokens = 15
    sched._spec_token_placeholders = [-1] * 15
    sched._dflash_verify_width = policy
    sched._dflash_adaptive = policy
    sched._dflash_adaptive_states = {}
    sched.requests = {}
    sched.running = []
    sched.max_model_len = 8192
    return sched


def _req(req_id="r", num_prompt=100):
    return SimpleNamespace(
        request_id=req_id,
        num_prompt_tokens=num_prompt,
        num_computed_tokens=num_prompt + 10,
        is_prefill_chunk=False,
        use_structured_output=False,
        num_output_placeholders=0,
        spec_token_ids=[-1] * 15,
        is_finished=lambda: False,
    )


def _output(req_id, num_drafts, num_sampled):
    so = SimpleNamespace(scheduled_spec_decode_tokens={req_id: [-1] * num_drafts})
    mro = SimpleNamespace(
        sampled_token_ids=[list(range(num_sampled))], req_id_to_index={req_id: 0}
    )
    return so, mro


class TestScheduler:
    def test_finished_request_output_is_not_observed(self):
        sched = _scheduler(MARGIN)
        req = _req()
        req.is_finished = lambda: True
        sched.requests["r"] = req
        sched._observe_dflash_acceptance(*_output("r", 15, 3))
        assert "r" not in sched._dflash_adaptive_states

    def test_widths_follow_acceptance_step_by_step(self):
        sched = _scheduler(MARGIN)
        req = _req()
        sched.requests["r"] = req
        sched.running = [req]
        widths = []
        # accepted drafts per step: low, then high
        for accepted in [0, 0, 0, 1, 2, 7, 7, 7, 11, 11, 11]:
            req.spec_token_ids = [-1] * 15
            sched._apply_dflash_adaptive_widths()
            w = len(req.spec_token_ids)
            widths.append(w)
            so, mro = _output("r", w, 1 + min(accepted, w))
            sched._observe_dflash_acceptance(so, mro)
        assert widths[0] == 15
        assert 3 in widths and widths[-1] == 15
        assert len(set(widths)) >= 3
        state = sched._dflash_adaptive_states["r"]
        assert sum(state.width_counts.values()) == len(widths)

    def test_no_drafts_is_left_alone(self):
        sched = _scheduler(MARGIN)
        req = _req()
        req.spec_token_ids = []
        sched.running = [req]
        sched._apply_dflash_adaptive_widths()
        assert req.spec_token_ids == []

    def test_sync_real_drafts_are_trimmed_to_a_prefix(self):
        sched = _scheduler(MARGIN)
        req = _req()
        sched.requests["r"] = req
        sched.running = [req]
        sched._observe_dflash_acceptance(*_output("r", 15, 1))
        req.spec_token_ids = list(range(100, 115))
        sched._apply_dflash_adaptive_widths()
        assert req.spec_token_ids == [100, 101, 102]

    def test_unscheduled_trim_can_widen_again(self):
        sched = _scheduler(MARGIN)
        req = _req()
        sched.requests["r"] = req
        sched.running = [req]
        sched._observe_dflash_acceptance(*_output("r", 15, 1))
        full = list(range(100, 115))
        req.spec_token_ids = full
        sched._apply_dflash_adaptive_widths()
        assert len(req.spec_token_ids) == 3
        # Not scheduled; meanwhile the acceptance rises.
        state = sched._dflash_adaptive_states["r"]
        state.ema_accepted = 9.0
        sched._apply_dflash_adaptive_widths()
        assert req.spec_token_ids == full

    def test_finished_state_is_dropped(self):
        sched = _scheduler(MARGIN)
        sched.requests["r"] = _req()
        sched._observe_dflash_acceptance(*_output("r", 15, 3))
        assert "r" in sched._dflash_adaptive_states
        del sched.requests["r"]
        sched._drop_finished_dflash_states()
        assert "r" not in sched._dflash_adaptive_states

    def test_async_placeholders_stay_full_width(self, monkeypatch):
        """Under the adaptive width the placeholders keep K; schedule() trims them."""
        from vllm.v1.core.sched.scheduler import Scheduler

        sched = _scheduler(MARGIN)
        req = _req(num_prompt=3000)
        sched.requests["r"] = req
        out = SimpleNamespace(
            num_scheduled_tokens={"r": 4},
            scheduled_spec_decode_tokens={"r": [-1] * 3},
            pending_structured_output_tokens=False,
            scheduled_cached_reqs=SimpleNamespace(req_ids=["r"], resumed_req_ids=set()),
        )
        monkeypatch.setattr(Scheduler, "_update_after_schedule", lambda self, so: None)
        sched._update_after_schedule(out)
        assert req.spec_token_ids == [-1] * 15
        assert req.num_output_placeholders == 4


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _runner(policy=MARGIN, k=15):
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    runner = NeuronModelRunner.__new__(NeuronModelRunner)
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=k)
    runner._dflash_verify_width = policy
    runner._step_verify_width_value = None
    runner._verify_width_override = None
    runner.is_dflash_spec = True
    runner.device = torch.device("cpu")
    runner.input_batch = SimpleNamespace(
        num_reqs=1, num_prompt_tokens=np.array([100]), req_ids=["r0"]
    )
    runner.async_execution_buffer = {}
    runner._async_spec_last_applied = None
    return runner


class TestRunner:
    @pytest.mark.parametrize("drafts,width", [(3, 3), (7, 7), (11, 11), (15, 15)])
    def test_step_width(self, drafts, width):
        r = _runner()
        r._set_step_verify_width(drafts)
        assert r._step_verify_width() == width

    def test_draft_always_full_width(self):
        assert _runner()._next_verify_width() is None

    def test_correction_inputs_with_the_width_changing_every_step(self):
        """[1, K + 1] at every width; the draft count is the previous step's width."""
        r = _runner()
        widths = [15, 3, 11, 7, 3, 15]
        for prev_w, cur_w in itertools.pairwise(widths):
            future = torch.full((1, 16), -1, dtype=torch.int32)
            future[0, :2] = torch.tensor([5, 6])  # 1 accepted + correction token
            r.async_execution_buffer = {
                "futures_sampled_token_ids": future,
                "prev_req_ids_ordered": ["r0"],
                "prev_verify_width": prev_w,
            }
            r._set_step_verify_width(cur_w)
            meta = r._create_warmup_spec_decode_metadata(1, cur_w)
            prev, counts = r._get_prev_spec_tensors_for_on_device_correction(meta)
            assert prev.shape == (1, 16)
            assert torch.equal(prev, future)
            assert counts.tolist() == [prev_w]

    def test_correction_no_op_after_prefill(self):
        r = _runner()
        r.async_execution_buffer = {
            "futures_sampled_token_ids": torch.tensor([7], dtype=torch.int32),
            "prev_req_ids_ordered": ["r0"],
            "prev_verify_width": None,
        }
        r._set_step_verify_width(3)
        prev, counts = r._get_prev_spec_tensors_for_on_device_correction(
            r._create_warmup_spec_decode_metadata(1, 3)
        )
        assert prev.shape == (1, 16) and int(prev.abs().sum()) == 0
        assert counts.tolist() == [15]  # 1 + 15 - 16 = 0

    def test_draft_future_prefix(self):
        r = _runner()
        future = torch.arange(16, dtype=torch.int32).view(1, 16)
        p = r._adaptive_draft_prefix(future, 8)
        assert p.shape == (1, 8) and p.data_ptr() == future.data_ptr()
        assert torch.equal(p.view(-1), torch.arange(8, dtype=torch.int32))
        assert r._adaptive_draft_prefix(future, 16) is future
        assert r._try_assemble_spec_input_ids(
            torch.zeros(4, dtype=torch.int32), future
        ).tolist() == [0, 1, 2, 3]

    def test_draft_future_prefix_off_for_prompt_length_policy(self):
        r = _runner(DFlashVerifyWidthPolicy(15, 2600, 7))
        future = torch.zeros(1, 16, dtype=torch.int32)
        assert r._adaptive_draft_prefix(future, 8) is future

    def test_padded_verify_shape(self):
        r = _runner()
        r.neuron_config = SimpleNamespace(num_seqs_buckets=[1])
        for w in (3, 7, 11, 15):
            r._set_step_verify_width(w)
            meta = r._create_warmup_spec_decode_metadata(1, w)
            out = r._pad_to_compiled_shapes(
                torch.ones(1 + w, dtype=torch.int32),
                torch.arange(1 + w),
                torch.arange(1 + w),
                meta,
                padded_num_reqs=1,
            )
            assert out[0].shape[0] == 1 + w
            assert out[3].draft_token_ids.shape[0] == w


# ---------------------------------------------------------------------------
# Target rejection output padding
# ---------------------------------------------------------------------------


def test_rejection_output_padded_to_k_plus_one():
    from vllm_neuron.vllm.spec_decode.decorator import async_speculative_decoding

    class M(torch.nn.Module):
        config = SimpleNamespace(vocab_size=100)

        def forward(
            self, positions=None, attn_metadata=None, spec_decode_metadata=None
        ):
            return torch.tensor([[4, 5, -1, -1]], dtype=torch.int32)

    M = async_speculative_decoding(M)
    m = M()
    out, last = m(positions=None, attn_metadata=None, spec_decode_metadata=object())
    assert out.shape == (1, 4) and last.tolist() == [5]
    m._spec_output_pad_width = 15
    out, last = m(positions=None, attn_metadata=None, spec_decode_metadata=object())
    assert out.shape == (1, 16)
    assert out[0, :4].tolist() == [4, 5, -1, -1] and (out[0, 4:] == -1).all()
    assert last.tolist() == [5]
    assert m(positions=None, attn_metadata=None, spec_decode_metadata=None).shape == (
        1,
        4,
    )


# ---------------------------------------------------------------------------
# Correction math across steps of different widths
# ---------------------------------------------------------------------------


def test_async_position_correction_over_variable_widths():
    """Simulate the one-step-lag pipeline with a different width every step.

    The scheduler advances num_computed_tokens optimistically by 1 + w. The
    target correction subtracts the previous step's rejections from the
    positions with the padded output and the previous width. The draft's
    sequence length subtracts the current step's rejections. Both must give the
    true positions.
    """
    from vllm_neuron.functional.spec_decode_correction import (
        correct_spec_decode_positions_and_slot_mapping,
    )
    from vllm_neuron.model.qwen3.dflash_model import (
        _correct_target_positions_for_async,
        _current_seq_lens,
    )

    K, V = 15, 1000
    rng = np.random.default_rng(0)
    true_len = 50  # tokens with KV after the prefill (bonus not yet written)
    sched_len = true_len  # scheduler's optimistic count
    prev = None  # (padded output, width) of the previous step
    for step in range(40):
        w = int(rng.choice([3, 7, 11, 15]))
        accepted = int(rng.integers(0, w + 1))
        # Optimistic positions of this step: sched_len .. sched_len + w.
        positions = torch.arange(sched_len, sched_len + 1 + w, dtype=torch.int32)
        if prev is not None:
            out_prev, w_prev = prev
            req_idx = torch.zeros(1 + w, dtype=torch.int64)
            meta = {
                "l": {
                    "block_table_tensor": torch.arange(64, dtype=torch.int32).view(
                        1, -1
                    ),
                    "block_size": 128,
                }
            }
            positions, _ = correct_spec_decode_positions_and_slot_mapping(
                positions,
                meta,
                out_prev,
                torch.tensor([w_prev], dtype=torch.int32),
                req_idx,
                V,
            )
            draft_pos = _correct_target_positions_for_async(
                torch.arange(sched_len, sched_len + 1 + w),
                out_prev,
                torch.tensor([w_prev]),
                req_idx,
                V,
            )
            assert torch.equal(draft_pos.to(torch.int32), positions)
        assert positions.tolist() == list(range(true_len, true_len + 1 + w))
        # Rejection output of this step, padded to K + 1.
        out = torch.full((1, K + 1), -1, dtype=torch.int32)
        out[0, : accepted + 1] = 7
        seq = _current_seq_lens(
            positions[-1:].to(torch.int64),
            out,
            None,
            None,
            torch.tensor([w]),
            V,
            K,
        )
        true_len += 1 + accepted
        assert seq.tolist() == [true_len]
        # One-step lag: the next step's optimistic positions still count this
        # step's rejected drafts; the rejections of earlier steps are applied.
        sched_len = true_len + (w - accepted)
        prev = (out, w)
