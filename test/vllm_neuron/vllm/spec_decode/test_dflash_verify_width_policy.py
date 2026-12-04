# SPDX-License-Identifier: Apache-2.0
"""DFlash verify width by prompt length (one server, two verify widths).

Covers:

* The policy: environment parsing, validation, width per prompt length.
* The async scheduler placeholders: a long request gets K_long placeholders.
* The V1 runner: the verify width of a step, the padded verify shape and the
  replicated sampling parameters, the async correction inputs, the optimistic
  ``num_computed_tokens`` correction, and the next draft width.
* The draft model: the width override returns the first K_long drafts of the
  full block, and the default call is unchanged.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest test/vllm_neuron/vllm/spec_decode/test_dflash_verify_width_policy.py
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from test.vllm_neuron.vllm.spec_decode import test_dflash_layer_attention as _la
from test.vllm_neuron.vllm.spec_decode.test_dflash_layer_attention import (
    FULL,
    SWA,
)
from test.vllm_neuron.vllm.spec_decode.test_dflash_verify_width import (
    BLOCK,
    _build_draft,
    _meta,
    _propose,
)
from vllm_neuron.vllm.spec_decode.dflash_verify_width import (
    LONG_PROMPT_TOKENS_ENV,
    LONG_VERIFY_TOKENS_ENV,
    DFlashVerifyWidthPolicy,
    dflash_verify_width_policy,
)

pytestmark = [pytest.mark.fast]

single_rank_tp = _la.single_rank_tp
_needs_tp = pytest.mark.usefixtures("single_rank_tp")


def _config(method="dflash", k=15, max_num_seqs=1):
    return SimpleNamespace(
        speculative_config=SimpleNamespace(method=method, num_speculative_tokens=k),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
    )


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


class TestPolicy:
    def test_off_without_env(self, monkeypatch):
        monkeypatch.delenv(LONG_PROMPT_TOKENS_ENV, raising=False)
        monkeypatch.delenv(LONG_VERIFY_TOKENS_ENV, raising=False)
        assert dflash_verify_width_policy(_config()) is None

    @pytest.mark.parametrize("value", ["", "0", "-1"])
    def test_off_with_empty_or_non_positive_threshold(self, monkeypatch, value):
        monkeypatch.setenv(LONG_PROMPT_TOKENS_ENV, value)
        monkeypatch.setenv(LONG_VERIFY_TOKENS_ENV, "7")
        assert dflash_verify_width_policy(_config()) is None

    def test_on(self, monkeypatch):
        monkeypatch.setenv(LONG_PROMPT_TOKENS_ENV, "2600")
        monkeypatch.setenv(LONG_VERIFY_TOKENS_ENV, "7")
        policy = dflash_verify_width_policy(_config())
        assert policy == DFlashVerifyWidthPolicy(15, 2600, 7)
        assert policy.widths == (15, 7)
        assert policy.width_for_prompt(2599) == 15
        assert policy.width_for_prompt(2600) == 7
        assert policy.compiled_width(7) == 7
        assert policy.compiled_width(1) == 7
        assert policy.compiled_width(8) == 15
        assert policy.compiled_width(15) == 15

    @pytest.mark.parametrize(
        "cfg,verify,match",
        [
            (_config(method="eagle3"), "7", "needs a DFlash"),
            (_config(max_num_seqs=2), "7", "only max_num_seqs 1"),
            (_config(), None, "must be set"),
            (_config(), "15", "between 1 and"),
            (_config(), "0", "between 1 and"),
            (_config(), "x", "must be an integer"),
        ],
    )
    def test_refuses_unsupported_settings(self, monkeypatch, cfg, verify, match):
        monkeypatch.setenv(LONG_PROMPT_TOKENS_ENV, "2600")
        if verify is None:
            monkeypatch.delenv(LONG_VERIFY_TOKENS_ENV, raising=False)
        else:
            monkeypatch.setenv(LONG_VERIFY_TOKENS_ENV, verify)
        with pytest.raises(ValueError, match=match):
            dflash_verify_width_policy(cfg)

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
        monkeypatch.delenv(LONG_PROMPT_TOKENS_ENV, raising=False)
        base = _v2_dflash_unsupported_features(cfg)
        monkeypatch.setenv(LONG_PROMPT_TOKENS_ENV, "2600")
        assert _v2_dflash_unsupported_features(cfg) == base + [
            "DFlash verify width by prompt length"
        ]


# ---------------------------------------------------------------------------
# Async scheduler placeholders
# ---------------------------------------------------------------------------


def _scheduler(policy):
    from vllm_neuron.vllm.core.scheduler import NeuronAsyncScheduler

    sched = NeuronAsyncScheduler.__new__(NeuronAsyncScheduler)
    sched.num_spec_tokens = 15
    sched._spec_token_placeholders = [-1] * 15
    sched._dflash_verify_width = policy
    sched.max_model_len = 8192
    sched.requests = {}
    return sched


def _req(num_prompt, num_computed):
    return SimpleNamespace(
        num_prompt_tokens=num_prompt,
        num_computed_tokens=num_computed,
        is_prefill_chunk=False,
        use_structured_output=False,
        num_output_placeholders=0,
        spec_token_ids=[],
    )


@pytest.mark.parametrize(
    "policy,num_prompt,expected",
    [
        (None, 3000, 15),
        (DFlashVerifyWidthPolicy(15, 2600, 7), 404, 15),
        (DFlashVerifyWidthPolicy(15, 2600, 7), 2600, 7),
        (DFlashVerifyWidthPolicy(15, 2600, 7), 7529, 7),
    ],
)
def test_async_placeholders_follow_the_request_width(
    monkeypatch, policy, num_prompt, expected
):
    from vllm.v1.core.sched.scheduler import Scheduler

    sched = _scheduler(policy)
    req = _req(num_prompt, num_prompt + 50)
    sched.requests["r"] = req
    out = SimpleNamespace(
        num_scheduled_tokens={"r": 1 + expected},
        scheduled_spec_decode_tokens={"r": [-1] * expected},
        pending_structured_output_tokens=False,
        scheduled_cached_reqs=SimpleNamespace(req_ids=["r"], resumed_req_ids=set()),
    )
    monkeypatch.setattr(Scheduler, "_update_after_schedule", lambda self, so: None)
    sched._update_after_schedule(out)
    assert req.spec_token_ids == [-1] * expected
    assert req.num_output_placeholders == 1 + expected


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _runner(policy, num_prompt_tokens=(3000,), k=15):
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    runner = NeuronModelRunner.__new__(NeuronModelRunner)
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=k)
    runner._dflash_verify_width = policy
    runner._step_verify_width_value = None
    runner._verify_width_override = None
    runner.is_dflash_spec = True
    runner.input_batch = SimpleNamespace(
        num_reqs=len(num_prompt_tokens),
        num_prompt_tokens=np.array(num_prompt_tokens),
        req_ids=[f"r{i}" for i in range(len(num_prompt_tokens))],
    )
    return runner


POLICY = DFlashVerifyWidthPolicy(15, 2600, 7)


class TestRunnerWidth:
    def test_default_width_without_policy(self):
        runner = _runner(None)
        runner._set_step_verify_width(7)
        assert runner._step_verify_width() == 15
        assert runner._next_verify_width() is None

    @pytest.mark.parametrize("drafts,width", [(15, 15), (7, 7), (0, 15)])
    def test_step_width_follows_scheduled_drafts(self, drafts, width):
        runner = _runner(POLICY)
        runner._set_step_verify_width(drafts)
        assert runner._step_verify_width() == width

    def test_scope_overrides_the_step_width(self):
        runner = _runner(POLICY)
        runner._set_step_verify_width(15)
        with runner._verify_width_scope(7):
            assert runner._step_verify_width() == 7
        assert runner._step_verify_width() == 15

    @pytest.mark.parametrize("prompt,width", [(404, None), (2600, 7), (7529, 7)])
    def test_next_draft_width_by_prompt(self, prompt, width):
        assert _runner(POLICY, (prompt,))._next_verify_width() == width

    def test_replicated_sampling_params_match_the_verify_rows(self):
        runner = _runner(POLICY)
        params = torch.tensor([[0.0, 1.0, 1.0]])
        meta = MagicMock()
        runner._set_step_verify_width(7)
        assert runner._maybe_replicate_for_spec_decode(params, meta).shape[0] == 8
        runner._set_step_verify_width(15)
        assert runner._maybe_replicate_for_spec_decode(params, meta).shape[0] == 16

    def test_without_policy_replicates_k_plus_one(self):
        runner = _runner(None)
        runner._set_step_verify_width(7)
        params = torch.tensor([[0.0, 1.0, 1.0]])
        assert (
            runner._maybe_replicate_for_spec_decode(params, MagicMock()).shape[0] == 16
        )


def _spec_meta(runner, width):
    return runner._create_warmup_spec_decode_metadata(1, width)


class TestRunnerVerifyShape:
    """`_pad_to_compiled_shapes` keeps an 8-row long verify step at 8 rows."""

    def _pad(self, runner, width):
        runner.neuron_config = SimpleNamespace(num_seqs_buckets=[1])
        runner.input_batch.req_ids = ["r0"]
        n = 1 + width
        meta = _spec_meta(runner, width)
        out = runner._pad_to_compiled_shapes(
            torch.ones(n, dtype=torch.int32),
            torch.arange(n),
            torch.arange(n),
            meta,
            padded_num_reqs=1,
        )
        return out[0].shape[0], out[3].draft_token_ids.shape[0]

    def test_long_step_is_not_padded_to_the_full_width(self):
        runner = _runner(POLICY)
        runner._set_step_verify_width(7)
        assert self._pad(runner, 7) == (8, 7)

    def test_full_step_is_unchanged(self):
        runner = _runner(POLICY)
        runner._set_step_verify_width(15)
        assert self._pad(runner, 15) == (16, 15)

    def test_without_policy_a_short_step_is_padded_to_full_width(self):
        """The earlier behaviour: one verify graph of K + 1 rows."""
        runner = _runner(None)
        runner._set_step_verify_width(7)
        assert self._pad(runner, 7)[0] == 16


class TestRunnerAsyncCorrection:
    def _prev(self, runner, future, width):
        runner.device = torch.device("cpu")
        runner.async_execution_buffer = {
            "futures_sampled_token_ids": future,
            "prev_req_ids_ordered": ["r0"],
        }
        runner._async_spec_last_applied = None
        runner._set_step_verify_width(width)
        meta = _spec_meta(runner, width)
        return runner._get_prev_spec_tensors_for_on_device_correction(meta)

    def test_long_step_uses_the_real_previous_output(self):
        runner = _runner(POLICY)
        future = torch.tensor([[5, 6, -1, -1, -1, -1, -1, -1]], dtype=torch.int32)
        prev, counts = self._prev(runner, future, 7)
        assert torch.equal(prev, future)
        assert counts.tolist() == [7]

    def test_full_step_uses_the_real_previous_output(self):
        runner = _runner(POLICY)
        future = torch.zeros(1, 16, dtype=torch.int32)
        future[0, 2:] = -1
        prev, counts = self._prev(runner, future, 15)
        assert torch.equal(prev, future)
        assert counts.tolist() == [15]

    def test_width_change_gives_the_no_op_correction(self):
        runner = _runner(POLICY)
        prev, counts = self._prev(runner, torch.zeros(1, 16, dtype=torch.int32), 7)
        assert prev.shape == (1, 8) and int(prev.abs().sum()) == 0
        assert counts.tolist() == [7]


def test_mock_runner_sees_the_policy_off():
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    mock = MagicMock()
    assert NeuronModelRunner._verify_width_policy(mock) is None
    mock.speculative_config.num_speculative_tokens = 15
    assert NeuronModelRunner._step_verify_width(mock) == 15


# ---------------------------------------------------------------------------
# Draft model width override
# ---------------------------------------------------------------------------


@_needs_tp
@pytest.mark.parametrize("width", [1, 3, 5])
@pytest.mark.parametrize("compiled", [False, True])
def test_draft_width_override_is_a_prefix_of_the_full_block(width, compiled):
    cfg = _la._tiny_cfg([SWA, SWA, FULL], 24)
    cfg.block_size = BLOCK
    full, _ = _build_draft(cfg, BLOCK - 1)
    part, part_kv = _build_draft(cfg, BLOCK - 1)
    ctx = torch.randn(
        29, 2 * cfg.hidden_size, generator=torch.Generator().manual_seed(9)
    )
    f_all, f_drafts, f_logits = _propose(full, ctx, 17, compiled)

    run = part
    if compiled:
        torch._dynamo.reset()
        run = torch.compile(part, backend="eager", fullgraph=True)
    p_all, p_drafts, p_logits = run(
        target_positions=torch.arange(29),
        target_hidden_states=ctx,
        last_token_indices=torch.tensor([28]),
        attn_metadata=_meta(3),
        raw_sampled_token_ids=torch.tensor([[17]], dtype=torch.int32),
        prev_sampled_token_ids=None,
        prev_num_draft_tokens=None,
        req_indices_per_token=None,
        cur_num_draft_tokens=None,
        verify_width=torch.zeros(width, dtype=torch.int32),
    )
    assert p_drafts.shape == (1, width)
    assert torch.equal(p_all, f_all[:, : width + 1])
    torch.testing.assert_close(p_logits, f_logits[:width], atol=0, rtol=0)


@_needs_tp
def test_draft_width_override_rejects_bad_width():
    cfg = _la._tiny_cfg([FULL] * 3, None)
    cfg.block_size = BLOCK
    model, _ = _build_draft(cfg, BLOCK - 1)
    with pytest.raises(ValueError, match="between 1 and block_size - 1"):
        model(
            target_positions=torch.arange(9),
            target_hidden_states=torch.zeros(9, 2 * cfg.hidden_size),
            last_token_indices=torch.tensor([8]),
            attn_metadata=_meta(3),
            raw_sampled_token_ids=torch.tensor([[3]], dtype=torch.int32),
            prev_sampled_token_ids=None,
            prev_num_draft_tokens=None,
            req_indices_per_token=None,
            cur_num_draft_tokens=None,
            verify_width=torch.zeros(BLOCK, dtype=torch.int32),
        )


# ---------------------------------------------------------------------------
# Proposer
# ---------------------------------------------------------------------------


class TestProposerWidth:
    def _proposer(self, k=7, block=8):
        from vllm_neuron.vllm.spec_decode.dflash import DFlashProposer

        vllm_config = MagicMock()
        vllm_config.speculative_config.method = "dflash"
        vllm_config.speculative_config.num_speculative_tokens = k
        vllm_config.speculative_config.draft_model_config.hf_config = SimpleNamespace(
            block_size=block
        )
        vllm_config.scheduler_config.max_num_seqs = 1
        vllm_config.model_config.enforce_eager = True
        p = DFlashProposer(vllm_config, torch.device("cpu"))
        p.model = MagicMock(
            return_value=(
                torch.zeros(1, 4, dtype=torch.int32),
                torch.zeros(1, 3, dtype=torch.int32),
            )
        )
        p.model._orig_mod = p.model
        p.model.model.config.block_size = block
        return p

    def _call(self, p, **kw):
        return p.propose(
            target_token_ids=torch.zeros(8, dtype=torch.int32),
            target_positions=torch.arange(8),
            target_hidden_states=torch.zeros(8, 4),
            last_token_indices=torch.tensor([7]),
            attn_metadata={"x": {}},
            raw_sampled_token_ids=torch.zeros(1, 8, dtype=torch.int32),
            is_warmup=True,
            **kw,
        )

    def test_default_call_has_no_width_argument(self):
        p = self._proposer()
        self._call(p)
        kwargs = p.model.call_args.kwargs
        assert "verify_width" not in kwargs
        assert kwargs["cur_num_draft_tokens"].tolist() == [7]
        assert kwargs["prev_sampled_token_ids"].shape == (1, 8)

    def test_width_call_passes_a_marker_of_that_length(self):
        p = self._proposer()
        self._call(p, num_verify_tokens=3)
        kwargs = p.model.call_args.kwargs
        assert kwargs["verify_width"].shape == (3,)
        assert kwargs["cur_num_draft_tokens"].tolist() == [3]
        assert kwargs["prev_sampled_token_ids"].shape == (1, 4)

    def test_width_must_fit(self):
        p = self._proposer()
        with pytest.raises(ValueError, match="between 1 and"):
            self._call(p, num_verify_tokens=8)

    def test_synthetic_inputs_of_a_width(self):
        p = self._proposer()
        p.model.config.hidden_size = 4
        p.draft_model_config.hf_config.dflash_config = {"target_layer_ids": [0]}
        inputs = p._build_synthetic_inputs(4, 1, num_verify_tokens=3)
        assert inputs["num_verify_tokens"] == 3
        assert inputs["raw_sampled_token_ids"].shape == (1, 4)
        assert inputs["cur_num_draft_tokens"].tolist() == [3]
        default = p._build_synthetic_inputs(8, 1)
        assert "num_verify_tokens" not in default
        assert default["raw_sampled_token_ids"].shape == (1, 8)


def test_more_tiers_pick_the_last_tier_reached():
    from vllm_neuron.vllm.spec_decode.dflash_verify_width import DFlashVerifyWidthPolicy

    p = DFlashVerifyWidthPolicy(15, 2279, 7, ((3000, 5), (5000, 4)))
    assert [p.width_for_prompt(n) for n in (404, 2278, 2279, 2999, 3000, 4999, 5000, 9000)] == [15, 15, 7, 7, 5, 5, 4, 4]
    assert p.extra_widths == (7, 5, 4)
    assert p.widths == (15, 7, 5, 4)
    assert [p.compiled_width(n) for n in (1, 4, 5, 6, 7, 8, 15)] == [4, 4, 5, 7, 7, 15, 15]


def test_tier_env_parsing(monkeypatch):
    import pytest
    from vllm_neuron.vllm.spec_decode import dflash_verify_width as m

    assert m._parse_tiers("", 2279, 7) == ()
    assert m._parse_tiers("3000:5", 2279, 7) == ((3000, 5),)
    assert m._parse_tiers("3000:5,5000:4", 2279, 7) == ((3000, 5), (5000, 4))
    for bad in ("2000:5", "3000:7", "3000:5,2900:4", "3000:5,5000:5", "x", "3000"):
        with pytest.raises(ValueError):
            m._parse_tiers(bad, 2279, 7)


def test_one_tier_policy_unchanged():
    from vllm_neuron.vllm.spec_decode.dflash_verify_width import DFlashVerifyWidthPolicy

    p = DFlashVerifyWidthPolicy(15, 2600, 7)
    assert p.tiers == ((2600, 7),)
    assert p.extra_widths == (7,)
    assert p.widths == (15, 7)
    assert [p.compiled_width(n) for n in (3, 7, 9)] == [7, 7, 15]
