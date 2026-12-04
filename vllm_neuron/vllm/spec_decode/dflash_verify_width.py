# SPDX-License-Identifier: Apache-2.0
"""Verify width of a DFlash request by its prompt length.

A long prompt (for example a long audio clip) gives a low acceptance length,
so most of the rows of a full-width verify step are rejected work. With
``VLLM_NEURON_DFLASH_LONG_PROMPT_TOKENS`` and
``VLLM_NEURON_DFLASH_LONG_VERIFY_TOKENS`` set, a request whose prompt has at
least ``LONG_PROMPT_TOKENS`` tokens verifies only ``LONG_VERIFY_TOKENS`` drafts
per step. The other requests verify all ``num_speculative_tokens`` drafts.

The draft still runs its full trained block, so the drafts of a long request
are the first ``LONG_VERIFY_TOKENS`` drafts of the full block. A greedy verify
of a prefix of the proposal is exact, so the output does not change.

The scheduler (placeholder drafts under async scheduling) and the model runner
(verify graph, draft output) read the same policy from this module, so they
always agree on the width of a request.

The policy applies only to a DFlash speculative configuration with
``max_num_seqs == 1``. Each step then has one request and one verify width.
"""

from __future__ import annotations

import itertools
import logging
import math
import os
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

LONG_PROMPT_TOKENS_ENV = "VLLM_NEURON_DFLASH_LONG_PROMPT_TOKENS"
LONG_VERIFY_TOKENS_ENV = "VLLM_NEURON_DFLASH_LONG_VERIFY_TOKENS"
# Extra tiers above the first long one: "PROMPT_TOKENS:WIDTH,..." e.g. "3000:5".
VERIFY_TIERS_ENV = "VLLM_NEURON_DFLASH_VERIFY_TIERS"


@dataclass(frozen=True)
class DFlashVerifyWidthPolicy:
    """Verify width of each request.

    Attributes:
        num_speculative_tokens: Width of a short request (the configured K).
        long_prompt_tokens: Smallest prompt length of a long request.
        long_verify_tokens: Width of a long request (K_long < K).
    """

    num_speculative_tokens: int
    long_prompt_tokens: int
    long_verify_tokens: int
    # More tiers (VLLM_NEURON_DFLASH_VERIFY_TIERS): ((min prompt tokens, width), ...)
    # above the first long tier, prompt thresholds ascending, widths descending.
    more_tiers: tuple = ()

    @property
    def tiers(self) -> tuple:
        """All long tiers ``((min prompt tokens, width), ...)``, ascending thresholds."""
        return ((self.long_prompt_tokens, self.long_verify_tokens),) + tuple(self.more_tiers)

    def width_for_prompt(self, num_prompt_tokens: int) -> int:
        """Return the drafts to verify per step for a prompt length.

        Example:
            >>> p = DFlashVerifyWidthPolicy(15, 2600, 7)
            >>> p.width_for_prompt(404), p.width_for_prompt(2600)
            (15, 7)
            >>> q = DFlashVerifyWidthPolicy(15, 2279, 7, ((3000, 5),))
            >>> q.width_for_prompt(2500), q.width_for_prompt(3000)
            (7, 5)
        """
        width = self.num_speculative_tokens
        for threshold, w in self.tiers:
            if num_prompt_tokens >= threshold:
                width = w
        return width

    def compiled_width(self, num_drafts: int) -> int:
        """Return the smallest compiled verify width that holds ``num_drafts``.

        Example:
            >>> p = DFlashVerifyWidthPolicy(15, 2600, 7)
            >>> p.compiled_width(7), p.compiled_width(3), p.compiled_width(9)
            (7, 7, 15)
            >>> q = DFlashVerifyWidthPolicy(15, 2279, 7, ((3000, 5),))
            >>> q.compiled_width(5), q.compiled_width(6), q.compiled_width(3)
            (5, 7, 5)
        """
        for w in sorted(self.extra_widths):
            if num_drafts <= w:
                return w
        return self.num_speculative_tokens

    @property
    def widths(self) -> tuple[int, ...]:
        """The compiled verify widths, ``(K, K_long, ...)``."""
        return (self.num_speculative_tokens,) + self.extra_widths

    @property
    def extra_widths(self) -> tuple[int, ...]:
        """The verify widths below K, each with its own verify graph."""
        return tuple(w for _, w in self.tiers)

    # The draft of a long request returns K_long drafts (its own draft graph),
    # and the rejection output keeps the step width.
    full_draft_output = False
    pad_spec_output = False


def _read_int(name: str) -> int | None:
    value = os.getenv(name, "").strip()
    if not value:
        return None
    try:
        return int(value)
    except ValueError as e:
        raise ValueError(f"{name} must be an integer; got {value!r}") from e


def dflash_verify_width_policy(vllm_config: Any) -> DFlashVerifyWidthPolicy | None:
    """Return the verify-width policy of a configuration, or None when it is off.

    The policy is on when ``VLLM_NEURON_DFLASH_LONG_PROMPT_TOKENS`` is set to a
    value greater than 0. ``VLLM_NEURON_DFLASH_LONG_VERIFY_TOKENS`` must then be
    set too.

    Args:
        vllm_config: Engine configuration.

    Returns:
        The policy, or None when the environment variables are not set or the
        configuration has no DFlash speculation.

    Raises:
        ValueError: If the policy is requested with a configuration that it does
            not support (not DFlash, ``max_num_seqs > 1``, or a long width that
            is not in ``[1, num_speculative_tokens - 1]``).
    """
    long_prompt_tokens = _read_int(LONG_PROMPT_TOKENS_ENV)
    if long_prompt_tokens is None or long_prompt_tokens <= 0:
        return None
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is None or getattr(spec, "method", None) != "dflash":
        raise ValueError(
            f"{LONG_PROMPT_TOKENS_ENV} needs a DFlash speculative configuration"
        )
    long_verify_tokens = _read_int(LONG_VERIFY_TOKENS_ENV)
    if long_verify_tokens is None:
        raise ValueError(
            f"{LONG_PROMPT_TOKENS_ENV} is set, so {LONG_VERIFY_TOKENS_ENV} must be set"
        )
    num_spec = int(spec.num_speculative_tokens)
    if not 1 <= long_verify_tokens < num_spec:
        raise ValueError(
            f"{LONG_VERIFY_TOKENS_ENV} ({long_verify_tokens}) must be between 1 and "
            f"num_speculative_tokens - 1 ({num_spec - 1})"
        )
    max_num_seqs = int(vllm_config.scheduler_config.max_num_seqs)
    if max_num_seqs != 1:
        raise ValueError(
            f"{LONG_PROMPT_TOKENS_ENV} supports only max_num_seqs 1; got {max_num_seqs}"
        )
    more = _parse_tiers(os.getenv(VERIFY_TIERS_ENV, ""), long_prompt_tokens, long_verify_tokens)
    return DFlashVerifyWidthPolicy(num_spec, long_prompt_tokens, long_verify_tokens, more)


def _parse_tiers(text: str, first_threshold: int, first_width: int) -> tuple:
    """Parse ``"T1:W1,T2:W2"``: thresholds above ``first_threshold`` ascending,
    widths below ``first_width`` descending (each tier has its own graphs)."""
    text = text.strip()
    if not text:
        return ()
    tiers, prev_t, prev_w = [], first_threshold, first_width
    for part in text.split(","):
        try:
            t_s, w_s = part.split(":")
            t, w = int(t_s), int(w_s)
        except ValueError as e:
            raise ValueError(f"{VERIFY_TIERS_ENV}: bad tier {part!r}; want PROMPT_TOKENS:WIDTH") from e
        if t <= prev_t or not 1 <= w < prev_w:
            raise ValueError(
                f"{VERIFY_TIERS_ENV}: tier {part!r} must have a threshold above {prev_t} "
                f"and a width in [1, {prev_w - 1}]"
            )
        tiers.append((t, w)); prev_t, prev_w = t, w
    return tuple(tiers)


# ---------------------------------------------------------------------------
# Adaptive verify width (per request, per step, from the running acceptance)
# ---------------------------------------------------------------------------

ADAPTIVE_ENV = "VLLM_NEURON_DFLASH_ADAPTIVE"
VERIFY_WIDTHS_ENV = "VLLM_NEURON_DFLASH_VERIFY_WIDTHS"
ADAPTIVE_MODE_ENV = "VLLM_NEURON_DFLASH_ADAPTIVE_MODE"
ADAPTIVE_ALPHA_ENV = "VLLM_NEURON_DFLASH_ADAPTIVE_ALPHA"
ADAPTIVE_MARGIN_ENV = "VLLM_NEURON_DFLASH_ADAPTIVE_MARGIN"
STEP_COSTS_ENV = "VLLM_NEURON_DFLASH_STEP_COSTS_MS"
ADAPTIVE_LOG_ENV = "VLLM_NEURON_DFLASH_ADAPTIVE_LOG"

DEFAULT_VERIFY_WIDTHS = "3,7,11,15"
DEFAULT_STEP_COSTS_MS = "3:17,7:21,11:24,15:27"
ADAPTIVE_MODES = ("margin", "cost")


@dataclass
class AdaptiveWidthState:
    """Acceptance history of one request.

    Attributes:
        ema_accepted: EMA of the accepted drafts per step (margin mode), or
            None before the first verify step.
        cond_accept: Per draft position ``i`` (index ``i - 1``), an EMA of
            ``P(accept i | accepted i - 1)`` (cost mode). Starts at 1.
        width: Width chosen for the last scheduled step.
        width_counts: Verify steps per width, for the end-of-request log.
        steps: Verify steps observed.
    """

    ema_accepted: float | None = None
    cond_accept: list[float] = field(default_factory=list)
    width: int | None = None
    width_counts: dict[int, int] = field(default_factory=dict)
    steps: int = 0
    # (trimmed list, full list) of the last trim, kept by the scheduler.
    trimmed: tuple | None = None


@dataclass(frozen=True)
class DFlashAdaptiveWidthPolicy:
    """Verify width of each step, from the request's running acceptance.

    The draft always returns all ``num_speculative_tokens`` (K) drafts. The
    scheduler gives each step the first ``w`` of them, with ``w`` from
    :meth:`choose`. A greedy verify of a prefix of the proposal is exact, so the
    output does not depend on the choice.

    Attributes:
        num_speculative_tokens: K, the widest verify step and the KV lookahead.
        widths: The compiled verify widths, ascending, ending at K.
        mode: ``"margin"`` or ``"cost"``.
        alpha: EMA weight of the newest step.
        margin: Headroom factor of the margin mode.
        costs_ms: ``(width, ms)`` points of the step cost, ascending by width.
        start: The prompt-length policy of the first step, or None (start at K).
    """

    num_speculative_tokens: int
    widths: tuple[int, ...]
    mode: str = "margin"
    alpha: float = 0.3
    margin: float = 1.5
    costs_ms: tuple[tuple[int, float], ...] = ()
    start: DFlashVerifyWidthPolicy | None = None

    # The draft returns K drafts at every width, and the target pads its
    # rejection output to K + 1 columns so the next step's async correction has
    # one shape for every pair of widths.
    full_draft_output = True
    pad_spec_output = True

    @property
    def extra_widths(self) -> tuple[int, ...]:
        """The verify widths below K, each with its own verify and draft graph."""
        return tuple(w for w in self.widths if w != self.num_speculative_tokens)

    def compiled_width(self, num_drafts: int) -> int:
        """Return the smallest compiled verify width that holds ``num_drafts``.

        Example:
            >>> p = DFlashAdaptiveWidthPolicy(15, (3, 7, 11, 15))
            >>> p.compiled_width(3), p.compiled_width(4), p.compiled_width(15)
            (3, 7, 15)
        """
        for w in self.widths:
            if w >= num_drafts:
                return w
        return self.num_speculative_tokens

    def start_width(self, num_prompt_tokens: int) -> int:
        """Return the width of a request's first verify step."""
        if self.start is not None:
            return self.compiled_width(self.start.width_for_prompt(num_prompt_tokens))
        return self.num_speculative_tokens

    def new_state(self) -> AdaptiveWidthState:
        return AdaptiveWidthState(cond_accept=[1.0] * self.num_speculative_tokens)

    def observe(
        self, state: AdaptiveWidthState, num_drafts: int, num_accepted: int
    ) -> None:
        """Update ``state`` with one verify step of ``num_drafts`` drafts.

        Example:
            >>> p = DFlashAdaptiveWidthPolicy(15, (3, 7, 11, 15))
            >>> s = p.new_state()
            >>> p.observe(s, 15, 4); s.ema_accepted
            4.0
            >>> p.observe(s, 7, 7); round(s.ema_accepted, 2)
            4.9
        """
        if num_drafts <= 0:
            return
        num_accepted = max(0, min(num_accepted, num_drafts))
        a = self.alpha
        if state.ema_accepted is None:
            state.ema_accepted = float(num_accepted)
        else:
            state.ema_accepted = a * num_accepted + (1.0 - a) * state.ema_accepted
        # Positions 1 .. num_accepted were accepted. Position num_accepted + 1
        # was reached and rejected (if it was verified). Later positions were
        # not reached, so they keep their estimate.
        cond = state.cond_accept
        for i in range(1, min(num_accepted + 1, num_drafts) + 1):
            hit = 1.0 if i <= num_accepted else 0.0
            cond[i - 1] = a * hit + (1.0 - a) * cond[i - 1]
        state.steps += 1

    def step_cost(self, width: int) -> float:
        """Step cost in ms at ``width``: linear between the configured points.

        Example:
            >>> p = DFlashAdaptiveWidthPolicy(
            ...     15, (3, 7, 11, 15), costs_ms=((3, 17.0), (7, 21.0), (15, 27.0)))
            >>> p.step_cost(3), p.step_cost(11), p.step_cost(15)
            (17.0, 24.0, 27.0)
        """
        pts = self.costs_ms
        if not pts:
            return 1.0 + width
        if width <= pts[0][0]:
            if len(pts) == 1:
                return pts[0][1]
            (w0, c0), (w1, c1) = pts[0], pts[1]
        elif width >= pts[-1][0]:
            if len(pts) == 1:
                return pts[-1][1]
            (w0, c0), (w1, c1) = pts[-2], pts[-1]
        else:
            for (w0, c0), (w1, c1) in itertools.pairwise(pts):
                if w0 <= width <= w1:
                    break
        if w1 == w0:
            return c0
        return max(1e-6, c0 + (c1 - c0) * (width - w0) / (w1 - w0))

    def expected_tokens(self, state: AdaptiveWidthState, width: int) -> float:
        """Expected tokens of a verify step of ``width``: ``1 + sum_j P(accept 1..j)``."""
        total, prob = 1.0, 1.0
        for i in range(width):
            prob *= state.cond_accept[i]
            total += prob
        return total

    def choose(self, state: AdaptiveWidthState | None, num_prompt_tokens: int) -> int:
        """Return the verify width of the next step.

        Margin mode: the smallest width ``w`` with
        ``w >= ceil(ema_accepted * margin) + 1``, else K. Cost mode: the width
        with the most expected tokens per ms (the wider one on a tie).

        Example:
            >>> p = DFlashAdaptiveWidthPolicy(15, (3, 7, 11, 15))
            >>> s = p.new_state(); p.choose(s, 100)   # no verify step yet: K
            15
            >>> s.steps = 1; s.ema_accepted = 1.2; p.choose(s, 100)   # ceil(1.8) + 1 = 3
            3
            >>> s.ema_accepted = 4.5; p.choose(s, 100)   # ceil(6.75) + 1 = 8
            11
            >>> s.ema_accepted = 9.5; p.choose(s, 100)
            15
        """
        if state is None or state.steps == 0:
            return self.start_width(num_prompt_tokens)
        if self.mode == "cost":
            best_w, best = self.num_speculative_tokens, -1.0
            for w in self.widths:
                rate = self.expected_tokens(state, w) / self.step_cost(w)
                if rate >= best - 1e-12:
                    best_w, best = w, rate
            return best_w
        assert state.ema_accepted is not None
        need = math.ceil(state.ema_accepted * self.margin - 1e-9) + 1
        return self.compiled_width(need)


def _read_float(name: str, default: float) -> float:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError as e:
        raise ValueError(f"{name} must be a number; got {value!r}") from e


def _parse_widths(value: str, num_spec: int) -> tuple[int, ...]:
    try:
        widths = {int(v) for v in value.replace(" ", "").split(",") if v}
    except ValueError as e:
        raise ValueError(
            f"{VERIFY_WIDTHS_ENV} must be a comma-separated list of integers; "
            f"got {value!r}"
        ) from e
    if any(w < 1 for w in widths):
        raise ValueError(f"{VERIFY_WIDTHS_ENV} widths must be >= 1; got {value!r}")
    dropped = sorted(w for w in widths if w > num_spec)
    if dropped:
        logger.warning(
            "%s: widths %s are above num_speculative_tokens (%d) and are not used",
            VERIFY_WIDTHS_ENV,
            dropped,
            num_spec,
        )
    widths = {w for w in widths if w <= num_spec}
    widths.add(num_spec)
    return tuple(sorted(widths))


def _parse_costs(value: str) -> tuple[tuple[int, float], ...]:
    points: dict[int, float] = {}
    for item in value.replace(" ", "").split(","):
        if not item:
            continue
        try:
            w, ms = item.split(":")
            points[int(w)] = float(ms)
        except ValueError as e:
            raise ValueError(
                f"{STEP_COSTS_ENV} must look like '3:17,7:21'; got {value!r}"
            ) from e
    if not points or any(ms <= 0 for ms in points.values()):
        raise ValueError(f"{STEP_COSTS_ENV} needs positive costs; got {value!r}")
    return tuple(sorted(points.items()))


def adaptive_width_requested() -> bool:
    """Whether ``VLLM_NEURON_DFLASH_ADAPTIVE`` asks for the adaptive width."""
    return os.getenv(ADAPTIVE_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def dflash_adaptive_width_policy(vllm_config: Any) -> DFlashAdaptiveWidthPolicy | None:
    """Return the adaptive verify-width policy, or None when it is off.

    Raises:
        ValueError: On an unsupported configuration (not DFlash,
            ``max_num_seqs > 1``) or a malformed environment value.
    """
    if not adaptive_width_requested():
        return None
    spec = getattr(vllm_config, "speculative_config", None)
    if spec is None or getattr(spec, "method", None) != "dflash":
        raise ValueError(f"{ADAPTIVE_ENV} needs a DFlash speculative configuration")
    max_num_seqs = int(vllm_config.scheduler_config.max_num_seqs)
    if max_num_seqs != 1:
        raise ValueError(
            f"{ADAPTIVE_ENV} supports only max_num_seqs 1; got {max_num_seqs}"
        )
    num_spec = int(spec.num_speculative_tokens)
    start = dflash_verify_width_policy(vllm_config)
    widths = set(
        _parse_widths(
            os.getenv(VERIFY_WIDTHS_ENV, "") or DEFAULT_VERIFY_WIDTHS, num_spec
        )
    )
    if start is not None:
        widths.add(start.long_verify_tokens)
    mode = (os.getenv(ADAPTIVE_MODE_ENV, "") or "margin").strip().lower()
    if mode not in ADAPTIVE_MODES:
        raise ValueError(f"{ADAPTIVE_MODE_ENV} must be one of {ADAPTIVE_MODES}")
    alpha = _read_float(ADAPTIVE_ALPHA_ENV, 0.3)
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"{ADAPTIVE_ALPHA_ENV} must be in (0, 1]; got {alpha}")
    margin = _read_float(ADAPTIVE_MARGIN_ENV, 1.5)
    if margin <= 0.0:
        raise ValueError(f"{ADAPTIVE_MARGIN_ENV} must be > 0; got {margin}")
    costs = _parse_costs(os.getenv(STEP_COSTS_ENV, "") or DEFAULT_STEP_COSTS_MS)
    return DFlashAdaptiveWidthPolicy(
        num_speculative_tokens=num_spec,
        widths=tuple(sorted(widths)),
        mode=mode,
        alpha=alpha,
        margin=margin,
        costs_ms=costs,
        start=start,
    )


def dflash_width_policy(
    vllm_config: Any,
) -> DFlashVerifyWidthPolicy | DFlashAdaptiveWidthPolicy | None:
    """Return the verify-width policy in effect: adaptive, by prompt length, or None.

    With ``VLLM_NEURON_DFLASH_ADAPTIVE`` set, the prompt-length variables only
    pick the first width of each request.
    """
    adaptive = dflash_adaptive_width_policy(vllm_config)
    if adaptive is not None:
        return adaptive
    return dflash_verify_width_policy(vllm_config)
