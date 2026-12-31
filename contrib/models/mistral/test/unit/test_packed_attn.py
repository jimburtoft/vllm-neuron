# SPDX-License-Identifier: Apache-2.0
# Created by Neuron Agentic Development (NAD)
"""CPU unit tests for packed prefill in halves (``src/packed_attn.py``, ``MISTRAL_PACKED_ATTN_SKIP``).

    pip install -e contrib/models/mistral
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/mistral/test/unit/test_packed_attn.py -v
"""

import numpy as np
import pytest
import torch

pytest.importorskip("vllm")

from mistral_neuron import packed_attn  # noqa: E402
from vllm_neuron.vllm.core import packed_prefill  # noqa: E402


def test_switch_default_off(monkeypatch):
    monkeypatch.delenv("MISTRAL_PACKED_ATTN_SKIP", raising=False)
    assert not packed_attn.packed_attn_skip()
    monkeypatch.setenv("MISTRAL_PACKED_ATTN_SKIP", "1")
    assert packed_attn.packed_attn_skip()


def test_halves_offsets_fit_and_order():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        total = int(rng.choice([1536, 2048]))
        n = int(rng.integers(1, 9))
        lens = rng.integers(1, total // 2 + 200, n)
        off = packed_prefill.halves_offsets(lens, total)
        half = total // 2
        if off is None:
            continue
        # No prompt crosses the middle, no overlap, inside the step.
        for o, length in zip(off, lens):
            assert o // half == (o + length - 1) // half
        cover = np.zeros(total, dtype=int)
        for o, length in zip(off, lens):
            cover[o : o + length] += 1
        assert cover.max() <= 1
        # Rows of a half keep their order.
        for h in (0, 1):
            rows = [r for r in range(n) if off[r] // half == h]
            assert list(off[rows]) == sorted(off[rows])


def test_halves_offsets_rejects_what_does_not_fit():
    assert packed_prefill.halves_offsets([1025], 2048) is None
    assert packed_prefill.halves_offsets([700, 700, 700], 2048) is None
    assert packed_prefill.halves_offsets([1024, 1024], 2048).tolist() == [0, 1024]


def test_halves_bounds_and_token_dest():
    lens = np.array([300, 500, 200, 9])
    off = packed_prefill.halves_offsets(lens, 2048)
    lo, hi = packed_prefill.halves_bounds(lens, off, 2048)
    assert lo.shape == hi.shape == (2, 1024)
    dest = packed_prefill.halves_token_dest(lens, off)
    flat_lo = (lo + np.array([[0], [1024]])).reshape(-1)
    flat_hi = (hi + np.array([[0], [1024]])).reshape(-1)
    start = 0
    for r, length in enumerate(lens):
        d = dest[start : start + length]
        assert (d == np.arange(off[r], off[r] + length)).all()
        assert (flat_lo[d] == off[r]).all() and (flat_hi[d] == off[r] + length).all()
        start += length
    # Every token's segment is non-empty and inside its half.
    assert (hi > lo).all() and (lo >= 0).all() and (hi <= 1024).all()
    assert (np.arange(1024)[None, :] >= lo).all() and (np.arange(1024)[None, :] < hi).all()


def _packed_reference(q, k, v, lens, scale):
    """Causal attention of each prompt on its own, back to back: [Nh, Dh, T_real]."""
    outs, start = [], 0
    for length in lens:
        qs, ks, vs = q[:, :, start : start + length], k[:, :, start : start + length], v[:, start : start + length]
        s = torch.einsum("hdq,hdk->hqk", qs, ks) * scale
        mask = torch.ones(length, length, dtype=torch.bool).tril()
        p = torch.softmax(s.masked_fill(~mask, float("-inf")), dim=-1)
        outs.append(torch.einsum("hqk,hkd->hdq", p, vs))
        start += length
    return torch.cat(outs, dim=2)


@pytest.mark.parametrize("total,lens", [(256, [40, 70, 100]), (512, [256, 200, 30, 1]), (2048, [900, 300, 500, 200, 7])])
def test_halves_attention_matches_per_prompt_attention(total, lens):
    torch.manual_seed(0)
    nh, dh = 4, 16
    scale = dh**-0.5
    real = sum(lens)
    q_real = torch.randn(nh, dh, real)
    k_real = torch.randn(nh, dh, real)
    v_real = torch.randn(nh, real, dh)
    ref = _packed_reference(q_real, k_real, v_real, lens, scale)

    off = packed_prefill.halves_offsets(lens, total)
    assert off is not None
    dest = torch.from_numpy(packed_prefill.halves_token_dest(lens, off))
    q = torch.randn(nh, dh, total)  # padding tokens: random, must not leak
    k = torch.randn(nh, dh, total)
    v = torch.randn(nh, total, dh)
    q[:, :, dest], k[:, :, dest], v[:, dest] = q_real, k_real, v_real
    lo, hi = packed_prefill.halves_bounds(lens, off, total)
    meta = {"packed_bound_min": torch.from_numpy(lo), "packed_bound_max": torch.from_numpy(hi)}
    attn_metadata = {"layers.0.self_attn": meta}
    out = packed_attn.halves_attention(q, k, v, meta, attn_metadata, scale=scale)
    assert out.shape == (2, nh, dh, total // 2)
    # [2, Nh, Dh, T/2] -> [Nh, Dh, T] in token order.
    flat = out.permute(1, 2, 0, 3).reshape(nh, dh, total)
    torch.testing.assert_close(flat[:, :, dest], ref, rtol=1e-4, atol=1e-5)
    # The expanded bounds are cached for the next layers.
    assert packed_attn._HALVES_BOUNDS_CACHE_KEY in attn_metadata
