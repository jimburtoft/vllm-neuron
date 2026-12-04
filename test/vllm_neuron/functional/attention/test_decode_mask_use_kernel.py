# SPDX-License-Identifier: Apache-2.0
"""gen_attention_decode_mask(use_kernel=False) never calls the NKI mask kernel."""

import torch

import vllm_neuron.functional.attention.attention_decode_mask as m


def _mask(**kw):
    bs, s_active, s_prior = 2, 4, 256
    pos = torch.tensor([[10, 11, 12, 13, 40, 41, 42, 43]], dtype=torch.float32)
    return m.gen_attention_decode_mask(
        pos_ids=pos,
        bs=bs,
        q_head=4,
        s_active=s_active,
        s_prior=s_prior,
        block_len=32,
        is_causal=False,
        **kw,
    )


def test_use_kernel_false_skips_the_kernel(monkeypatch):
    ref = _mask()  # CPU without the simulator: torch build
    calls = []

    def kernel(*a, **k):
        calls.append(1)
        raise AssertionError("kernel called")

    monkeypatch.setattr(m, "_can_use_kernel", lambda *a, **k: True)
    monkeypatch.setattr(m, "_gen_mask_via_kernel", kernel)
    out = _mask(use_kernel=False)
    assert not calls
    assert torch.equal(out, ref)


def test_use_kernel_false_keeps_the_folded_gqa_layout():
    a = _mask(kv_heads=2)
    b = _mask(kv_heads=2, use_kernel=False)
    assert torch.equal(a, b)
