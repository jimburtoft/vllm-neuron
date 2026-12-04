# SPDX-License-Identifier: Apache-2.0
"""DFlash verify width K below the draft block size.

The draft runs its full trained block of ``block_size`` query tokens, and the
target verifies only the first ``K = num_speculative_tokens`` drafts. The
checks cover:

* The drafts at ``K`` are the first ``K`` drafts of the full-width block, with
  the same logits, on a tiny random draft on CPU (paged KV cache, per-layer
  masks, eager and ``torch.compile(fullgraph=True)``).
* The query block does not write KV for the offsets above ``K``. The
  scheduler does not reserve those slots.
* At ``K = block_size - 1`` the proposal inputs are the same as before.
* A greedy verify of the ``K`` drafts gives the same tokens as plain greedy
  decoding of the target, for every ``K``.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest test/vllm_neuron/vllm/spec_decode/test_dflash_verify_width.py
"""

import pytest
import torch

from test.vllm_neuron.vllm.spec_decode import test_dflash_layer_attention as _la
from test.vllm_neuron.vllm.spec_decode.test_dflash_layer_attention import (
    FULL,
    SWA,
    _load_into_neuron_draft,
    _random_weights,
    _tiny_cfg,
)

pytestmark = [pytest.mark.fast]
_needs_tp = pytest.mark.usefixtures("single_rank_tp")

# The 1-rank TP group fixture of the layer-attention tests.
single_rank_tp = _la.single_rank_tp

BLOCK = 8
KV_BLOCK = 16
MAX_BLOCKS = 8
NUM_BLOCKS = 16
START_LAYER = 30
# No live request uses block 0, the null block.
BLOCK_TABLE = [[3, 9, 1, 12, 5, 7, 2, 14]]


def _build_draft(cfg, num_spec, seed=1234):
    from vllm_neuron.model.neuron_config import NeuronConfig
    from vllm_neuron.model.qwen3.dflash_model import DFlashQwen3ForCausalLM

    gen = torch.Generator().manual_seed(seed)
    cfg.neuron_config = NeuronConfig(on_device_sampling_config=None)
    model = DFlashQwen3ForCausalLM(cfg, start_layer_idx=START_LAYER).eval()
    _load_into_neuron_draft(model, _random_weights(cfg, gen), cfg)
    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(
            torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.5
        )
        model.lm_head.weight.copy_(
            torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.1
        )
    model.num_speculative_tokens = num_spec
    model._return_logits = True
    kv = {}
    for spec in model.get_kv_spec().layers:
        shape = (NUM_BLOCKS, spec.num_kv_heads, KV_BLOCK, spec.head_size)
        kv[spec.name] = [torch.zeros(shape), torch.zeros(shape)]
    model.bind_kv_cache(kv)
    return model, kv


def _meta(num_layers):
    per_layer = {
        "slot_mapping": None,
        "block_size": KV_BLOCK,
        "block_table_tensor": torch.tensor(BLOCK_TABLE, dtype=torch.int32),
        "max_blocks_per_seq": MAX_BLOCKS,
    }
    return {
        f"layers.{START_LAYER + i}.self_attn": dict(per_layer)
        for i in range(num_layers)
    }


def _propose(model, ctx, bonus, compiled, cur_num_draft_tokens=None):
    ctx_len = ctx.shape[0]
    run = model
    if compiled:
        torch._dynamo.reset()
        run = torch.compile(model, backend="eager", fullgraph=True)
    return run(
        target_positions=torch.arange(ctx_len),
        target_hidden_states=ctx,
        last_token_indices=torch.tensor([ctx_len - 1]),
        attn_metadata=_meta(len(model.model.layers)),
        raw_sampled_token_ids=torch.tensor([[bonus]], dtype=torch.int32),
        prev_sampled_token_ids=None,
        prev_num_draft_tokens=None,
        req_indices_per_token=None,
        cur_num_draft_tokens=cur_num_draft_tokens,
    )


def _slot(pos):
    table = BLOCK_TABLE[0]
    return table[pos // KV_BLOCK], pos % KV_BLOCK


@_needs_tp
@pytest.mark.parametrize(
    "layer_types,window", [([SWA, SWA, FULL], 24), ([FULL] * 3, None)]
)
@pytest.mark.parametrize("num_spec", [1, 3, 5])
@pytest.mark.parametrize("ctx_len", [29, 37])
@pytest.mark.parametrize("compiled", [False, True])
def test_partial_verify_drafts_are_a_prefix_of_the_full_block(
    layer_types, window, num_spec, ctx_len, compiled
):
    cfg = _tiny_cfg(layer_types, window)
    cfg.block_size = BLOCK
    full, full_kv = _build_draft(cfg, BLOCK - 1)
    part, part_kv = _build_draft(cfg, num_spec)
    ctx = torch.randn(
        ctx_len, 2 * cfg.hidden_size, generator=torch.Generator().manual_seed(5)
    )

    f_all, f_drafts, f_logits = _propose(full, ctx, 17, compiled)
    p_all, p_drafts, p_logits = _propose(part, ctx, 17, compiled)

    assert f_drafts.shape == (1, BLOCK - 1)
    assert p_drafts.shape == (1, num_spec)
    assert p_all.shape == (1, num_spec + 1)
    assert p_all[0, 0].item() == 17
    assert torch.equal(p_drafts, f_drafts[:, :num_spec])
    assert torch.equal(p_all, f_all[:, : num_spec + 1])
    torch.testing.assert_close(p_logits, f_logits[:num_spec], atol=0, rtol=0)

    # KV: the context and the block offsets 0..K hold the same values as at
    # full width. The offsets above K are not written. Only the null block
    # gets their writes.
    for name in full_kv:
        for f_cache, p_cache in zip(full_kv[name], part_kv[name]):
            for pos in range(ctx_len + num_spec + 1):
                b, o = _slot(pos)
                assert torch.equal(p_cache[b, :, o], f_cache[b, :, o]), (name, pos)
            for pos in range(ctx_len + num_spec + 1, ctx_len + BLOCK):
                b, o = _slot(pos)
                assert torch.count_nonzero(p_cache[b, :, o]) == 0, (name, pos)
                assert torch.count_nonzero(f_cache[b, :, o]) > 0, (name, pos)
            live = sorted({_slot(p)[0] for p in range(ctx_len + BLOCK)})
            other = [i for i in range(1, NUM_BLOCKS) if i not in live]
            assert torch.count_nonzero(p_cache[other]) == 0


@_needs_tp
def test_partial_verify_with_rejections_uses_current_draft_count():
    """The rejected-draft count uses the K drafts of the step, not block - 1."""
    cfg = _tiny_cfg([SWA, SWA, FULL], 24)
    cfg.block_size = BLOCK
    num_spec = 3
    model, _ = _build_draft(cfg, num_spec)
    ctx_len = 1 + num_spec  # one verify step of K + 1 rows
    ctx = torch.randn(
        ctx_len, 2 * cfg.hidden_size, generator=torch.Generator().manual_seed(3)
    )
    base = 40
    # One accepted draft: 2 valid tokens of the K + 1 = 4 rows.
    raw = torch.tensor([[11, 12, -1, -1]], dtype=torch.int32)
    out = model._prepare_proposal_inputs(
        target_positions=torch.arange(base, base + ctx_len),
        target_hidden_states=ctx,
        last_token_indices=torch.tensor([ctx_len - 1]),
        attn_metadata=_meta(3),
        raw_sampled_token_ids=raw,
        prev_sampled_token_ids=None,
        prev_num_draft_tokens=None,
        req_indices_per_token=None,
        cur_num_draft_tokens=torch.tensor([num_spec], dtype=torch.int32),
    )
    input_ids, positions, meta, keep_idx = out[0], out[1], out[2], out[3]
    # Bonus at base + 3; 2 of the 3 drafts rejected, so the next block starts
    # at base + 3 + 1 - 2 = base + 2.
    assert positions.tolist() == list(range(base + 2, base + 2 + BLOCK))
    assert input_ids.tolist() == [12] + [cfg.mask_token_id] * (BLOCK - 1)
    assert keep_idx.tolist() == list(range(1, BLOCK))
    slots = next(iter(meta.values()))["slot_mapping"]
    expected = []
    for k, pos in enumerate(positions.tolist()):
        b, o = _slot(pos)
        expected.append(b * KV_BLOCK + o if k <= num_spec else 0)
    assert slots.tolist() == expected


@_needs_tp
def test_full_width_proposal_inputs_are_unchanged():
    """At K = block - 1 every query token keeps its KV slot."""
    cfg = _tiny_cfg([FULL] * 3, None)
    cfg.block_size = BLOCK
    model, _ = _build_draft(cfg, BLOCK - 1)
    ctx_len = 21
    ctx = torch.zeros(ctx_len, 2 * cfg.hidden_size)
    out = model._prepare_proposal_inputs(
        target_positions=torch.arange(ctx_len),
        target_hidden_states=ctx,
        last_token_indices=torch.tensor([ctx_len - 1]),
        attn_metadata=_meta(3),
        raw_sampled_token_ids=torch.tensor([[5]], dtype=torch.int32),
        prev_sampled_token_ids=None,
        prev_num_draft_tokens=None,
        req_indices_per_token=None,
        cur_num_draft_tokens=None,
    )
    positions, meta, keep_idx = out[1], out[2], out[3]
    slots = next(iter(meta.values()))["slot_mapping"]
    assert keep_idx.tolist() == list(range(1, BLOCK))
    assert slots.tolist() == [
        _slot(p)[0] * KV_BLOCK + _slot(p)[1] for p in positions.tolist()
    ]


@_needs_tp
@pytest.mark.parametrize("num_spec", [0, BLOCK])
def test_model_rejects_verify_width_outside_block(num_spec):
    cfg = _tiny_cfg([FULL] * 3, None)
    cfg.block_size = BLOCK
    model, _ = _build_draft(cfg, num_spec)
    with pytest.raises(ValueError, match="between 1 and block_size - 1"):
        _propose(model, torch.zeros(9, 2 * cfg.hidden_size), 3, compiled=False)


# ---------------------------------------------------------------------------
# Greedy verify of a draft prefix is exact
# ---------------------------------------------------------------------------


def _greedy_verify(target_next, prefix, drafts):
    """vLLM greedy rejection: accept drafts while they match the target argmax.

    Returns the emitted tokens: the accepted drafts plus one target token.
    """
    out = []
    ctx = list(prefix)
    for d in drafts:
        t = target_next(ctx)
        if t != d:
            out.append(t)
            return out
        out.append(d)
        ctx.append(d)
    out.append(target_next(ctx))
    return out


@pytest.mark.parametrize("num_spec", [1, 3, 7, 11, 15])
def test_greedy_verify_of_a_draft_prefix_matches_plain_greedy(num_spec):
    gen = torch.Generator().manual_seed(0)
    vocab = 11
    table = torch.randint(0, vocab, (vocab, vocab), generator=gen)

    def target_next(ctx):
        return int(table[ctx[-2] if len(ctx) > 1 else 0, ctx[-1]])

    def draft_block(ctx, n):
        # A draft that is right for a few tokens and then wrong.
        seq, out = list(ctx), []
        for i in range(n):
            t = target_next(seq)
            if (len(ctx) + i) % 5 == 4:
                t = (t + 1) % vocab
            out.append(t)
            seq.append(t)
        return out

    prompt = [1, 2]
    ref = list(prompt)
    while len(ref) < 80:
        ref.append(target_next(ref))

    seq = list(prompt)
    while len(seq) < 80:
        block = draft_block(seq, 15)  # the full trained block
        seq += _greedy_verify(target_next, seq, block[:num_spec])
    assert seq[:80] == ref
