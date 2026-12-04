# SPDX-License-Identifier: Apache-2.0
"""DFlash draft step options. Each option must give the same drafts as the default.

* ``VLLM_NEURON_DFLASH_SHARDED_ARGMAX``: ``sharded_greedy_argmax`` gives the ids
  of ``torch.argmax`` over the full vocab (lowest id on a tie), on one rank and
  when the vocab is split into shards, also with ties across shards.
* ``VLLM_NEURON_DFLASH_FAST_MASK`` and ``VLLM_NEURON_DFLASH_MASK_U8``: the mask
  has the same values as the default build, at the draft shapes.
* ``VLLM_NEURON_DFLASH_SKIP_BLOCK_KV_WRITE``: the cache does not get the query
  block K/V, and the drafts of this step and of the next steps do not change.
* All options together: drafts and logits are equal to the default draft, on a
  tiny random draft (eager and ``torch.compile(fullgraph=True)``).

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest test/vllm_neuron/vllm/spec_decode/test_dflash_draft_step_options.py
"""

import socket
from unittest import mock

import pytest
import torch
import torch.multiprocessing as mp

from test.vllm_neuron.vllm.spec_decode import test_dflash_layer_attention as _la
from test.vllm_neuron.vllm.spec_decode.test_dflash_layer_attention import (
    FULL,
    SWA,
    _load_into_neuron_draft,
    _random_weights,
    _tiny_cfg,
)
from vllm_neuron.functional.argmax import (
    _local_lowest_argmax,
    _shard_argmax_chunks,
    combine_shard_argmax,
    sharded_greedy_argmax,
)

pytestmark = [pytest.mark.fast]
single_rank_tp = _la.single_rank_tp
_needs_tp = pytest.mark.usefixtures("single_rank_tp")

ALL_FLAGS = (
    "VLLM_NEURON_DFLASH_FAST_MASK",
    "VLLM_NEURON_DFLASH_MASK_U8",
    "VLLM_NEURON_DFLASH_SHARDED_ARGMAX",
    "VLLM_NEURON_DFLASH_SKIP_BLOCK_KV_WRITE",
)


def _tied_logits(rows, width, dtype, seed, ties_per_row=3):
    """bf16-like logits with several exact copies of the row max."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, width, generator=gen).to(dtype)
    for r in range(rows):
        cols = torch.randperm(width, generator=gen)[:ties_per_row]
        x[r, cols] = x[r].max() + 1
    return x


# ---------------------------------------------------------------------------
# Sharded greedy argmax
# ---------------------------------------------------------------------------


def test_shard_argmax_chunks():
    assert _shard_argmax_chunks(15, 65536) == 8
    assert _shard_argmax_chunks(16, 65536) == 8
    assert _shard_argmax_chunks(1, 65536) == 128
    assert _shard_argmax_chunks(15, 384) == 8
    assert _shard_argmax_chunks(3, 6) == 2
    assert _shard_argmax_chunks(130, 64) == 1


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(15, 4096), (1, 256), (7, 384), (16, 1000)])
@pytest.mark.parametrize("ties", [0, 1, 4])
def test_local_argmax_matches_torch_argmax(dtype, shape, ties):
    x = _tied_logits(*shape, dtype, seed=sum(shape) + ties, ties_per_row=ties)
    value, index = _local_lowest_argmax(x)
    assert torch.equal(index.to(torch.int64), torch.argmax(x, dim=-1))
    assert torch.equal(value, x.max(dim=-1).values)
    ids = sharded_greedy_argmax(x, None)
    assert ids.dtype == torch.int32
    assert torch.equal(ids.to(torch.int64), torch.argmax(x, dim=-1))


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_shard_combine_matches_full_vocab_argmax(tp, dtype):
    """Split the vocab as the lm_head does; ties inside and across shards."""
    rows, width = 15, 4096
    x = _tied_logits(rows, width, dtype, seed=tp)
    # The same max in two shards: the lower shard must win.
    x[0, 5] = x[0, width - 3] = x[0].max() + 2
    # The same max at the first column of two later shards.
    shard = width // tp
    x[1, shard] = x[1, (tp - 1) * shard] = x[1].max() + 2
    values, indices = zip(*(_local_lowest_argmax(s) for s in x.split(shard, dim=1)))
    ids = combine_shard_argmax(
        torch.stack(values).to(torch.float32),
        torch.stack(indices).to(torch.float32),
        shard,
    )
    assert torch.equal(ids, torch.argmax(x, dim=-1))
    assert ids[0] == 5 and ids[1] == shard


def test_nan_row_gives_an_id_in_range():
    x = torch.randn(3, 512, dtype=torch.bfloat16)
    x[1, 7] = float("nan")
    ids = sharded_greedy_argmax(x, None)
    assert 0 <= int(ids[1]) < 512
    assert torch.equal(ids[[0, 2]].to(torch.int64), torch.argmax(x[[0, 2]], -1))


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _gloo_worker(rank, world, port, logits, out):
    import torch.distributed as dist

    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    try:
        shard = logits.shape[1] // world
        local = logits[:, rank * shard : (rank + 1) * shard].contiguous()
        out[rank] = sharded_greedy_argmax(local, dist.group.WORLD).to(torch.int64)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_sharded_argmax_over_gloo_ranks(world):
    """Real all-gather: every rank returns the full-vocab argmax."""
    logits = _tied_logits(15, 2048, torch.bfloat16, seed=world)
    shard = 2048 // world
    logits[3, 1] = logits[3, shard + 1] = logits[3].max() + 1
    ctx = mp.get_context("spawn")
    with ctx.Manager() as manager:
        out = manager.dict()
        mp.start_processes(
            _gloo_worker,
            args=(world, _free_port(), logits, out),
            nprocs=world,
            join=True,
            start_method="spawn",
        )
        results = [out[r] for r in range(world)]
    expected = torch.argmax(logits, dim=-1)
    for r in results:
        assert torch.equal(r, expected)
    assert int(expected[3]) == 1


# ---------------------------------------------------------------------------
# Mask build
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lnc", [1, 2])
@pytest.mark.parametrize("window,causal", [(2048, True), (None, False), (24, True)])
@pytest.mark.parametrize("seq_len", [0, 5, 404, 2047, 2100, 4000])
def test_mask_options_give_the_same_values(lnc, window, causal, seq_len):
    import vllm_neuron.functional.attention.attention_decode_mask as m

    s_prior, block_len, q_head, kv_heads, s_active = 4096, 32, 8, 2, 16
    pos = (torch.arange(s_active, dtype=torch.float32) + seq_len).view(1, -1)
    start = torch.clamp(pos - (window - 1), min=0.0) if window else None

    def build(**kw):
        return m.gen_attention_decode_mask(
            pos_ids=pos,
            bs=1,
            q_head=q_head,
            s_active=s_active,
            s_prior=s_prior,
            start_pos=start,
            block_len=block_len,
            kv_heads=kv_heads,
            is_causal=causal,
            use_kernel=False,
            **kw,
        )

    with mock.patch.object(m, "get_logical_nc_config", return_value=lnc):
        ref = build()
        fast = build(single_overlay=True)
        u8 = build(single_overlay=True, out_dtype=torch.uint8)
        u8_loop = build(out_dtype=torch.uint8)
    assert ref.dtype == torch.float32 and fast.dtype == torch.float32
    assert u8.dtype == torch.uint8
    assert torch.equal(fast, ref)
    assert torch.equal(u8.to(torch.float32), ref)
    assert torch.equal(u8_loop, u8)


# ---------------------------------------------------------------------------
# Whole draft step
# ---------------------------------------------------------------------------

BLOCK = 8
KV_BLOCK = 16
MAX_BLOCKS = 8
NUM_BLOCKS = 16
START_LAYER = 30
BLOCK_TABLE = [[3, 9, 1, 12, 5, 7, 2, 14]]


def _build(cfg, num_spec, greedy_sampler, seed=1234):
    from vllm_neuron.model.neuron_config import NeuronConfig, OnDeviceSamplingConfig
    from vllm_neuron.model.qwen3.dflash_model import DFlashQwen3ForCausalLM

    gen = torch.Generator().manual_seed(seed)
    cfg.neuron_config = NeuronConfig(
        on_device_sampling_config=(
            OnDeviceSamplingConfig(all_greedy=True) if greedy_sampler else None
        )
    )
    model = DFlashQwen3ForCausalLM(cfg, start_layer_idx=START_LAYER).eval()
    _load_into_neuron_draft(model, _random_weights(cfg, gen), cfg)
    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(
            torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.5
        )
        # Rounded to bf16 steps and scaled, so that some draft rows tie.
        head = torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.1
        model.lm_head.weight.copy_(head)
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


def _step(run, num_layers, positions, hidden, raw, cur=None):
    return run(
        target_positions=positions,
        target_hidden_states=hidden,
        last_token_indices=torch.tensor([positions.shape[0] - 1]),
        attn_metadata=_meta(num_layers),
        raw_sampled_token_ids=raw,
        prev_sampled_token_ids=None,
        prev_num_draft_tokens=None,
        req_indices_per_token=None,
        cur_num_draft_tokens=cur,
    )


def _set_flags(monkeypatch, on):
    for f in ALL_FLAGS:
        if on:
            monkeypatch.setenv(f, "1")
        else:
            monkeypatch.delenv(f, raising=False)


def _slot(pos):
    table = BLOCK_TABLE[0]
    return table[pos // KV_BLOCK], pos % KV_BLOCK


def _run_steps(monkeypatch, flags_on, layer_types, window, num_spec, compiled):
    """Prefill-shaped first proposal, then two verify-shaped proposals.

    The verify input of each step is the bonus token and the drafts of the
    previous step. Step 2 accepts two drafts, step 3 none, so the next block
    starts inside the previous block.
    """
    _set_flags(monkeypatch, flags_on)
    cfg = _tiny_cfg(layer_types, window)
    cfg.block_size = BLOCK
    model, kv = _build(cfg, num_spec, greedy_sampler=True)
    run = model
    if compiled:
        torch._dynamo.reset()
        run = torch.compile(model, backend="eager", fullgraph=True)
    n = len(layer_types)
    gen = torch.Generator().manual_seed(11)
    H2 = 2 * cfg.hidden_size
    outs = []

    ctx_len = 29
    out = _step(
        run,
        n,
        torch.arange(ctx_len),
        torch.randn(ctx_len, H2, generator=gen),
        torch.tensor([[17]], dtype=torch.int32),
    )
    outs.append(out)
    seq = ctx_len  # first block position
    ctx_end = ctx_len  # one past the last context position written
    for accepted in (2, 0):
        drafts = out[1][0].tolist()
        rows = num_spec + 1
        positions = torch.arange(seq, seq + rows)
        # Rejection output: the accepted drafts, then one target token.
        raw = drafts[:accepted] + [5]
        raw = raw + [-1] * (rows - len(raw))
        out = _step(
            run,
            n,
            positions,
            torch.randn(rows, H2, generator=gen),
            torch.tensor([raw], dtype=torch.int32),
            cur=torch.tensor([num_spec], dtype=torch.int32),
        )
        outs.append(out)
        ctx_end = seq + rows
        seq = seq + accepted + 1
    return outs, kv, seq, ctx_end


@_needs_tp
@pytest.mark.parametrize(
    "layer_types,window", [([SWA, SWA, FULL], 24), ([FULL] * 3, None)]
)
@pytest.mark.parametrize("num_spec", [BLOCK - 1, 3])
@pytest.mark.parametrize("compiled", [False, True])
def test_all_options_keep_the_drafts(
    monkeypatch, layer_types, window, num_spec, compiled
):
    ref, ref_kv, _, _ = _run_steps(
        monkeypatch, False, layer_types, window, num_spec, compiled
    )
    new, new_kv, last_seq, ctx_end = _run_steps(
        monkeypatch, True, layer_types, window, num_spec, compiled
    )
    for r, o in zip(ref, new):
        assert torch.equal(o[0], r[0])
        assert torch.equal(o[1], r[1])
        torch.testing.assert_close(o[2], r[2], atol=0, rtol=0)
    # Every position below the last block holds the same K/V. In the last
    # block, the default run overwrote the context K/V with the query-block
    # K/V, and the option kept the context K/V (zeros past the context). The
    # next step writes all these positions as context before it reads them,
    # so the next drafts do not change (checked above for steps 2 and 3).
    block_end = last_seq + num_spec + 1
    assert last_seq < ctx_end < block_end
    for name in ref_kv:
        for r_cache, o_cache in zip(ref_kv[name], new_kv[name]):
            for pos in range(last_seq):
                b, off = _slot(pos)
                assert torch.equal(o_cache[b, :, off], r_cache[b, :, off]), (
                    name,
                    pos,
                )
            for pos in range(last_seq, block_end):
                b, off = _slot(pos)
                assert torch.count_nonzero(r_cache[b, :, off]) > 0, (name, pos)
                assert not torch.equal(o_cache[b, :, off], r_cache[b, :, off]), (
                    name,
                    pos,
                    last_seq,
                    ctx_end,
                )
                written = torch.count_nonzero(o_cache[b, :, off]) > 0
                assert written == (pos < ctx_end), (name, pos)


@_needs_tp
def test_sharded_argmax_flag_uses_the_new_path(monkeypatch):
    import vllm_neuron.model.qwen3.dflash_model as dm

    cfg = _tiny_cfg([FULL] * 3, None)
    cfg.block_size = BLOCK
    logits = _tied_logits(7, cfg.vocab_size, torch.float32, seed=3)
    calls = []
    real = dm.sharded_greedy_argmax

    def spy(x, group):
        calls.append(group)
        return real(x, group)

    monkeypatch.setattr(dm, "sharded_greedy_argmax", spy)
    monkeypatch.delenv("VLLM_NEURON_DFLASH_SHARDED_ARGMAX", raising=False)
    default = _build(cfg, BLOCK - 1, greedy_sampler=True)[0]._sample_draft_tokens(
        logits
    )
    assert calls == []
    monkeypatch.setenv("VLLM_NEURON_DFLASH_SHARDED_ARGMAX", "1")
    new = _build(cfg, BLOCK - 1, greedy_sampler=True)[0]._sample_draft_tokens(logits)
    assert calls == [None]
    assert torch.equal(new, default)
    assert torch.equal(new.to(torch.int64), torch.argmax(logits, -1))
