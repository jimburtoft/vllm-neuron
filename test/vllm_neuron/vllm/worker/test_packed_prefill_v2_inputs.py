# SPDX-License-Identifier: Apache-2.0
"""Packed prefill on Model Runner V2: step classification and input assembly.

A bare runner object carries only the attributes that ``_prepare_model_input``,
``_assemble_model_input`` and ``_build_step_attention_metadata`` read. The
checks: several whole prompts run as one packed prefill step with
``packed_prefill_rows`` request rows, each row samples the last token of its
prompt, the segment bounds reach the attention metadata of every group, warmup
builds the same packed shape, and a non-packed configuration keeps the one-row
prefill.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_neuron.vllm.core import packed_prefill as pp
from vllm_neuron.vllm.worker.neuron_model_runner_v2 import NeuronModelRunnerV2
from vllm_neuron.vllm.worker.neuron_request_state import NeuronRequestState

BLOCK = 32
MAX_MODEL_LEN = 1024
BUCKETS = [128, 256, 512, 1024]
ROWS = 8


def _runner(packed_rows=ROWS, limit=1024, align=0):
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheGroupSpec

    r = object.__new__(NeuronModelRunnerV2)
    device = torch.device("cpu")
    rs = NeuronRequestState(
        max_num_reqs=16,
        max_model_len=MAX_MODEL_LEN,
        vocab_size=100,
        device=device,
        block_sizes=[BLOCK],
    )
    spec = FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=64, dtype=torch.bfloat16
    )
    r.request_state = rs
    r.device = device
    r.max_num_reqs = 16
    r.max_model_len = MAX_MODEL_LEN
    r.block_sizes = [BLOCK]
    r.num_batched_tokens_buckets = list(BUCKETS)
    r.num_seqs_buckets = [1, 2, 4, 8, 16]
    r.neuron_config = SimpleNamespace(num_batched_tokens_buckets=list(BUCKETS))
    r.kv_segment_size = 0
    r.packed_prefill_rows = packed_rows
    r.packed_prefill_limit = limit if packed_rows > 1 else 0
    r._packed_align = align if packed_rows > 1 else 0
    r._kv_cache_config = SimpleNamespace(
        kv_cache_groups=[KVCacheGroupSpec(["layers.0.self_attn"], spec)]
    )
    r._swa_num_blocks = [None]
    r._swa_num_blocks_jf = [None]
    r._group_sliding_windows = [None]
    r._speculator = None
    r._jf_width = 0
    r._num_spec_tokens = 0
    r._dcp_size = 1
    r._cp_rank_value = 0
    r._segmented_kernel_block_sizes = ()
    r._stage_step = 0
    r._stage_depth = 2
    r._staged_operands = {}
    r._prompt_embeds = None
    r._rope_state = None
    r._encoder_runner = None
    r._enable_structured_outputs = False
    r._split_sampling = False
    r.lora_enabled = False
    r.vllm_config = SimpleNamespace(speculative_config=None, parallel_config=None)
    r._dp_sync_shape = lambda tokens, rows, narrow=False: (tokens, rows, narrow)
    return r


def _admit(runner, lens):
    rs = runner.request_state
    ids = []
    next_block = 1
    for i, n in enumerate(lens):
        nblk = -(-n // BLOCK) + 1
        blocks = list(range(next_block, next_block + nblk))
        next_block += nblk
        rid = f"r{i}"
        rs.add_request(rid, n, [7] * n, 0, 8, (blocks,))
        ids.append(rid)
    return ids


def _sched(ids, lens, padded):
    return SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id=r) for r in ids],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        total_num_scheduled_tokens=int(sum(lens)),
        num_scheduled_tokens=dict(zip(ids, lens)),
        num_scheduled_tokens_padded=dict(zip(ids, padded)),
    )


def test_packed_step_inputs():
    runner = _runner()
    lens = [13, 40, 70]
    ids = _admit(runner, lens)
    padded = pp.pack_padding(lens, BUCKETS)
    mi = runner._prepare_model_input(_sched(ids, lens, padded))

    assert mi.is_prefill and mi.num_active == 3
    assert mi.padded_num_tokens == 128
    assert mi.padded_num_reqs == ROWS and mi.padded_sample_rows == ROWS
    # Row r samples the last token of prompt r; unused rows repeat the last.
    assert mi.sampling_positions.tolist() == [12, 52, 122] + [122] * (ROWS - 3)
    assert mi.valid_rows == (True, True, True) + (False,) * (ROWS - 3)
    # Positions restart for every prompt.
    pos = mi.positions.tolist()
    assert pos[:13] == list(range(13)) and pos[13:53] == list(range(40))
    assert pos[53:123] == list(range(70))

    lo, hi = pp.segment_bounds(lens, 128)
    assert mi.packed_bound_min.tolist() == lo.tolist()
    assert mi.packed_bound_max.tolist() == hi.tolist()
    assert mi.packed_real_tokens.tolist() == [123]

    meta = runner._build_step_attention_metadata(mi)
    layer = meta["layers.0.self_attn"]
    assert layer["max_query_len"] == 128
    assert layer[pp.BOUND_MIN_KEY].tolist() == lo.tolist()
    assert layer[pp.BOUND_MAX_KEY].tolist() == hi.tolist()
    assert layer[pp.REAL_TOKENS_KEY].tolist() == [123]
    # The block table has one row per packed request row.
    assert mi.block_tables[0].shape[0] == ROWS


def test_aligned_packed_step_inputs():
    """VLLM_NEURON_PACKED_PREFILL_ALIGN=32: every prompt but the last starts at a block boundary."""
    runner = _runner(align=BLOCK)
    lens = [13, 40, 70]
    ids = _admit(runner, lens)
    padded = pp.pack_padding(lens, BUCKETS, align=BLOCK)
    assert padded == [32, 64, 160]
    # Aligned total 32 + 64 + 70 = 166 -> bucket 256 (back to back: 123 -> 128).
    mi = runner._prepare_model_input(_sched(ids, lens, padded))
    assert mi.padded_num_tokens == 256
    assert mi.sampling_positions.tolist()[:3] == [12, 32 + 39, 96 + 69]
    pos = mi.positions.tolist()
    assert pos[:13] == list(range(13)) and pos[13:32] == [0] * 19
    assert pos[32:72] == list(range(40)) and pos[72:96] == [0] * 24
    assert pos[96:166] == list(range(70))
    rs = runner.request_state
    slots = mi.slot_mapping.tolist()
    from vllm_neuron.vllm.worker.neuron_input_build import NULL_BLOCK_ID

    # Alignment padding writes the null block; each prompt's first token is the
    # first slot of its first block (block_size multiple).
    assert all(x == NULL_BLOCK_ID for x in slots[13:32] + slots[72:96] + slots[166:])
    for start, rid in zip([0, 32, 96], ids):
        first_block = int(rs.block_rows_snapshot(0)[rs.req_id_to_index[rid]][0])
        assert slots[start] == first_block * BLOCK
    lo, hi = pp.segment_bounds(lens, 256, padded=[32, 64, 70])
    assert mi.packed_bound_min.tolist() == lo.tolist()
    assert mi.packed_bound_max.tolist() == hi.tolist()
    meta = runner._build_step_attention_metadata(mi)
    assert meta["layers.0.self_attn"][pp.ROW_ALIGN_KEY] == BLOCK


def test_aligned_classification_uses_aligned_total():
    runner = _runner(limit=128, align=BLOCK)
    # 13 + 40 + 70 = 123 fits 128 back to back, but aligned 32 + 64 + 70 = 166 does not.
    assert not runner._is_packed_prefill_step(
        np.array([0, 0, 0]), np.array([13, 40, 70]), np.array([13, 40, 70])
    )
    assert runner._is_packed_prefill_step(
        np.array([0, 0]), np.array([13, 40]), np.array([13, 40])
    )


def test_one_prompt_uses_the_packed_graph():
    """A packed bucket keeps the packed graph with one prompt, so the shape is static."""
    runner = _runner()
    ids = _admit(runner, [100])
    mi = runner._prepare_model_input(_sched(ids, [100], pp.pack_padding([100], BUCKETS)))
    assert mi.padded_num_reqs == ROWS and mi.packed_bound_min is not None
    assert mi.valid_rows[0] and not any(mi.valid_rows[1:])


@pytest.mark.parametrize("bucket", BUCKETS)
def test_warmup_matches_serving_shape(bucket):
    runner = _runner(limit=512)
    mi = runner._build_prefill_synthetic_inputs(bucket, 0)
    if bucket <= 512:
        assert mi.padded_num_reqs == ROWS
        assert mi.packed_bound_min.shape == (bucket,)
        assert mi.packed_real_tokens.tolist() == [bucket]
        meta = runner._build_step_attention_metadata(mi)
        assert pp.BOUND_MIN_KEY in meta["layers.0.self_attn"]
    else:
        # Above the packed limit, the one-prompt graph as before.
        assert mi.padded_num_reqs == 1 and mi.packed_bound_min is None


def test_packing_off_keeps_one_prefill_row():
    runner = _runner(packed_rows=1)
    ids = _admit(runner, [13, 40])
    with pytest.raises(RuntimeError, match="exactly one active request row"):
        runner._prepare_model_input(_sched(ids, [13, 40], [13, 115]))
    runner2 = _runner(packed_rows=1)
    ids = _admit(runner2, [100])
    mi = runner2._prepare_model_input(_sched(ids, [100], [128]))
    assert mi.padded_num_reqs == 1 and mi.packed_bound_min is None
    meta = runner2._build_step_attention_metadata(mi)
    assert pp.BOUND_MIN_KEY not in meta["layers.0.self_attn"]


def test_over_limit_or_chunked_is_not_packed():
    runner = _runner(limit=256)
    assert not runner._is_packed_prefill_step(
        np.array([0, 0]), np.array([200, 100]), np.array([200, 100])
    )
    # A chunk (not the whole prompt) is never packed.
    assert not runner._is_packed_prefill_step(
        np.array([0]), np.array([64]), np.array([100])
    )
    assert runner._is_packed_prefill_step(
        np.array([0, 0]), np.array([100, 100]), np.array([100, 100])
    )


class _FakeBlocks:
    """The encoder-cache block store surface that the operand builders read."""

    def __init__(self, items, block_size=4, num_blocks=32):
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.buffer = torch.zeros(num_blocks, block_size, 8)
        self._items = items  # mm_hash -> (block_ids, tokens_per_block)

    def get_block_ids(self, mm_hash):
        return self._items.get(mm_hash, (None, None))[0]

    def get_tokens_per_block(self, mm_hash):
        return self._items.get(mm_hash, (None, None))[1]

    def check_num_tokens(self, mm_hash, expected):
        return None if sum(self._items[mm_hash][1]) == expected else "bad count"


def _feature(mm_hash, offset, length):
    return SimpleNamespace(
        identifier=mm_hash,
        mm_position=SimpleNamespace(offset=offset, length=length, is_embed=None),
    )


def test_packed_encoder_operands_follow_each_prompt():
    from vllm_neuron.vllm.worker.v2.mm.encoder_runner import NeuronEncoderRunner

    blocks = _FakeBlocks({"a": ([2, 3], [4, 2]), "b": ([5], [3])})
    cache = SimpleNamespace(
        blocks=blocks,
        mm_features={
            "r0": [_feature("a", 2, 6)],  # prompt of 10 tokens, audio at 2..8
            "r1": [],  # text-only prompt of 5 tokens
            "r2": [_feature("b", 1, 3)],  # prompt of 6 tokens, audio at 1..4
        },
    )
    runner = NeuronEncoderRunner(model=None, encoder_cache=cache)
    _, slots = runner.packed_prefill_operands(
        [("r0", 0, 10), ("r1", 0, 5), ("r2", 0, 6)], 32, torch.device("cpu")
    )
    text = blocks.num_blocks * blocks.block_size
    want = [text] * 32
    want[2:8] = [8, 9, 10, 11, 12, 13]  # item a: block 2 (4 rows) + block 3 (2 rows)
    want[15 + 1 : 15 + 4] = [20, 21, 22]  # item b after 10 + 5 tokens
    assert slots.tolist() == want

    # The single-row path is the same helper at offset 0.
    _, one = runner.prefill_operands("r0", 0, 10, 32, torch.device("cpu"))
    assert one.tolist()[:10] == want[:10] and set(one.tolist()[10:]) == {text}
