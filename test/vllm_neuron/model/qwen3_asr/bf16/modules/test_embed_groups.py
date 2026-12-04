# SPDX-License-Identifier: Apache-2.0
"""embed_multimodal splits a packed step's clips into encoder calls that fit the largest bucket."""

from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.model.qwen3_asr.model_bf16 import Qwen3ASRForConditionalGeneration as M

pytestmark = [pytest.mark.fast]


def _fake(buckets):
    m = M.__new__(M)
    torch.nn.Module.__init__(m)
    anc = SimpleNamespace(num_encoder_input_buckets=buckets, encoder_attention_block_size=128)
    m.config = SimpleNamespace(audio_config=SimpleNamespace(
        neuron_config=anc, window_tokens=104, n_window=50, n_window_infer=800))
    calls = []

    def group(feats, lens, mask, cache, hashes, **kw):
        calls.append((feats.shape[1], lens.tolist() if lens is not None else None, list(hashes)))
    m._embed_multimodal_group = group
    return m, calls


def test_one_call_when_blocks_fit():
    m, calls = _fake([1, 2, 4])
    lens = [200, 200, 200]  # 2 s clips, 1 block each
    feats = torch.zeros(128, sum(lens))
    m.embed_multimodal(feats, torch.tensor(lens), None, None, ["a", "b", "c"])
    assert calls == [(600, [200, 200, 200], ["a", "b", "c"])]


def test_split_into_bucket_sized_groups_in_order():
    m, calls = _fake([1, 2, 4])
    lens = [200] * 9  # 9 blocks, largest bucket 4
    feats = torch.arange(sum(lens), dtype=torch.float32).repeat(128, 1)
    m.embed_multimodal(feats, torch.tensor(lens), None, None, [f"h{i}" for i in range(9)])
    assert [c[2] for c in calls] == [["h0", "h1", "h2", "h3"], ["h4", "h5", "h6", "h7"], ["h8"]]
    assert [c[0] for c in calls] == [800, 800, 200]


def test_long_clip_starts_its_own_group():
    m, calls = _fake([1, 2, 4])
    lens = [200, 3000, 200]  # 1, 4, 1 blocks
    feats = torch.zeros(128, sum(lens))
    m.embed_multimodal(feats, torch.tensor(lens), None, None, ["a", "b", "c"])
    assert [c[2] for c in calls] == [["a"], ["b"], ["c"]]
