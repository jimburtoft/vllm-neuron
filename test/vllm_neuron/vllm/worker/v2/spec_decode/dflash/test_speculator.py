# SPDX-License-Identifier: Apache-2.0
"""Unit tests of the V2 DFlash speculator."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm_neuron.vllm.worker.v2.spec_decode.dflash.speculator as speculator_module
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.vllm.worker.v2.spec_decode import init_speculator
from vllm_neuron.vllm.worker.v2.spec_decode.dflash.draft_inputs import (
    query_block_positions_and_slots,
)
from vllm_neuron.vllm.worker.v2.spec_decode.dflash.speculator import (
    NeuronDFlashSpeculator,
)


def _config(num_spec=9, max_num_seqs=4, block_size=10, num_target_layers=32):
    hf_config = SimpleNamespace(
        dflash_config={"block_size": block_size, "target_layer_ids": [1, 8, 15]},
        hidden_size=64,
    )
    return SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="dflash",
            num_speculative_tokens=num_spec,
            model="/draft",
            draft_model_config=SimpleNamespace(
                hf_config=hf_config, architecture="DFlashDraftModel"
            ),
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=num_target_layers)
        ),
        load_config=SimpleNamespace(download_dir=None),
        kv_transfer_config=None,
    )


def _speculator(**kwargs):
    config = _config(**kwargs)
    return NeuronDFlashSpeculator(
        config,
        torch.device("cpu"),
        config.speculative_config.num_speculative_tokens,
    )


def test_init_speculator_selects_dflash():
    speculator = init_speculator(_config(), torch.device("cpu"))
    assert isinstance(speculator, NeuronDFlashSpeculator)
    assert speculator.num_spec_tokens == 9
    assert speculator.kv_fill_only is False


def test_speculator_checks_the_checkpoint_width_and_verify_tokens():
    with pytest.raises(ValueError, match="block_size - 1 = 9"):
        _speculator(num_spec=4)
    # 26 rows of 10 tokens give 260 verify tokens in one step. That is allowed:
    # the distributed argmax uses torch.max above the NKI kernel limit.
    assert _speculator(max_num_seqs=26).num_spec_tokens == 9


def test_speculator_reads_the_input_of_each_checkpoint_layer():
    assert _speculator().aux_hidden_state_layers(target_model=None) == (2, 9, 16)


def test_speculator_names_draft_buckets_like_v1():
    assert _speculator().draft_bucket_name(40) == "dflash_block10"


def test_decode_window_holds_the_query_block_after_a_full_accept():
    speculator = _speculator()
    num_computed = 100
    # A row that accepts all K drafts emits K + 1 tokens.
    seq_lens = torch.tensor([num_computed + speculator.num_spec_tokens + 1])
    positions, _ = query_block_positions_and_slots(
        seq_lens,
        torch.tensor([True]),
        torch.ones((1, 64), dtype=torch.int64),
        block_size=16,
        block_len=speculator.block_len,
    )

    assert int(positions.max()) + 1 == (
        num_computed + speculator.decode_window_positions()
    )


class _FakeDraft(torch.nn.Module):
    """Record the construction and loading of a draft model."""

    instances: list = []

    def __init__(self, config, start_layer_idx, neuron_config):
        super().__init__()
        self.config = config
        self.start_layer_idx = start_layer_idx
        self.neuron_config = neuron_config
        self.loaded = None
        self.aliased = None
        self.weight = torch.nn.Parameter(torch.zeros(2))

    @classmethod
    def from_configs(cls, config, start_layer_idx, neuron_config):
        model = cls(config, start_layer_idx, neuron_config)
        cls.instances.append(model)
        return model

    def load_weights(self, path, device, cache_dir):
        self.loaded = (path, device)
        self.weight = torch.nn.Parameter(torch.zeros(2, device=device))

    def alias_target_head(self, target_model):
        self.aliased = target_model

    def get_kv_spec(self):
        return KVSpec(
            layers=[
                LayerSpec(
                    name=f"layers.{self.start_layer_idx + i}.self_attn",
                    num_kv_heads=1,
                    head_size=32,
                    dtype=torch.bfloat16,
                    sliding_window_size=None,
                    chunk_size=None,
                )
                for i in range(2)
            ]
        )


@pytest.fixture
def fake_registry(monkeypatch):
    import vllm_neuron.model.registry as registry

    _FakeDraft.instances.clear()
    monkeypatch.setattr(
        registry, "get_models", lambda: [("DFlashDraftModel", _FakeDraft)]
    )
    monkeypatch.setattr(speculator_module.envs, "VLLM_NEURON_CPU_COMPILE", False)


@pytest.mark.usefixtures("fake_registry")
def test_speculator_loads_the_draft_after_the_target_layers():
    speculator = _speculator()
    model = speculator.load(
        target_num_layers=32, target_hidden_size=128, target_hidden_pad_groups=1
    )

    assert model is speculator.model is _FakeDraft.instances[-1]
    assert model.start_layer_idx == 32
    assert model.neuron_config.on_device_sampling_config.all_greedy
    assert model.num_speculative_tokens == 9
    assert model.loaded == ("/draft", torch.device("cpu"))
    # The draft reads padded target states, so it takes the padded width.
    assert model.config.hidden_size == 128
    assert model.config.unpadded_hidden_size == 64
    assert speculator.layer_names == ["layers.32.self_attn", "layers.33.self_attn"]
    # The runner excludes the draft weight load from the initialization time.
    [(load_start, load_end)] = speculator._weight_load_intervals
    assert load_start <= load_end

    target = Mock()
    speculator.share_target_weights(target)
    assert model.aliased is target


@pytest.mark.usefixtures("fake_registry")
def test_speculator_rejects_unsupported_drafts():
    speculator = _speculator()
    with pytest.raises(NotImplementedError, match="deinterleaves"):
        speculator.load(32, 64, target_hidden_pad_groups=2)
    speculator.draft_model_config.architecture = "DFlash2DraftModel"
    with pytest.raises(ValueError, match="DFlash2DraftModel"):
        speculator.load(32, 64)
