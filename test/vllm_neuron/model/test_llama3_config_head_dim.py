# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests: llama3 ``head_dim`` derivation and the load-time shape check.

A HuggingFace config without ``head_dim`` (Qwen2 / Qwen2.5 and others) must
derive ``hidden_size // num_attention_heads``. Before the fix ``LlamaConfig``
used its dataclass default (64), every per-rank shape stayed consistent and the
model emitted garbage. ``check_attention_shapes`` makes such a mismatch fail at
load instead.

Run:
    pytest test/vllm_neuron/model/test_llama3_config_head_dim.py -v
"""

from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file
from transformers import LlamaConfig as HFLlamaConfig

from vllm_neuron.model.llama3.config import LlamaConfig
from vllm_neuron.model.llama3.model import check_attention_shapes
from vllm_neuron.utils.checkpoints import SafetensorsCheckpoint

pytestmark = pytest.mark.fast

QWEN25_7B = {
    "architectures": ["Qwen2ForCausalLM"],
    "hidden_size": 3584,
    "intermediate_size": 18944,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "num_hidden_layers": 28,
    "vocab_size": 152064,
    "rope_theta": 1000000.0,
}


def test_missing_head_dim_is_derived_from_raw_dict():
    cfg = LlamaConfig.from_configs(dict(QWEN25_7B))
    assert cfg.head_dim == 3584 // 28 == 128


def test_null_head_dim_is_derived():
    cfg = LlamaConfig.from_configs({**QWEN25_7B, "head_dim": None})
    assert cfg.head_dim == 128


def test_missing_head_dim_is_derived_from_json_path(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(QWEN25_7B))
    assert LlamaConfig.from_configs(str(path)).head_dim == 128


def test_explicit_head_dim_is_kept():
    # Llama 3.1 8B / Mistral 7B v0.3 style: explicit and equal to hidden / heads.
    cfg = LlamaConfig.from_configs(
        {"hidden_size": 4096, "num_attention_heads": 32, "head_dim": 128}
    )
    assert cfg.head_dim == 128
    # Explicit and different from hidden / heads (e.g. Mistral-Nemo style): kept.
    cfg = LlamaConfig.from_configs(
        {"hidden_size": 5120, "num_attention_heads": 32, "head_dim": 128}
    )
    assert cfg.head_dim == 128


def test_pretrained_config_path():
    hf = HFLlamaConfig(hidden_size=3584, num_attention_heads=28, num_key_value_heads=4)
    cfg = LlamaConfig.from_configs(hf)
    assert cfg.head_dim == 128


def test_eagle3_nested_config_derives_from_layer_config():
    raw = {
        "architectures": ["Eagle3Speculator"],
        "draft_vocab_size": 32000,
        "transformer_layer_config": {"hidden_size": 4096, "num_attention_heads": 32},
    }
    assert LlamaConfig.from_configs(raw).head_dim == 128


def test_dataclass_defaults_unchanged():
    # The old fixed default (64) equals the derived default 2048 // 32.
    assert LlamaConfig().head_dim == 64


def _write_ckpt(tmp_path, q_rows, k_rows, hidden=64):
    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": torch.zeros(q_rows, hidden),
            "model.layers.0.self_attn.k_proj.weight": torch.zeros(k_rows, hidden),
        },
        str(tmp_path / "model.safetensors"),
    )
    return SafetensorsCheckpoint(str(tmp_path))


def test_shape_check_passes_on_match(tmp_path):
    cfg = LlamaConfig(hidden_size=64, num_attention_heads=4, num_key_value_heads=2)
    assert cfg.head_dim == 16
    ck = _write_ckpt(tmp_path, q_rows=64, k_rows=32)
    assert ck.get_tensor_shape("model.layers.0.self_attn.q_proj.weight") == [64, 64]
    assert ck.get_tensor_shape("missing.weight") is None
    check_attention_shapes(cfg, ck)


def test_shape_check_fails_on_wrong_head_dim(tmp_path):
    # The Qwen2 failure: checkpoint built with head_dim 16, config says 8.
    cfg = LlamaConfig(
        hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=8
    )
    ck = _write_ckpt(tmp_path, q_rows=64, k_rows=32)
    with pytest.raises(ValueError, match="head_dim=8"):
        check_attention_shapes(cfg, ck)


def test_shape_check_skips_missing_keys(tmp_path):
    save_file({"other.weight": torch.zeros(2, 2)}, str(tmp_path / "model.safetensors"))
    cfg = LlamaConfig(hidden_size=64, num_attention_heads=4, num_key_value_heads=2)
    check_attention_shapes(cfg, SafetensorsCheckpoint(str(tmp_path)))
