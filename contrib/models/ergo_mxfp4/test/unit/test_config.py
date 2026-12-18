# SPDX-License-Identifier: Apache-2.0
"""Registration and config tests (CPU, no download)."""
import json
import os
import tomllib
from pathlib import Path

os.environ.setdefault("VLLM_NEURON_CPU_MODE", "1")

FOLDER = Path(__file__).resolve().parents[2]


def test_entry_point_and_packages():
    pp = tomllib.loads((FOLDER / "pyproject.toml").read_text())
    ep = pp["project"]["entry-points"]["vllm.general_plugins"]
    assert ep == {"ergo_mxfp4_neuron": "ergo_mxfp4_neuron.plugin:register"}
    assert set(pp["tool"]["setuptools"]["packages"]) == {
        "ergo_mxfp4_neuron", "ergo_mxfp4_neuron.kernels", "ergo_mxfp4_neuron.gemma3_base"}


def test_plugin_registers_both_names(monkeypatch):
    monkeypatch.setenv("ERGO_MXFP4_REGISTER_DEFAULT", "1")
    from vllm import ModelRegistry

    from ergo_mxfp4_neuron import plugin

    plugin.register()
    archs = ModelRegistry.get_supported_archs()
    assert "ErgoMxfp4ForCausalLM" in archs and "ErgoForCausalLM" in archs


def test_hf_config_parse(tiny_checkpoint):
    from transformers import AutoConfig

    from ergo_mxfp4_neuron.hf_config import apply_ergo_config_patch

    apply_ergo_config_patch()
    cfg = AutoConfig.from_pretrained(tiny_checkpoint)
    raw = json.load(open(os.path.join(tiny_checkpoint, "config.json")))
    assert cfg.model_type == "ergo"
    assert cfg.num_experts == raw["num_experts"] and cfg.num_experts_per_tok == raw["num_experts_per_tok"]
    assert list(cfg.layer_types) == raw["layer_types"]
    assert cfg.sliding_window == raw["sliding_window"]


def test_model_config_parse(tiny_checkpoint):
    from transformers import AutoConfig

    from ergo_mxfp4_neuron.config import ErgoConfig
    from ergo_mxfp4_neuron.hf_config import apply_ergo_config_patch

    apply_ergo_config_patch()
    hf = AutoConfig.from_pretrained(tiny_checkpoint)
    c = ErgoConfig.from_configs(hf, None) if hasattr(ErgoConfig, "from_configs") else ErgoConfig(hf)
    assert c.num_experts == 8


def test_release_config_with_mxfp4_quantization_config(tiny_checkpoint, tmp_path):
    """The unmodified release config.json (quantization_config quant_method mxfp4) builds a vLLM ModelConfig with
    no vLLM quantization method and the MX expert path enabled."""
    import shutil

    d = tmp_path / "release_cfg"
    shutil.copytree(tiny_checkpoint, d)
    c = json.load(open(d / "config.json"))
    c.pop("ergo_experts_mxfp4", None)
    c["quantization_config"] = {"quant_method": "mxfp4"}
    json.dump(c, open(d / "config.json", "w"))
    from vllm.engine.arg_utils import EngineArgs

    mc = EngineArgs(model=str(d), skip_tokenizer_init=True).create_model_config()
    assert mc.quantization is None
    assert getattr(mc.hf_config, "ergo_experts_mxfp4", False)
    assert mc.architectures == ["ErgoForCausalLM"]


def test_swa_lnc_rounding(monkeypatch):
    """Ergo's 512-token window at block 32 and LNC 2 rounds to 768 tokens (24 blocks), not 640."""
    from vllm_neuron.vllm.worker import neuron_model_runner as nmr

    from ergo_mxfp4_neuron import swa_lnc_rounding

    monkeypatch.setattr("vllm_neuron.utils.hardware_config.get_logical_nc_config", lambda: 2)
    monkeypatch.setattr(nmr, "get_logical_nc_config", lambda: 2, raising=False)
    swa_lnc_rounding.apply()

    class R:
        max_model_len = 4096
        _dcp_size = 1

    f = nmr.NeuronModelRunner._compute_swa_num_blocks
    assert getattr(f, "_ergo_lnc_rounding", False)
    for bs in (1, 4, 8, 64):
        n = f(R(), 512, 32, bs)
        assert n * 32 % 256 == 0 and n * 32 >= 512 + 32, (bs, n)
