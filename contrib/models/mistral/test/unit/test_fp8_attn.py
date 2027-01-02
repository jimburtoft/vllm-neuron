# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the opt-in FP8 attention projections (``src/fp8_attn.py``).

    pip install -e contrib/models/mistral
    VLLM_NEURON_CPU_MODE=1 pytest contrib/models/mistral/test/unit/test_fp8_attn.py -v
"""

import json

import pytest
import torch

pytest.importorskip("vllm")

from mistral_neuron import fp8_attn  # noqa: E402


def test_switch_default_off(monkeypatch):
    monkeypatch.delenv("MISTRAL_FP8_ATTN", raising=False)
    assert not fp8_attn.fp8_attn()
    monkeypatch.setenv("MISTRAL_FP8_ATTN", "1")
    assert fp8_attn.fp8_attn()


def test_fused_qkv_per_part_scales():
    from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

    torch.manual_seed(0)
    q_size, kv_size = 64, 16
    w = torch.randn(128, q_size + 2 * kv_size) * 0.02
    w[:, q_size : q_size + kv_size] *= 4  # K much larger than Q and V
    q, scale = fp8_attn.quantize_fused_qkv(w, q_size, kv_size)
    assert q.dtype == torch.float8_e4m3fn and q.shape == w.shape
    assert scale.shape == (128, 3) and torch.equal(scale[0], scale[127])
    parts = torch.split(w, [q_size, kv_size, kv_size], dim=1)
    for i, p in enumerate(parts):
        assert torch.isclose(scale[0, i], p.abs().amax() / FP8_CLAMP_MAX)
    deq = torch.cat(
        [p.float() * scale[0, i] for i, p in enumerate(torch.split(q, [q_size, kv_size, kv_size], 1))], 1
    )
    assert (deq - w).norm() / w.norm() < 0.05


def test_input_scales_from_calibration(tmp_path, monkeypatch):
    from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

    f = tmp_path / "calib.json"
    f.write_text(json.dumps({"qkv_in_amax": [10.0, 20.0], "o_in_amax": [1.0, 2.0]}))
    monkeypatch.setenv("MISTRAL_FP8_ATTN_CALIB", str(f))
    fp8_attn._calibration.cache_clear()
    qkv, o = fp8_attn.input_scales(1)
    assert qkv == pytest.approx(fp8_attn.INPUT_HEADROOM * 20.0 / FP8_CLAMP_MAX)
    assert o == pytest.approx(fp8_attn.INPUT_HEADROOM * 2.0 / FP8_CLAMP_MAX)
    with pytest.raises(ValueError):
        fp8_attn.input_scales(2)
    fp8_attn._calibration.cache_clear()


def test_missing_calibration_raises(monkeypatch):
    monkeypatch.delenv("MISTRAL_FP8_ATTN_CALIB", raising=False)
    fp8_attn._calibration.cache_clear()
    with pytest.raises(ValueError):
        fp8_attn.input_scales(0)
    fp8_attn._calibration.cache_clear()
