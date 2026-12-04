# SPDX-License-Identifier: Apache-2.0

import io

import numpy as np
import pytest
import soundfile as sf

audio_media = pytest.importorskip("vllm.multimodal.media.audio")
if not hasattr(audio_media, "load_audio_torchcodec"):
    pytest.skip("this vLLM has no torchcodec audio backend", allow_module_level=True)

from vllm_neuron.vllm.patches import torchcodec_probe_patch as patch_mod  # noqa: E402


def _wav() -> io.BytesIO:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(1600, dtype=np.float32), 16000, format="WAV")
    buf.seek(0)
    return buf


@pytest.fixture
def fresh(monkeypatch):
    """Install a counting torchcodec loader and re-arm the patch for one test."""
    calls = {"n": 0}

    def make(fail: bool):
        def fake_torchcodec(*args, **kwargs):
            calls["n"] += 1
            if fail:
                raise ImportError("torchcodec audio backend is unavailable")
            return np.zeros(1600, dtype=np.float32), 16000

        monkeypatch.setattr(audio_media, "load_audio_torchcodec", fake_torchcodec)
        monkeypatch.setattr(patch_mod, "_applied", False)
        patch_mod.apply_torchcodec_probe_patch()
        return calls

    return make


def test_unavailable_torchcodec_is_probed_once(fresh):
    calls = fresh(fail=True)
    for _ in range(3):
        y, sr = audio_media.load_audio(_wav(), sr=16000)
        assert sr == 16000 and y.shape == (1600,)
    assert calls["n"] == 1


def test_working_torchcodec_is_called_every_time(fresh):
    calls = fresh(fail=False)
    for _ in range(3):
        audio_media.load_audio(_wav(), sr=16000)
    assert calls["n"] == 3


def test_disabled_by_env(fresh, monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_TORCHCODEC_PROBE_ONCE", "0")
    calls = fresh(fail=True)
    for _ in range(2):
        audio_media.load_audio(_wav(), sr=16000)
    assert calls["n"] == 2


def test_second_apply_does_not_wrap_twice(fresh):
    calls = fresh(fail=True)
    wrapped = audio_media.load_audio_torchcodec
    patch_mod._applied = False
    patch_mod.apply_torchcodec_probe_patch()
    assert audio_media.load_audio_torchcodec is wrapped
    audio_media.load_audio(_wav(), sr=16000)
    audio_media.load_audio(_wav(), sr=16000)
    assert calls["n"] == 1
