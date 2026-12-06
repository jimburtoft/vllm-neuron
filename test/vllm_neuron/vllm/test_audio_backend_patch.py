# SPDX-License-Identifier: Apache-2.0
"""audio_backend_patch: no per-request torchcodec attempt when its core cannot load."""

import io
import types

import numpy as np
import pytest

from vllm_neuron.vllm.patches import audio_backend_patch as abp


@pytest.fixture
def audio_mod(monkeypatch):
    from vllm.multimodal.media import audio as audio_mod

    monkeypatch.setattr(abp, "_applied", False)
    sentinel = object()
    monkeypatch.setattr(audio_mod, "AudioDecoder", sentinel, raising=False)
    monkeypatch.setattr(audio_mod, "_torchcodec_import_exc", None, raising=False)
    return audio_mod, sentinel


def test_disables_torchcodec_when_core_missing(monkeypatch, audio_mod):
    mod, _ = audio_mod
    monkeypatch.setattr(abp, "_torchcodec_core_loads", lambda: (False, "RuntimeError: no ffmpeg"))
    abp.apply_audio_backend_patch()
    assert mod.AudioDecoder is None
    assert isinstance(mod._torchcodec_import_exc, ImportError)
    with pytest.raises(ImportError):
        mod.load_audio_torchcodec(io.BytesIO(b"x"), sr=16000)


def test_keeps_torchcodec_when_core_loads(monkeypatch, audio_mod):
    mod, sentinel = audio_mod
    monkeypatch.setattr(abp, "_torchcodec_core_loads", lambda: (True, ""))
    abp.apply_audio_backend_patch()
    assert mod.AudioDecoder is sentinel


def test_env_off(monkeypatch, audio_mod):
    mod, sentinel = audio_mod
    monkeypatch.setenv("VLLM_NEURON_AUDIO_TORCHCODEC_PROBE", "0")
    monkeypatch.setattr(abp, "_torchcodec_core_loads", lambda: (False, "x"))
    abp.apply_audio_backend_patch()
    assert mod.AudioDecoder is sentinel


def test_auto_decodes_wav_with_soundfile_after_patch(monkeypatch, audio_mod):
    sf = pytest.importorskip("soundfile")
    mod, _ = audio_mod
    monkeypatch.setattr(abp, "_torchcodec_core_loads", lambda: (False, "x"))
    abp.apply_audio_backend_patch()
    buf = io.BytesIO()
    sf.write(buf, np.zeros(16000, dtype=np.float32), 16000, format="WAV")
    buf.seek(0)
    y, sr = mod.load_audio(buf, sr=16000)
    assert sr == 16000 and y.shape == (16000,)


def test_probe_reads_ffmpeg_flag(monkeypatch):
    fake_ops = types.SimpleNamespace(_FFMPEG_AVAILABLE=False)

    def _raise():
        raise RuntimeError("Could not load libtorchcodec.\\nmore")

    fake_ops.load_core_libraries = _raise
    import sys

    monkeypatch.setitem(sys.modules, "torchcodec._core.ops", fake_ops)
    monkeypatch.setitem(sys.modules, "torchcodec._core", types.SimpleNamespace(ops=fake_ops))
    monkeypatch.setitem(sys.modules, "torchcodec", types.SimpleNamespace(_core=types.SimpleNamespace(ops=fake_ops)))
    ok, reason = abp._torchcodec_core_loads()
    assert not ok and reason.startswith("RuntimeError: Could not load libtorchcodec")


def test_fallback_warning_logged_once(monkeypatch, audio_mod):
    import logging

    mod, _ = audio_mod
    monkeypatch.setattr(abp, "_torchcodec_core_loads", lambda: (False, "x"))
    before = list(mod.logger.filters)
    abp.apply_audio_backend_patch()
    added = [f for f in mod.logger.filters if f not in before]
    assert len(added) == 1
    f = added[0]
    rec = lambda m: logging.LogRecord("a", logging.WARNING, "", 0, m, (), None)
    assert f.filter(rec("torchcodec unavailable (%r); falling back"))
    assert not f.filter(rec("torchcodec unavailable (%r); falling back"))
    assert f.filter(rec("something else"))
    for x in added:
        mod.logger.removeFilter(x)
