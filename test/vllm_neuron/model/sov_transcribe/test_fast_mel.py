# SPDX-License-Identifier: Apache-2.0
"""The truncated log-mel of SOV-Transcribe equals the Whisper feature extractor."""

import numpy as np
import pytest
import torch
from transformers import WhisperFeatureExtractor

from vllm_neuron.model.sov_transcribe.processing import (
    _fast_log_mel,
    _fast_mel_supported,
    _num_windows,
)

pytestmark = [pytest.mark.fast]


@pytest.fixture(scope="module")
def fe():
    return WhisperFeatureExtractor(
        feature_size=128, sampling_rate=16000, hop_length=160, chunk_length=30, n_fft=400
    )


@pytest.mark.parametrize("seconds", [0.0625, 1.07, 9.67, 29.99, 30.0, 30.01, 61.3])
def test_fast_log_mel_equals_feature_extractor(fe, seconds):
    rng = np.random.default_rng(0)
    audio = (rng.standard_normal(int(seconds * 16000)) * 0.1).astype(np.float32)
    count = _num_windows(fe, audio.shape[0])
    ref = fe(
        [audio],
        sampling_rate=16000,
        padding="max_length",
        max_length=count * fe.n_samples,
        truncation=False,
        return_tensors="pt",
    )["input_features"][0]
    assert _fast_mel_supported(fe)
    out = _fast_log_mel(fe, audio, count)
    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, atol=1e-6, rtol=0)
