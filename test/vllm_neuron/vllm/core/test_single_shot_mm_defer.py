# SPDX-License-Identifier: Apache-2.0
"""Single-shot prefill: a multimodal prompt is deferred whole, never split."""

import types

import pytest

from vllm_neuron.vllm.core.scheduler import NeuronScheduler


def _req(prompt):
    return types.SimpleNamespace(request_id="r0", num_prompt_tokens=prompt)


@pytest.mark.parametrize(
    "computed, new, scheduled, deferred",
    [
        (0, 1000, 3, True),  # encoder cannot take the item: only 3 text tokens fit
        (0, 1000, 1000, False),  # whole prompt fits
        (0, 1000, 0, False),  # nothing scheduled anyway
        (0, 500, 200, False),  # caller asked for a partial prompt (token budget)
    ],
)
def test_defer_split_single_shot_prompt(computed, new, scheduled, deferred):
    result = ([0], scheduled, 7, [], [])
    out = NeuronScheduler._defer_split_single_shot_prompt(
        None, _req(1000), computed, new, 11, result
    )
    if deferred:
        assert out == ([], 0, 11, [], [])
    else:
        assert out is result


def test_single_shot_follows_segmented_prefill_choice():
    def cfg(neuron_config, mnbt, mml, dtype="auto", encoder_only=False):
        return types.SimpleNamespace(
            additional_config={"neuron_config": neuron_config},
            scheduler_config=types.SimpleNamespace(max_num_batched_tokens=mnbt),
            model_config=types.SimpleNamespace(
                max_model_len=mml,
                multimodal_config=types.SimpleNamespace(mm_encoder_only=encoder_only),
            ),
            cache_config=types.SimpleNamespace(cache_dtype=dtype),
        )

    f = NeuronScheduler._is_single_shot_prefill
    assert f(cfg({}, 8192, 8192)) is True
    assert f(cfg({}, 8192, 49152)) is False
    assert f(cfg({}, 8192, 49152, "fp8_e4m3")) is True
    assert f(cfg({"kv_segment_size_buckets": [512]}, 8192, 8192)) is False
    assert f(cfg({}, 8192, 8192, encoder_only=True)) is False
