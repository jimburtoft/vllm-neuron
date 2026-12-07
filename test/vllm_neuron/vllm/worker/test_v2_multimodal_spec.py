# SPDX-License-Identifier: Apache-2.0
"""Model Runner V2: speculative decoding with a multimodal target whose decode reads no
encoder output (Qwen3-ASR).

- the policy keeps other multimodal architectures + spec on V1 and lets Qwen3-ASR through;
- the spec verify adapter passes the encoder operands to the base adapter on prefill;
- the verify step refuses encoder / M-RoPE operands;
- Qwen3ASRConfig declares the hidden-state dtype the draft precompile reads.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.vllm import model_runner_v2_policy as pol


def _mm_cfg(arch, spec=True):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            runner_type="generate",
            enable_prompt_embeds=False,
            architecture=arch,
            hf_config=SimpleNamespace(architectures=[arch]),
        ),
        speculative_config=object() if spec else None,
        kv_transfer_config=None,
    )


def test_policy_allows_qwen3_asr_spec_on_v2():
    assert pol._v2_multimodal_unsupported_features(
        _mm_cfg("Qwen3ASRForConditionalGeneration")
    ) == []


@pytest.mark.parametrize(
    "arch", ["Qwen3VLForConditionalGeneration", "Qwen2_5_VLForConditionalGeneration"]
)
def test_policy_keeps_other_multimodal_spec_on_v1(arch):
    assert pol._v2_multimodal_unsupported_features(_mm_cfg(arch)) == [
        "multimodal model with speculative decoding"
    ]


def test_policy_qwen3_asr_without_spec_unchanged():
    assert pol._v2_multimodal_unsupported_features(
        _mm_cfg("Qwen3ASRForConditionalGeneration", spec=False)
    ) == []


def test_qwen3_asr_config_declares_torch_dtype():
    from vllm_neuron.model.qwen3_asr.config import Qwen3ASRConfig

    cfg = Qwen3ASRConfig(text_config=SimpleNamespace(torch_dtype=torch.bfloat16, hidden_size=2048))
    assert cfg.torch_dtype is torch.bfloat16 and cfg.hidden_size == 2048


def _verify_adapter():
    from vllm_neuron.vllm.worker.v2.spec_decode.verify_adapter import NeuronSpecVerifyAdapter

    a = object.__new__(NeuronSpecVerifyAdapter)
    torch.nn.Module.__init__(a)
    a._touch_kv_caches = lambda: None
    a._with_recurrent_pages = lambda md, *args: md
    return a


def _common():
    t = torch.zeros(1)
    return dict(
        positions=torch.zeros(4, dtype=torch.int32), attn_metadata={}, sampling_positions=t,
        row_to_slot=torch.zeros(1, dtype=torch.int64), input_valid_mask=t, slot_active_row=t,
        query_len_by_slot=t, prefill_len=t, token_store=t, num_computed_tokens=t, total_len=t,
        last_sampled_tokens=t, sampling_params=t, rank=t, next_token_by_slot=t,
    )


def test_prefill_passes_encoder_operands(monkeypatch):
    from vllm_neuron.vllm.worker import neuron_forward_adapter as nfa

    seen = {}

    def fake_forward(self, **kwargs):
        seen.update(kwargs)
        return ("ok",)

    monkeypatch.setattr(nfa.NeuronForwardAdapter, "forward", fake_forward)
    a = _verify_adapter()
    buf, smap = torch.ones(2, 3), torch.arange(4)
    out = a.forward(**_common(), linear_idx=torch.zeros(4, dtype=torch.int64),
                    encoder_embedding_buffer=buf, encoder_slot_mapping=smap)
    assert out == ("ok",)
    assert seen["encoder_embedding_buffer"] is buf and seen["encoder_slot_mapping"] is smap
    assert seen["rotary_position_ids"] is None


def test_verify_refuses_encoder_operands():
    a = _verify_adapter()
    with pytest.raises(ValueError, match="encoder or M-RoPE"):
        a.forward(**_common(), spec_num_draft=torch.zeros(1, dtype=torch.int32),
                  encoder_embedding_buffer=torch.ones(1))
