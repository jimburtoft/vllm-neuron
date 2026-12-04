# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the SOV-Transcribe model package.

The checks use tiny random configs. They cover:

* the projector frame stacking against the HF reference math,
* the Whisper encoder math against the HF Whisper encoder,
* the weight-key mappings against the checkpoint key layout,
* the processor prompt layout (375 * W audio tokens between the begin and end
  tokens), and the encoder-cache write indices.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest test/vllm_neuron/model/sov_transcribe -v
"""

import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_neuron.model.sov_transcribe.audio_encoder import (
    SovTranscribeAudioTower,
    build_audio_weight_mappings,
    gelu,
    stack_frames,
)
from vllm_neuron.model.sov_transcribe.config import SovTranscribeAudioConfig
from vllm_neuron.model.sov_transcribe.model_bf16 import (
    compute_window_write_indices,
    pad_windows_to_dp,
    select_window_bucket,
)

pytestmark = [pytest.mark.fast]

# Optional: the index of the real checkpoint. The key-coverage test uses it when
# the file exists, and a synthetic key list of the same layout otherwise.
_CKPT_INDEX = os.environ.get("SOV_TRANSCRIBE_CKPT_INDEX")


def _tiny_audio_config(**kw) -> SovTranscribeAudioConfig:
    base = dict(
        d_model=16,
        encoder_layers=2,
        encoder_attention_heads=4,
        encoder_ffn_dim=32,
        num_mel_bins=8,
        max_source_positions=12,
        downsample_factor=4,
        text_hidden_size=24,
        torch_dtype=torch.float32,
    )
    base.update(kw)
    return SovTranscribeAudioConfig(**base)


def _hf_projector(frames, w1, w2, d_model, factor):
    """HF ``get_audio_features``: reshape over all windows, Linear, GELU, Linear."""
    x = frames.reshape(-1, d_model * factor)
    return F.linear(F.gelu(F.linear(x, w1)), w2)


def test_stack_frames_matches_hf_reshape():
    torch.manual_seed(42)
    w, t, d, k = 3, 12, 16, 4
    frames = torch.randn(w, t, d)
    ours = stack_frames(frames, k)
    assert ours.shape == (w, t // k, d * k)
    torch.testing.assert_close(ours.reshape(-1, d * k), frames.reshape(-1, d * k))
    # Frame j of window w, stacked slot s, is frames[w, 4 j + s].
    torch.testing.assert_close(ours[1, 2, d : 2 * d], frames[1, 9])


def test_projector_matches_hf_math(monkeypatch):
    torch.manual_seed(42)
    cfg = _tiny_audio_config()
    tower = SovTranscribeAudioTower(cfg)
    w1 = torch.randn(cfg.text_hidden_size, cfg.d_model * cfg.downsample_factor)
    w2 = torch.randn(cfg.text_hidden_size, cfg.text_hidden_size)
    tower.projector.linear_1.weight.data.copy_(w1)
    tower.projector.linear_2.weight.data.copy_(w2)
    frames = torch.randn(2, cfg.max_source_positions, cfg.d_model)
    ours = tower.projector(frames)
    ref = _hf_projector(frames, w1, w2, cfg.d_model, cfg.downsample_factor)
    assert ours.shape == (2, cfg.tokens_per_window, cfg.text_hidden_size)
    torch.testing.assert_close(ours.reshape(-1, cfg.text_hidden_size), ref)


def test_gelu_is_exact_erf():
    x = torch.linspace(-6, 6, 101)
    torch.testing.assert_close(gelu(x), F.gelu(x))


def _hf_whisper_encoder(cfg):
    transformers = pytest.importorskip("transformers")
    from transformers.models.whisper.modeling_whisper import WhisperEncoder

    hf_cfg = transformers.WhisperConfig(
        d_model=cfg.d_model,
        encoder_layers=cfg.encoder_layers,
        encoder_attention_heads=cfg.encoder_attention_heads,
        encoder_ffn_dim=cfg.encoder_ffn_dim,
        num_mel_bins=cfg.num_mel_bins,
        max_source_positions=cfg.max_source_positions,
    )
    hf_cfg._attn_implementation = "eager"
    torch.manual_seed(42)
    enc = WhisperEncoder(hf_cfg).eval()
    for p in enc.parameters():
        p.data.normal_(0, 0.2)
    return enc


@pytest.mark.parametrize("flash", [False, True])
def test_encoder_and_tower_match_hf(flash):
    """Load HF Whisper weights through the mappings and compare the outputs."""
    cfg = _tiny_audio_config()
    hf = _hf_whisper_encoder(cfg)
    tower = SovTranscribeAudioTower(cfg)
    for layer in tower.encoder.layers:
        layer.self_attn.flash = flash
    w1 = torch.randn(cfg.text_hidden_size, cfg.d_model * cfg.downsample_factor)
    w2 = torch.randn(cfg.text_hidden_size, cfg.text_hidden_size)
    ckpt = {f"model.audio_tower.{k}": v for k, v in hf.state_dict().items()}
    ckpt["model.embed_audio.linear_1.weight"] = w1
    ckpt["model.embed_audio.linear_2.weight"] = w2

    mappings = build_audio_weight_mappings(cfg.encoder_layers, prefix="")
    mappings = {k.lstrip("."): v for k, v in mappings.items()}
    sd = {ours: ckpt[key].float() for ours, key in mappings.items()}
    missing, unexpected = tower.load_state_dict(sd, strict=False)
    assert missing == [] and unexpected == []

    mel = torch.randn(2, cfg.num_mel_bins, cfg.mel_frames)
    with torch.no_grad():
        ref_frames = hf(mel).last_hidden_state
        ours_frames = tower.encoder(mel)
        torch.testing.assert_close(ours_frames, ref_frames, atol=1e-4, rtol=1e-4)

        # Full tower with a cache: window 0 -> block 2, window 1 is a pad
        # window -> scratch block 3.
        per = cfg.tokens_per_window
        cache = torch.zeros(4, per, cfg.text_hidden_size)
        idx = compute_window_write_indices([[2], None], per, per, 3)
        tower(mel, write_indices=idx, encoder_cache_buffer=cache)
        ref = _hf_projector(ref_frames, w1, w2, cfg.d_model, cfg.downsample_factor)
        torch.testing.assert_close(cache[2], ref[:per], atol=1e-4, rtol=1e-4)
        assert torch.all(cache[:2] == 0)


def _checkpoint_audio_keys(cfg_layers: int) -> set[str]:
    if _CKPT_INDEX and os.path.exists(_CKPT_INDEX):
        with open(_CKPT_INDEX) as f:
            keys = json.load(f)["weight_map"]
        return {
            k
            for k in keys
            if k.startswith(("model.audio_tower.", "model.embed_audio."))
        }
    # The HF Whisper encoder layout of the checkpoint (k_proj has no bias).
    keys = {"model.embed_audio.linear_1.weight", "model.embed_audio.linear_2.weight"}
    keys |= {
        f"model.audio_tower.{n}.{p}"
        for n in ("conv1", "conv2", "layer_norm")
        for p in ("weight", "bias")
    }
    keys.add("model.audio_tower.embed_positions.weight")
    for i in range(cfg_layers):
        lp = f"model.audio_tower.layers.{i}"
        keys |= {f"{lp}.self_attn.k_proj.weight"}
        for n in (
            "self_attn.q_proj",
            "self_attn.v_proj",
            "self_attn.out_proj",
            "fc1",
            "fc2",
            "self_attn_layer_norm",
            "final_layer_norm",
        ):
            keys |= {f"{lp}.{n}.weight", f"{lp}.{n}.bias"}
    return keys


def test_weight_mappings_cover_checkpoint_keys():
    layers = 32
    ckpt_keys = _checkpoint_audio_keys(layers)
    mappings = build_audio_weight_mappings(layers)
    mapped = set(mappings.values())
    assert mapped == ckpt_keys
    assert len(mapped) == len(mappings)  # one parameter per checkpoint key


def test_weight_mappings_name_tower_parameters():
    """Every mapped name is a parameter of the tower, and every parameter is mapped."""
    cfg = _tiny_audio_config()
    tower = SovTranscribeAudioTower(cfg)
    names = {f"audio_tower.{n}" for n, _ in tower.named_parameters()}
    assert names == set(build_audio_weight_mappings(cfg.encoder_layers))


def test_window_write_indices_and_buckets():
    idx = compute_window_write_indices([[5], [9], None], 375, 375, 11)
    assert idx.shape == (3 * 375,)
    assert idx[0] == 5 * 375 and idx[374] == 5 * 375 + 374
    assert idx[375] == 9 * 375
    assert torch.all(idx[750:] == torch.arange(375) + 11 * 375)
    # Block size 1: each window owns 375 single-row blocks.
    blocks = list(range(100, 475))
    idx = compute_window_write_indices([blocks], 375, 1, 7)
    assert idx.tolist() == blocks
    assert select_window_bucket(3, [1, 2, 4, 8, 20], 1) == 4
    assert select_window_bucket(21, [1, 2, 4, 8, 20], 1) == 20
    assert select_window_bucket(1, [1, 2, 4], 4) == 4
    assert pad_windows_to_dp(5, 4) == 8


# --------------------------------------------------------------------------- #
# Processor prompt layout
# --------------------------------------------------------------------------- #
class _FakeTokenizer:
    def get_vocab(self):
        return {"<|audio|>": 258881, "<|audio>": 256000, "<audio|>": 258883}


def test_prompt_replacement_layout():
    pytest.importorskip("vllm")
    from vllm.multimodal.processing import PromptUpdateDetails

    from vllm_neuron.model.sov_transcribe.processing import (
        SovereignAITranscribeMultiModalProcessor,
    )

    hf_config = SimpleNamespace(
        audio_config=SimpleNamespace(max_source_positions=1500), downsample_factor=4
    )
    info = SimpleNamespace(
        get_tokenizer=lambda: _FakeTokenizer(), get_hf_config=lambda: hf_config
    )
    proc = SovereignAITranscribeMultiModalProcessor.__new__(
        SovereignAITranscribeMultiModalProcessor
    )
    proc.info = info
    out_kwargs = SimpleNamespace(
        get_data=lambda: {"audio_num_windows": torch.tensor([2])}
    )
    (update,) = proc._get_prompt_updates(None, {}, out_kwargs)
    assert update.target == [258881]
    details = update.replacement(0)
    assert isinstance(details, PromptUpdateDetails)
    full = details.full
    assert full[0] == 256000 and full[-1] == 258883
    assert len(full) == 2 + 2 * 375
    assert full[1:-1] == [258881] * 750
    mask = details.is_embed(full)
    assert int(mask.sum()) == 750 and not mask[0] and not mask[-1]


def test_window_features_shape():
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("vllm")
    import numpy as np

    from vllm_neuron.model.sov_transcribe.processing import (
        _num_windows,
        _window_features,
    )

    fe = transformers.WhisperFeatureExtractor(feature_size=128)
    audio = np.zeros(int(16000 * 45), dtype=np.float32)  # 45 s -> 2 windows
    assert _num_windows(fe, audio.shape[0]) == 2
    feats = _window_features(fe, audio)
    assert tuple(feats.shape) == (2, 128, 3000)


# --------------------------------------------------------------------------- #
# Factory classmethods
# --------------------------------------------------------------------------- #
def test_factory_cache_layout_and_registry():
    pytest.importorskip("vllm")
    from vllm.model_executor.models.interfaces import (
        supports_multimodal,
        supports_transcription,
    )

    from vllm_neuron.model import registry
    from vllm_neuron.model.neuron_config import EncoderNeuronConfig
    from vllm_neuron.model.sov_transcribe import (
        SovereignAITranscribeForConditionalGeneration as Factory,
    )

    assert dict(registry.get_model_paths())[
        "SovereignAITranscribeForConditionalGeneration"
    ].endswith(":SovereignAITranscribeForConditionalGeneration")
    assert supports_multimodal(Factory) and supports_transcription(Factory)
    assert hasattr(Factory, "_processor_factory")
    hf = SimpleNamespace(
        audio_config=SimpleNamespace(max_source_positions=1500), downsample_factor=4
    )
    # The platform converts the audio graph list [[375, 1], [375, 4]] to
    # window-count buckets at block size 375 (_resolve_block_graph_shapes).
    from vllm_neuron.vllm.platform import NeuronPlatform

    enc_dict = {"encoder_graph_shapes": [[375, 1], [375, 4]]}
    NeuronPlatform._resolve_block_graph_shapes(enc_dict)
    enc = EncoderNeuronConfig.from_dict(enc_dict)
    assert enc.encoder_attention_block_size == 375
    assert enc.num_encoder_input_buckets == [1, 4]  # windows
    assert [s.bucket for s in enc.get_encoder_graph_shapes()] == [1, 4]
    Factory._validate_config(hf, None, enc)
    assert Factory.get_encoder_cache_block_size(hf, enc) == 375
    assert Factory.get_encoder_cache_blocks_needed(hf, enc, 7500) == 20
    with pytest.raises(ValueError):
        Factory.get_encoder_cache_block_size(
            hf,
            EncoderNeuronConfig(
                encoder_attention_block_size=375, encoder_cache_block_size=100
            ),
        )
    assert Factory.get_max_encoder_embed_budget(hf, enc) is None


def test_config_registration_and_tiny_config():
    pytest.importorskip("transformers")
    from transformers import AutoConfig

    from vllm_neuron.model.sov_transcribe.configuration import (
        MODEL_TYPE,
        SovereignAITranscribeConfig,
        register_config,
    )

    register_config()
    register_config()  # repeated calls do nothing
    cfg = AutoConfig.for_model(
        MODEL_TYPE,
        audio_config={"model_type": "whisper", "max_source_positions": 1500},
        text_config={"model_type": "gemma4_text", "hidden_size": 64},
        audio_token_id=258881,
    )
    assert isinstance(cfg, SovereignAITranscribeConfig)
    assert cfg.get_text_config().hidden_size == 64
    a = SovTranscribeAudioConfig.from_hf_config(cfg)
    assert a.tokens_per_window == 375 and a.text_hidden_size == 64


def test_dflash_target_hooks():
    """The composite model is a DFlash target with the draft's capture layers."""
    pytest.importorskip("vllm")
    from vllm.model_executor.models.interfaces import supports_eagle3

    from vllm_neuron.model.sov_transcribe.model_bf16 import (
        SovTranscribeForConditionalGeneration as Model,
    )
    from vllm_neuron.vllm.spec_decode.dflash import dflash_aux_hidden_state_layers

    assert supports_eagle3(Model)
    assert getattr(Model, "_async_spec_decoded", False)
    assert "forward" not in Model.__dict__  # the decorated Gemma4 forward is kept

    # The proposer maps the draft's HF ids to the same capture layers as the
    # model default: the input of layer i + 1 is the output of layer i.
    draft_cfg = SimpleNamespace(
        dflash_config={"target_layer_ids": list(Model.DFLASH_TARGET_LAYER_IDS)}
    )
    expected = (2, 7, 12, 18, 23, 28)
    assert dflash_aux_hidden_state_layers(draft_cfg, 30) == expected

    model = Model.__new__(Model)
    torch.nn.Module.__init__(model)
    backbone = torch.nn.Module()
    backbone.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(30)])
    backbone.aux_hidden_state_layers = []
    model.model = backbone
    assert model.get_eagle3_aux_hidden_state_layers() == expected
    model.set_aux_hidden_state_layers((3, 5))
    assert model.get_eagle3_aux_hidden_state_layers() == (3, 5)
    # A reduced decoder keeps the Gemma4 default.
    backbone.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(8)])
    backbone.aux_hidden_state_layers = []
    assert model.get_eagle3_aux_hidden_state_layers() == (2, 4, 5)
