# SPDX-License-Identifier: Apache-2.0
"""General DFlash draft features: attention bias, scaled RoPE, padded target
hidden size, partial verify width, and checkpoint loading of these drafts.

The reference is the Hugging Face DFlash draft math (z-lab ``dflash.py``):
q/k/v/o projections with optional bias, per-head q/k RMSNorm before RoPE, RoPE
from ``rope_parameters`` (``ROPE_INIT_FUNCTIONS``, scaled by
``attention_factor``), context K/V from ``hidden_norm(fc(target_hidden))``, a
non-causal block over context + block keys.

The padded tests build the Neuron draft at a hidden size larger than the
checkpoint, as a draft of GPT-OSS (2880 -> 3072) is built, feed it zero-padded
target features, and compare with the unpadded reference.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest test/vllm_neuron/vllm/spec_decode/test_dflash_general.py
"""

import json
import os

import pytest
import torch
import torch.nn.functional as F

from vllm_neuron.model.qwen3.config import DFlashConfig

from test.vllm_neuron.vllm.spec_decode.test_dflash_layer_attention import (  # noqa: F401  (fixture)
    _rms,
    _rot,
    single_rank_tp,
)

pytestmark = [pytest.mark.fast]

YARN = {
    "rope_type": "yarn",
    "factor": 32.0,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "original_max_position_embeddings": 64,
    "truncate": False,
}


def _cfg(bias=False, rope_scaling=None, block_size=4, hidden=64):
    return DFlashConfig(
        vocab_size=256,
        hidden_size=hidden,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rope_theta=150000.0,
        rope_scaling=rope_scaling,
        max_position_embeddings=4096,
        attention_bias=bias,
        torch_dtype=torch.float32,
        block_size=block_size,
        mask_token_id=3,
        target_layer_ids=[0, 1],
    )


def _hf_rope(cfg, pos):
    """cos/sin of the HF reference (transformers ROPE_INIT_FUNCTIONS)."""
    from transformers import Qwen3Config
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

    rp = {"rope_theta": cfg.rope_theta, **(cfg.rope_scaling or {"rope_type": "default"})}
    hf = Qwen3Config(
        head_dim=cfg.head_dim,
        hidden_size=cfg.hidden_size,
        num_attention_heads=cfg.num_attention_heads,
        max_position_embeddings=cfg.max_position_embeddings,
        rope_parameters=rp,
    )
    if rp["rope_type"] == "default":
        hd = cfg.head_dim
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2).float() / hd))
        af = 1.0
    else:
        inv, af = ROPE_INIT_FUNCTIONS[rp["rope_type"]](hf, "cpu")
    emb = torch.cat([pos[:, None] * inv.float()] * 2, dim=-1)
    return emb.cos() * af, emb.sin() * af


def _ref_block(w, cfg, noise, ctx, masked=False):
    eps = cfg.rms_norm_eps
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    C, S = ctx.shape[0], noise.shape[0]
    ctx_h = _rms(F.linear(ctx, w["fc.weight"]), w["hidden_norm.weight"], eps)
    cos, sin = _hf_rope(cfg, torch.arange(C + S, dtype=torch.float32))
    b = lambda k: w.get(k)  # noqa: E731
    h = noise
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        res = h
        x = _rms(h, w[p + "input_layernorm.weight"], eps)
        kvx = torch.cat([ctx_h, x], dim=0)
        q = F.linear(x, w[p + "self_attn.q_proj.weight"], b(p + "self_attn.q_proj.bias"))
        k = F.linear(kvx, w[p + "self_attn.k_proj.weight"], b(p + "self_attn.k_proj.bias"))
        v = F.linear(kvx, w[p + "self_attn.v_proj.weight"], b(p + "self_attn.v_proj.bias"))
        q = _rms(q.view(S, nh, hd), w[p + "self_attn.q_norm.weight"], eps)
        k = _rms(k.view(C + S, nkv, hd), w[p + "self_attn.k_norm.weight"], eps)
        v = v.view(C + S, nkv, hd)
        q = q * cos[-S:, None] + _rot(q) * sin[-S:, None]
        k = k * cos[:, None] + _rot(k) * sin[:, None]
        k = k.repeat_interleave(nh // nkv, dim=1)
        v = v.repeat_interleave(nh // nkv, dim=1)
        scores = torch.einsum("shd,thd->hst", q, k).float() * hd**-0.5
        if masked:
            window, causal = cfg.layer_attention(i)
            pos = torch.arange(C + S, dtype=torch.float32)
            qpos, kpos = pos[C:][:, None], pos[None, :]
            allowed = torch.ones(S, C + S, dtype=torch.bool)
            if causal:
                allowed &= kpos <= qpos
            if window is not None:
                allowed &= kpos > qpos - window
            scores = scores.masked_fill(~allowed, float("-inf"))
        probs = scores.softmax(-1)
        o = torch.einsum("hst,thd->shd", probs, v).reshape(S, nh * hd)
        h = res + F.linear(o, w[p + "self_attn.o_proj.weight"], b(p + "self_attn.o_proj.bias"))
        res = h
        x = _rms(h, w[p + "post_attention_layernorm.weight"], eps)
        g = F.linear(x, w[p + "mlp.gate_proj.weight"])
        u = F.linear(x, w[p + "mlp.up_proj.weight"])
        h = res + F.linear(F.silu(g) * u, w[p + "mlp.down_proj.weight"])
    return _rms(h, w["norm.weight"], eps)


def _ref_block_attn(w, cfg, noise, ctx):
    """The reference block with each layer's sliding window / causal mask."""
    return _ref_block(w, cfg, noise, ctx, masked=True)


def _weights(cfg, gen, H):
    I = cfg.intermediate_size
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    n = len(cfg.target_layer_ids)

    def r(*shape, s=0.1):
        return torch.randn(*shape, generator=gen) * s

    w = {"fc.weight": r(H, n * H), "hidden_norm.weight": 1 + r(H), "norm.weight": 1 + r(H)}
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        w[p + "self_attn.q_proj.weight"] = r(nh * hd, H)
        w[p + "self_attn.k_proj.weight"] = r(nkv * hd, H)
        w[p + "self_attn.v_proj.weight"] = r(nkv * hd, H)
        w[p + "self_attn.o_proj.weight"] = r(H, nh * hd)
        if cfg.attention_bias:
            w[p + "self_attn.q_proj.bias"] = r(nh * hd, s=0.5)
            w[p + "self_attn.k_proj.bias"] = r(nkv * hd, s=0.5)
            w[p + "self_attn.v_proj.bias"] = r(nkv * hd, s=0.5)
            w[p + "self_attn.o_proj.bias"] = r(H, s=0.5)
        w[p + "self_attn.q_norm.weight"] = 1 + r(hd)
        w[p + "self_attn.k_norm.weight"] = 1 + r(hd)
        w[p + "mlp.gate_proj.weight"] = r(I, H)
        w[p + "mlp.up_proj.weight"] = r(I, H)
        w[p + "mlp.down_proj.weight"] = r(H, I)
        w[p + "input_layernorm.weight"] = 1 + r(H)
        w[p + "post_attention_layernorm.weight"] = 1 + r(H)
    return w


def _save_checkpoint(path, w, cfg_json):
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    save_file({k: v.contiguous() for k, v in w.items()}, os.path.join(path, "model.safetensors"))
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(cfg_json, f)


def _run(model, cfg, ctx, bonus, ctx_len, padded_hidden=None):
    kv_block, max_blocks, num_blocks = 16, 8, 16
    kv = {}
    for spec in model.get_kv_spec().layers:
        shape = (num_blocks, spec.num_kv_heads, kv_block, spec.head_size)
        kv[spec.name] = [torch.zeros(shape), torch.zeros(shape)]
    model.bind_kv_cache(kv)
    block_table = torch.tensor([[3, 9, 1, 12, 5, 7, 0, 14]], dtype=torch.int32)
    per_layer = {
        "slot_mapping": None,
        "block_size": kv_block,
        "block_table_tensor": block_table,
        "max_blocks_per_seq": max_blocks,
    }
    meta = {
        f"layers.{layer.self_attn.layer_idx}.self_attn": dict(per_layer)
        for layer in model.model.layers
    }
    model._return_logits = True
    return model(
        target_positions=torch.arange(ctx_len),
        target_hidden_states=ctx,
        last_token_indices=torch.tensor([ctx_len - 1]),
        attn_metadata=meta,
        raw_sampled_token_ids=torch.tensor([[bonus]], dtype=torch.int32),
        prev_sampled_token_ids=None,
        prev_num_draft_tokens=None,
        req_indices_per_token=None,
        cur_num_draft_tokens=None,
    )


def _pad_features(x, n, H, Hp):
    """Zero-pad each of the n target features of x [C, n*H] to Hp (tail pad)."""
    parts = torch.split(x, H, dim=1)
    return torch.cat([F.pad(p, (0, Hp - H)) for p in parts], dim=1)


@pytest.mark.parametrize(
    "bias,rope,padded,k,groups",
    [
        (False, None, False, 3, 1),  # the earlier DFlash drafts
        (True, None, False, 3, 1),  # attention bias
        (False, YARN, False, 3, 1),  # YaRN RoPE
        (True, YARN, True, 3, 1),  # the gpt-oss DFlash layout: bias + YaRN + padded target
        (True, YARN, True, 2, 1),  # ... verifying 2 of the 3 drafts
        (True, YARN, True, 3, 4),  # ... deinterleaved padded target (MXFP4 GPT-OSS layout)
    ],
)
@pytest.mark.parametrize("ctx_len", [37, 90])
def test_draft_loaded_from_checkpoint_matches_reference(
    single_rank_tp, tmp_path, bias, rope, padded, k, groups, ctx_len
):
    """Load a z-lab-format checkpoint with the Neuron loader and compare drafts."""
    from vllm_neuron.model.neuron_config import NeuronConfig
    from vllm_neuron.model.qwen3.dflash_model import DFlashQwen3ForCausalLM
    from vllm_neuron.vllm.spec_decode.dflash import prepare_draft_hidden_layout
    from types import SimpleNamespace

    gen = torch.Generator().manual_seed(4321)
    H = 48 if padded else 64
    Hp = 64
    cfg = _cfg(bias=bias, rope_scaling=rope, hidden=H)
    w = _weights(cfg, gen, H)
    cfg_json = {
        "architectures": ["DFlashDraftModel"],
        "model_type": "qwen3",
        "vocab_size": cfg.vocab_size,
        "hidden_size": H,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "head_dim": cfg.head_dim,
        "attention_bias": bias,
        "rope_theta": cfg.rope_theta,
        "rope_scaling": rope,
        "max_position_embeddings": cfg.max_position_embeddings,
        "rms_norm_eps": cfg.rms_norm_eps,
        "block_size": cfg.block_size,
        "dflash_config": {"mask_token_id": 3, "target_layer_ids": [0, 1]},
        "torch_dtype": "float32",
    }
    path = str(tmp_path / "draft")
    _save_checkpoint(path, w, cfg_json)

    hf = SimpleNamespace(**cfg_json)
    hf.to_dict = lambda: dict(cfg_json)
    prepare_draft_hidden_layout(hf, Hp if padded else None, groups)
    d = dict(
        cfg_json,
        hidden_size=hf.hidden_size,
        unpadded_hidden_size=hf.unpadded_hidden_size,
        target_hidden_pad_groups=hf.target_hidden_pad_groups,
    )
    ncfg = NeuronConfig(on_device_sampling_config=None)
    with torch.device("meta"):
        model = DFlashQwen3ForCausalLM.from_configs(d, start_layer_idx=30, neuron_config=ncfg)
    model.num_speculative_tokens = k
    model.load_weights(path, torch.device("cpu"))
    model = model.eval()
    hid = model.config.hidden_size
    embed = torch.randn(cfg.vocab_size, H, generator=gen) * 0.5
    head = torch.randn(cfg.vocab_size, H, generator=gen) * 0.1
    from vllm_neuron.model.llama3.eagle3_model import to_target_hidden_layout

    def lay(x):  # target hidden layout of the last axis
        return to_target_hidden_layout(x, H, hid, groups) if padded else x

    with torch.no_grad():
        model.model.embed_tokens.weight = torch.nn.Parameter(lay(embed), requires_grad=False)
        model.lm_head.weight = torch.nn.Parameter(lay(head), requires_grad=False)

    ctx = torch.randn(ctx_len, 2 * H, generator=gen)
    ctx_in = torch.cat([lay(c) for c in torch.split(ctx, H, 1)], 1) if padded else ctx
    bonus = 17
    draft_and_bonus, drafts, logits = _run(model, cfg, ctx_in, bonus, ctx_len)

    ids = torch.tensor([bonus] + [cfg.mask_token_id] * (cfg.block_size - 1))
    ref_h = _ref_block(w, cfg, embed[ids], ctx)
    ref_logits = F.linear(ref_h[1:], head)[:k]
    torch.testing.assert_close(logits, ref_logits, atol=3e-4, rtol=3e-4)
    assert drafts.shape == (1, k)
    assert torch.equal(drafts.view(-1), ref_logits.argmax(-1).to(torch.int32))
    assert draft_and_bonus.shape == (1, k + 1) and draft_and_bonus[0, 0].item() == bonus


def test_unsupported_rope_type_raises(single_rank_tp):
    from vllm_neuron.model.qwen3.dflash_model import DFlashQwen3ForCausalLM

    cfg = _cfg(rope_scaling={"rope_type": "longrope", "factor": 4.0})
    with pytest.raises(NotImplementedError, match="longrope"):
        DFlashQwen3ForCausalLM(cfg, start_layer_idx=30)


def test_validate_partial_width():
    from types import SimpleNamespace

    from vllm_neuron.vllm.spec_decode.dflash import validate_dflash_config

    hf = SimpleNamespace(dflash_config={}, block_size=8)
    validate_dflash_config(3, 512, hf)  # 512 * 4 rows: no limit
    validate_dflash_config(7, 64, hf)
    with pytest.raises(ValueError):
        validate_dflash_config(8, 1, hf)
    with pytest.raises(ValueError):
        validate_dflash_config(3, 1, hf, allow_partial_verify=False)


def test_zlab_gptoss_config_resolves():
    """The z-lab/gpt-oss-20b-DFlash config keys reach the Neuron config."""
    hf = {
        "architectures": ["DFlashDraftModel"],
        "attention_bias": True,
        "block_size": 8,
        "dflash_config": {"mask_token_id": 200000, "target_layer_ids": [1, 6, 11, 16, 21]},
        "head_dim": 64,
        "hidden_size": 2880,
        "intermediate_size": 7680,
        "layer_types": ["full_attention"] * 8,
        "max_position_embeddings": 131072,
        "num_attention_heads": 64,
        "num_hidden_layers": 8,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-05,
        "rope_scaling": {
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "factor": 32.0,
            "original_max_position_embeddings": 4096,
            "rope_type": "yarn",
            "truncate": False,
        },
        "rope_theta": 150000,
        "sliding_window": None,
        "vocab_size": 201088,
        "torch_dtype": "bfloat16",
    }
    cfg = DFlashConfig.from_configs(hf)
    assert cfg.attention_bias and cfg.head_dim == 64 and cfg.block_size == 8
    assert cfg.rope_scaling["rope_type"] == "yarn" and cfg.rope_theta == 150000
    assert cfg.mask_token_id == 200000
    assert [cfg.layer_attention(i) for i in range(8)] == [(None, False)] * 8
    # rope_parameters layout (transformers 5) resolves the same way.
    hf5 = dict(hf)
    rs = hf5.pop("rope_scaling")
    hf5.pop("rope_theta")
    hf5["rope_parameters"] = {"rope_theta": 150000, **rs}
    cfg5 = DFlashConfig.from_configs(hf5)
    assert cfg5.rope_scaling == {k: v for k, v in hf5["rope_parameters"].items() if k != "rope_theta"}
    assert cfg5.rope_theta == 150000


def test_draft_over_two_kv_groups_matches_one_group(single_rank_tp, tmp_path):
    """A draft whose layers sit in two KV-cache groups (two block tables, as a
    hybrid target groups them) gives the same drafts as one group."""
    from vllm_neuron.model.neuron_config import NeuronConfig
    from vllm_neuron.model.qwen3.dflash_model import DFlashQwen3ForCausalLM

    gen = torch.Generator().manual_seed(77)
    cfg = _cfg(bias=True, rope_scaling=YARN)
    cfg.neuron_config = NeuronConfig(on_device_sampling_config=None)
    w = _weights(cfg, gen, cfg.hidden_size)
    model = DFlashQwen3ForCausalLM(cfg, start_layer_idx=30).eval()
    m = model.model
    with torch.no_grad():
        m.fc.weight.copy_(w["fc.weight"])
        m.hidden_norm.weight.copy_(w["hidden_norm.weight"])
        m.norm.weight.copy_(w["norm.weight"])
        for i, layer in enumerate(m.layers):
            p = f"layers.{i}."
            a = layer.self_attn
            a.qkv_proj_weight.copy_(torch.cat([w[p + f"self_attn.{x}_proj.weight"] for x in "qkv"]).t())
            a.qkv_proj_bias.copy_(torch.cat([w[p + f"self_attn.{x}_proj.bias"] for x in "qkv"]))
            a.o_proj_weight.copy_(w[p + "self_attn.o_proj.weight"].t())
            a.o_proj_bias.copy_(w[p + "self_attn.o_proj.bias"])
            a.q_norm.weight.copy_(w[p + "self_attn.q_norm.weight"])
            a.k_norm.weight.copy_(w[p + "self_attn.k_norm.weight"])
            layer.mlp.gate_proj_weight.copy_(w[p + "mlp.gate_proj.weight"].t())
            layer.mlp.up_proj_weight.copy_(w[p + "mlp.up_proj.weight"].t())
            layer.mlp.down_proj_weight.copy_(w[p + "mlp.down_proj.weight"].t())
            layer.input_layernorm.weight.copy_(w[p + "input_layernorm.weight"])
            layer.post_attention_layernorm.weight.copy_(w[p + "post_attention_layernorm.weight"])
        embed = torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.5
        head = torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.1
        m.embed_tokens.weight.copy_(embed)
        model.lm_head.weight.copy_(head)
    model._return_logits = True
    ctx_len = 50
    ctx = torch.randn(ctx_len, 2 * cfg.hidden_size, generator=gen)

    def run(tables):
        kv = {}
        for spec in model.get_kv_spec().layers:
            shape = (16, spec.num_kv_heads, 16, spec.head_size)
            kv[spec.name] = [torch.zeros(shape), torch.zeros(shape)]
        model.bind_kv_cache(kv)
        metas = [
            {"slot_mapping": None, "block_size": 16, "block_table_tensor": t, "max_blocks_per_seq": 8}
            for t in tables
        ]
        meta = {
            f"layers.{layer.self_attn.layer_idx}.self_attn": metas[i % len(metas)]
            for i, layer in enumerate(model.model.layers)
        }
        return model(
            target_positions=torch.arange(ctx_len),
            target_hidden_states=ctx,
            last_token_indices=torch.tensor([ctx_len - 1]),
            attn_metadata=meta,
            raw_sampled_token_ids=torch.tensor([[17]], dtype=torch.int32),
            prev_sampled_token_ids=None,
            prev_num_draft_tokens=None,
            req_indices_per_token=None,
            cur_num_draft_tokens=None,
        )

    t_a = torch.tensor([[3, 9, 1, 12, 5, 7, 0, 14]], dtype=torch.int32)
    t_b = torch.tensor([[2, 4, 6, 8, 10, 11, 13, 15]], dtype=torch.int32)
    _, d1, l1 = run([t_a])
    _, d2, l2 = run([t_a, t_b])
    torch.testing.assert_close(l1, l2, atol=1e-5, rtol=1e-5)
    assert torch.equal(d1, d2)
    ids = torch.tensor([17] + [cfg.mask_token_id] * (cfg.block_size - 1))
    ref = F.linear(_ref_block(w, cfg, embed[ids], ctx)[1:], head)
    torch.testing.assert_close(l2, ref, atol=3e-4, rtol=3e-4)


def test_attention_kernel_gate_qk_norm_head_dim():
    """QK-normed heads below 128 take the torch fallback (kernel asserts a
    128-partition tile in its Q/K RMSNorm); other cases are unchanged."""
    from unittest import mock

    from vllm_neuron.functional.attention import attention_decode as ad

    X = torch.zeros(1, 8, 3072)
    v64 = torch.zeros(4, 2, 16, 64)
    v128 = torch.zeros(4, 2, 16, 128)
    table = torch.zeros(1, 4, dtype=torch.int32)
    with mock.patch.object(ad, "can_run_kernel", return_value=True):
        with mock.patch.object(ad, "_kernel_qk_norm_small_d_head", return_value=False):
            assert ad._can_use_attention_block_kernel(X, v64, table) is True
            assert ad._can_use_attention_block_kernel(X, v64, table, qk_norm=True) is False
            assert ad._can_use_attention_block_kernel(X, v128, table, qk_norm=True) is True
        with mock.patch.object(ad, "_kernel_qk_norm_small_d_head", return_value=True):
            assert ad._can_use_attention_block_kernel(X, v64, table, qk_norm=True) is True


def test_dflash_sliding_target_defaults_to_one_kv_group(monkeypatch):
    from types import SimpleNamespace

    from vllm_neuron.vllm.platform import NeuronPlatform

    def cfg(method, sw, hyb=None):
        return SimpleNamespace(
            speculative_config=SimpleNamespace(method=method),
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=hyb),
            model_config=SimpleNamespace(get_sliding_window=lambda: sw),
        )

    c = cfg("dflash", 128)
    NeuronPlatform._default_dflash_single_kv_group(c)
    assert c.scheduler_config.disable_hybrid_kv_cache_manager is True
    for c in (cfg("eagle3", 128), cfg("dflash", None)):
        NeuronPlatform._default_dflash_single_kv_group(c)
        assert c.scheduler_config.disable_hybrid_kv_cache_manager is None
    monkeypatch.setenv("VLLM_NEURON_DFLASH_HYBRID_KV", "1")
    c = cfg("dflash", 128)
    NeuronPlatform._default_dflash_single_kv_group(c)
    assert c.scheduler_config.disable_hybrid_kv_cache_manager is None
