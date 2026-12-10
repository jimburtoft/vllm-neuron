# SPDX-License-Identifier: Apache-2.0
"""Per-layer attention of a DFlash draft: sliding window, causal and full layers.

The checks cover:

* ``DFlashConfig.layer_attention`` against the rules of upstream vLLM
  (``qwen3_dflash._resolve_layer_attention``) for the draft layouts in use.
* The decode mask of each layer against a direct reference mask.
* A full Neuron draft block on CPU (paged KV cache, context KV projection,
  per-layer masks) against a reference forward of the Hugging Face DFlash
  draft math, on a tiny random draft with 2 sliding layers and 1 full layer.
  The reference is the ``modeling_dflash.py`` math of the draft repository:
  sliding layers attend to ``(p - window, p]`` and are causal in the block,
  the full layer attends to all keys.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest test/vllm_neuron/vllm/spec_decode/test_dflash_layer_attention.py
"""

import os
import socket

import pytest
import torch
import torch.nn.functional as F

from vllm_neuron.functional.attention.attention_decode_mask import (
    _build_block_kv_iota,
    _resize_block_len,
    gen_attention_decode_mask,
)
from vllm_neuron.model.qwen3.config import DFlashConfig

pytestmark = [pytest.mark.fast]

SWA = "sliding_attention"
FULL = "full_attention"


# ---------------------------------------------------------------------------
# Config resolution
# ---------------------------------------------------------------------------


def test_layer_attention_without_layer_types_is_full_and_non_causal():
    """The earlier DFlash drafts (no layer_types) keep one non-causal mode."""
    cfg = DFlashConfig()
    assert [cfg.layer_attention(i) for i in range(5)] == [(None, False)] * 5


def test_layer_attention_all_full_layer_types_is_non_causal():
    cfg = DFlashConfig(layer_types=[FULL] * 5, sliding_window=None)
    assert [cfg.layer_attention(i) for i in range(5)] == [(None, False)] * 5


def test_layer_attention_mixed_sliding_and_full():
    """The 4 + 1 layout: causal sliding layers, one bidirectional full layer."""
    cfg = DFlashConfig(layer_types=[SWA] * 4 + [FULL], sliding_window=2048)
    assert [cfg.layer_attention(i) for i in range(5)] == [(2048, True)] * 4 + [
        (None, False)
    ]


def test_layer_attention_use_swa_and_overrides():
    cfg = DFlashConfig(
        layer_types=[FULL] * 3,
        sliding_window=4096,
        dflash_config={"use_swa": True, "swa_window_size": 512},
    )
    assert [cfg.layer_attention(i) for i in range(3)] == [(512, False)] * 3
    cfg = DFlashConfig(
        layer_types=[SWA, FULL],
        sliding_window=64,
        dflash_config={"causal": False},
    )
    assert [cfg.layer_attention(i) for i in range(2)] == [(64, False), (None, False)]
    with pytest.raises(ValueError, match="window size"):
        DFlashConfig(layer_types=[SWA], sliding_window=None).layer_attention(0)


def test_from_configs_reads_layer_types_and_rope_parameters():
    """The SOV-Transcribe-1-DFlash config keys reach the Neuron config."""
    hf = {
        "vocab_size": 262144,
        "hidden_size": 2816,
        "intermediate_size": 5632,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
        "use_sliding_window": True,
        "sliding_window": 2048,
        "layer_types": [SWA] * 4 + [FULL],
        "block_size": 16,
        "dflash_config": {"mask_token_id": 4, "target_layer_ids": [1, 6, 11, 17, 22, 27]},
        "final_logit_softcapping": 30.0,
        "torch_dtype": "bfloat16",
    }
    cfg = DFlashConfig.from_configs(hf)
    assert cfg.rope_theta == 1_000_000
    assert cfg.block_size == 16 and cfg.mask_token_id == 4
    assert cfg.target_layer_ids == [1, 6, 11, 17, 22, 27]
    assert [cfg.layer_attention(i) for i in range(5)] == [(2048, True)] * 4 + [
        (None, False)
    ]


# ---------------------------------------------------------------------------
# Decode mask of one layer
# ---------------------------------------------------------------------------


def _reference_mask(seq_len, s_prior, s_active, window, causal):
    """``[s_active, s_prior]`` sequential-order mask of one request.

    Context slot ``j < seq_len`` is visible to query ``k`` (position
    ``seq_len + k``) when it is in the window. The block sits in the last
    ``s_active`` slots of the frame.
    """
    m = torch.zeros(s_active, s_prior)
    for k in range(s_active):
        p = seq_len + k
        lo = 0 if window is None else max(0, p - window + 1)
        m[k, lo:seq_len] = 1
        for kk in range(s_active):
            if not causal or kk <= k:
                m[k, s_prior - s_active + kk] = 1
    return m


@pytest.mark.parametrize("window,causal", [(None, False), (40, True), (None, True)])
@pytest.mark.parametrize("seq_len", [5, 60, 100])
def test_block_mask_matches_reference(window, causal, seq_len):
    bs, q_head, s_active, block_len, s_prior = 1, 2, 4, 16, 128
    positions = torch.arange(seq_len, seq_len + s_active, dtype=torch.float32)
    pos_ids = positions.view(1, -1)
    start = None
    if window is not None:
        start = torch.clamp(pos_ids - (window - 1), min=0.0)
    mask = gen_attention_decode_mask(
        pos_ids=pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        start_pos=start,
        block_len=block_len,
        is_causal=causal,
        use_kernel=False,
    )
    # Undo the block-KV shuffle: linear index i holds sequential slot iota[i].
    bl = _resize_block_len(block_len, bs, q_head, s_active, s_prior)
    iota = _build_block_kv_iota(s_prior, bl, "cpu", torch.float32).view(-1).long()
    seq = torch.zeros(s_prior, s_active)
    seq[iota] = mask[:, 0, 0, :]
    ref = _reference_mask(seq_len, s_prior, s_active, window, causal)
    torch.testing.assert_close(seq.t(), ref)


# ---------------------------------------------------------------------------
# Full draft block on CPU vs the HF DFlash math
# ---------------------------------------------------------------------------


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def single_rank_tp():
    """A 1-rank gloo group with the vLLM TP group, so the draft can be built."""
    pytest.importorskip("vllm")
    import torch.distributed as dist
    from vllm.distributed import parallel_state as ps

    if os.environ.get("VLLM_NEURON_CPU_MODE") != "1":
        pytest.skip("needs VLLM_NEURON_CPU_MODE=1")
    if not dist.is_initialized():
        port = _free_port()
        ps.init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            backend="gloo",
        )
    if not ps.model_parallel_is_initialized():
        from vllm.config import VllmConfig, set_current_vllm_config

        with set_current_vllm_config(VllmConfig()):
            ps.initialize_model_parallel(1, 1, backend="gloo")
    from vllm_neuron.parallel.neuron_parallel_state import stamp_spmd_rank_tensors

    # Keep the stamped tensors alive. The groups stay up for the session, as
    # in the other CPU tests that build TP layers.
    rank_tensors = stamp_spmd_rank_tensors("cpu")
    yield rank_tensors


def _rms(x, w, eps):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(x.dtype)


def _rot(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def _hf_dflash_block(w, cfg, noise, ctx, n_layers):
    """The ``modeling_dflash.py`` forward for one request, eager attention.

    ``noise`` ``[S, H]`` (raw embedding rows), ``ctx`` ``[C, n*H]``. The
    context positions are ``0..C-1`` and the block positions ``C..C+S-1``.
    """
    eps = cfg.rms_norm_eps
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    C, S = ctx.shape[0], noise.shape[0]
    ctx_h = _rms(F.linear(ctx, w["fc.weight"]), w["hidden_norm.weight"], eps)
    pos = torch.arange(C + S, dtype=torch.float32)
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2).float() / hd))
    emb = torch.cat([pos[:, None] * inv] * 2, dim=-1)
    cos, sin = emb.cos().to(noise.dtype), emb.sin().to(noise.dtype)
    h = noise
    for i in range(n_layers):
        p = f"layers.{i}."
        window, causal = cfg.layer_attention(i)
        res = h
        x = _rms(h, w[p + "input_layernorm.weight"], eps)
        kvx = torch.cat([ctx_h, x], dim=0)
        q = F.linear(x, w[p + "self_attn.q_proj.weight"]).view(S, nh, hd)
        k = F.linear(kvx, w[p + "self_attn.k_proj.weight"]).view(C + S, nkv, hd)
        v = F.linear(kvx, w[p + "self_attn.v_proj.weight"]).view(C + S, nkv, hd)
        q = _rms(q, w[p + "self_attn.q_norm.weight"], eps)
        k = _rms(k, w[p + "self_attn.k_norm.weight"], eps)
        q = q * cos[-S:, None] + _rot(q) * sin[-S:, None]
        k = k * cos[:, None] + _rot(k) * sin[:, None]
        k = k.repeat_interleave(nh // nkv, dim=1)
        v = v.repeat_interleave(nh // nkv, dim=1)
        scores = torch.einsum("shd,thd->hst", q, k).float() * hd**-0.5
        qpos = pos[C:][:, None]
        kpos = pos[None, :]
        allowed = torch.ones(S, C + S, dtype=torch.bool)
        if causal:
            allowed &= kpos <= qpos
        if window is not None:
            allowed &= kpos > qpos - window
        scores = scores.masked_fill(~allowed, float("-inf"))
        probs = scores.softmax(-1).to(x.dtype)
        o = torch.einsum("hst,thd->shd", probs, v).reshape(S, nh * hd)
        h = res + F.linear(o, w[p + "self_attn.o_proj.weight"])
        res = h
        x = _rms(h, w[p + "post_attention_layernorm.weight"], eps)
        g = F.linear(x, w[p + "mlp.gate_proj.weight"])
        u = F.linear(x, w[p + "mlp.up_proj.weight"])
        h = res + F.linear(F.silu(g) * u, w[p + "mlp.down_proj.weight"])
    return _rms(h, w["norm.weight"], eps)


def _tiny_cfg(layer_types, window):
    return DFlashConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=len(layer_types),
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rope_theta=10000.0,
        torch_dtype=torch.float32,
        block_size=4,
        mask_token_id=3,
        target_layer_ids=[0, 1],
        layer_types=layer_types,
        sliding_window=window,
    )


def _random_weights(cfg, gen):
    H, I = cfg.hidden_size, cfg.intermediate_size
    nh, nkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    n = len(cfg.target_layer_ids)

    def r(*shape, s=0.1):
        return torch.randn(*shape, generator=gen) * s

    w = {
        "fc.weight": r(H, n * H),
        "hidden_norm.weight": 1 + r(H),
        "norm.weight": 1 + r(H),
    }
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        w[p + "self_attn.q_proj.weight"] = r(nh * hd, H)
        w[p + "self_attn.k_proj.weight"] = r(nkv * hd, H)
        w[p + "self_attn.v_proj.weight"] = r(nkv * hd, H)
        w[p + "self_attn.o_proj.weight"] = r(H, nh * hd)
        w[p + "self_attn.q_norm.weight"] = 1 + r(hd)
        w[p + "self_attn.k_norm.weight"] = 1 + r(hd)
        w[p + "mlp.gate_proj.weight"] = r(I, H)
        w[p + "mlp.up_proj.weight"] = r(I, H)
        w[p + "mlp.down_proj.weight"] = r(H, I)
        w[p + "input_layernorm.weight"] = 1 + r(H)
        w[p + "post_attention_layernorm.weight"] = 1 + r(H)
    return w


def _load_into_neuron_draft(model, w, cfg):
    """Copy HF-layout weights into the Neuron draft (TP=1, in-features first)."""
    m = model.model
    with torch.no_grad():
        m.fc.weight.copy_(w["fc.weight"])
        m.hidden_norm.weight.copy_(w["hidden_norm.weight"])
        m.norm.weight.copy_(w["norm.weight"])
        for i, layer in enumerate(m.layers):
            p = f"layers.{i}."
            a = layer.self_attn
            a.qkv_proj_weight.copy_(
                torch.cat(
                    [
                        w[p + "self_attn.q_proj.weight"],
                        w[p + "self_attn.k_proj.weight"],
                        w[p + "self_attn.v_proj.weight"],
                    ]
                ).t()
            )
            a.o_proj_weight.copy_(w[p + "self_attn.o_proj.weight"].t())
            a.q_norm.weight.copy_(w[p + "self_attn.q_norm.weight"])
            a.k_norm.weight.copy_(w[p + "self_attn.k_norm.weight"])
            layer.mlp.gate_proj_weight.copy_(w[p + "mlp.gate_proj.weight"].t())
            layer.mlp.up_proj_weight.copy_(w[p + "mlp.up_proj.weight"].t())
            layer.mlp.down_proj_weight.copy_(w[p + "mlp.down_proj.weight"].t())
            layer.input_layernorm.weight.copy_(w[p + "input_layernorm.weight"])
            layer.post_attention_layernorm.weight.copy_(
                w[p + "post_attention_layernorm.weight"]
            )


@pytest.mark.parametrize(
    "layer_types,window",
    [
        ([SWA, SWA, FULL], 24),  # the SOV-Transcribe layout, window < context
        ([SWA, SWA, FULL], 512),  # window larger than the context
        ([FULL, FULL, FULL], None),  # the earlier DFlash layout
    ],
)
@pytest.mark.parametrize("ctx_len", [37, 70])
@pytest.mark.parametrize("compiled", [False, True])
def test_neuron_draft_block_matches_hf_math(
    single_rank_tp, layer_types, window, ctx_len, compiled
):
    from vllm_neuron.model.neuron_config import NeuronConfig
    from vllm_neuron.model.qwen3.dflash_model import DFlashQwen3ForCausalLM

    gen = torch.Generator().manual_seed(1234)
    cfg = _tiny_cfg(layer_types, window)
    cfg.neuron_config = NeuronConfig(on_device_sampling_config=None)
    model = DFlashQwen3ForCausalLM(cfg, start_layer_idx=30).eval()
    w = _random_weights(cfg, gen)
    _load_into_neuron_draft(model, w, cfg)
    embed = torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.5
    head = torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.1
    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(embed)
        model.lm_head.weight.copy_(head)

    kv_block, max_blocks, num_blocks = 16, 8, 16
    kv = {}
    for spec in model.get_kv_spec().layers:
        shape = (num_blocks, spec.num_kv_heads, kv_block, spec.head_size)
        kv[spec.name] = [torch.zeros(shape), torch.zeros(shape)]
    model.bind_kv_cache(kv)

    # One request. Its block table is a permutation, so paging is exercised.
    block_table = torch.tensor([[3, 9, 1, 12, 5, 7, 0, 14]], dtype=torch.int32)
    ctx = torch.randn(ctx_len, 2 * cfg.hidden_size, generator=gen)
    bonus = 17
    per_layer = {
        "slot_mapping": None,  # set by the proposal input builder
        "block_size": kv_block,
        "block_table_tensor": block_table,
        "max_blocks_per_seq": max_blocks,
    }
    meta = {f"layers.{30 + i}.self_attn": dict(per_layer) for i in range(len(layer_types))}
    model._return_logits = True
    # fullgraph=True fails on a graph break, as the Neuron compile does.
    run = torch.compile(model, backend="eager", fullgraph=True) if compiled else model
    if compiled:
        torch._dynamo.reset()
    draft_and_bonus, drafts, logits = run(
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
    ids = torch.tensor([bonus] + [cfg.mask_token_id] * (cfg.block_size - 1))
    ref_h = _hf_dflash_block(w, cfg, embed[ids], ctx, len(layer_types))
    ref_logits = F.linear(ref_h[1:], head)
    torch.testing.assert_close(logits, ref_logits, atol=2e-4, rtol=2e-4)
    assert torch.equal(drafts.view(-1), ref_logits.argmax(-1).to(torch.int32))
    assert draft_and_bonus[0, 0].item() == bonus


def test_neuron_draft_mask_differs_by_layer(single_rank_tp):
    """A causal or windowed layer changes the drafts against an all-full mask."""
    gen = torch.Generator().manual_seed(7)
    cfg = _tiny_cfg([SWA, SWA, FULL], 24)
    w = _random_weights(cfg, gen)
    embed = torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.5
    ctx = torch.randn(70, 2 * cfg.hidden_size, generator=gen)
    ids = torch.tensor([17] + [cfg.mask_token_id] * (cfg.block_size - 1))
    mixed = _hf_dflash_block(w, cfg, embed[ids], ctx, 3)
    full_cfg = _tiny_cfg([FULL] * 3, None)
    full = _hf_dflash_block(w, full_cfg, embed[ids], ctx, 3)
    assert not torch.allclose(mixed, full, atol=1e-3)


# ---------------------------------------------------------------------------
# The draft repository's own modeling_dflash.py (optional)
# ---------------------------------------------------------------------------

# A directory with the configuration_dflash.py and modeling_dflash.py of a DFlash
# draft repository (for example a snapshot of SOV-Transcribe-1-DFlash). The test
# below is skipped when it is not set.
_REF_DIR = os.environ.get("DFLASH_REFERENCE_CODE_DIR")


def _load_reference_modules(ref_dir):
    import importlib.util
    import sys

    pkg_name = "_dflash_reference"
    if f"{pkg_name}.modeling_dflash" in sys.modules:
        return (
            sys.modules[f"{pkg_name}.configuration_dflash"],
            sys.modules[f"{pkg_name}.modeling_dflash"],
        )
    spec = importlib.util.spec_from_loader(pkg_name, loader=None, is_package=True)
    pkg = importlib.util.module_from_spec(spec)
    pkg.__path__ = [ref_dir]
    sys.modules[pkg_name] = pkg
    mods = []
    for name in ("configuration_dflash", "modeling_dflash"):
        s = importlib.util.spec_from_file_location(
            f"{pkg_name}.{name}", os.path.join(ref_dir, f"{name}.py")
        )
        m = importlib.util.module_from_spec(s)
        sys.modules[f"{pkg_name}.{name}"] = m
        s.loader.exec_module(m)
        mods.append(m)
    return tuple(mods)


@pytest.mark.skipif(_REF_DIR is None, reason="set DFLASH_REFERENCE_CODE_DIR")
@pytest.mark.parametrize("window", [24, 512])
def test_reference_math_matches_draft_repository_code(window):
    """``_hf_dflash_block`` equals the draft repository's DFlashModel forward."""
    pytest.importorskip("transformers")
    conf_mod, model_mod = _load_reference_modules(_REF_DIR)
    gen = torch.Generator().manual_seed(99)
    cfg = _tiny_cfg([SWA, SWA, FULL], window)
    w = _random_weights(cfg, gen)
    hf_cfg = conf_mod.DFlashConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        rope_parameters={"rope_theta": cfg.rope_theta, "rope_type": "default"},
        use_sliding_window=True,
        sliding_window=window,
        layer_types=list(cfg.layer_types),
        block_size=cfg.block_size,
        dflash_config={
            "mask_token_id": cfg.mask_token_id,
            "target_layer_ids": list(cfg.target_layer_ids),
        },
        rms_norm_eps=cfg.rms_norm_eps,
    )
    hf_cfg._attn_implementation = "eager"
    ref = model_mod.DFlashModel(hf_cfg).eval()
    missing, unexpected = ref.load_state_dict(w, strict=False)
    assert not unexpected and not [k for k in missing if "rotary" not in k]
    embed = torch.randn(cfg.vocab_size, cfg.hidden_size, generator=gen) * 0.5
    ctx = torch.randn(70, 2 * cfg.hidden_size, generator=gen)
    ids = torch.tensor([17] + [cfg.mask_token_id] * (cfg.block_size - 1))
    with torch.no_grad():
        out = ref(noise_embeds=embed[ids][None], context_hidden_states=ctx[None])
    ours = _hf_dflash_block(w, cfg, embed[ids], ctx, cfg.num_hidden_layers)
    torch.testing.assert_close(out.last_hidden_state[0], ours, atol=1e-5, rtol=1e-5)
