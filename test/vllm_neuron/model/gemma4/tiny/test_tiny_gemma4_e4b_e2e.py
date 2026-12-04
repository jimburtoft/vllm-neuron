# SPDX-License-Identifier: Apache-2.0
"""Tiny CPU E2E check of the Gemma4 E-variant (E2B/E4B) text decoder against HF.

Builds a 6-layer random-weight ``Gemma4ForCausalLM`` with the two features the
E-variants add over Gemma4-31B, runs it through the full vLLM-Neuron pipeline on
CPU (NKI simulator), and compares the logits of every generated token with an
fp32 HF forward over the same token sequence (teacher forcing).

E-variant paths exercised:
- Per-layer input embeddings (PLE): the second embedding table, its context
  projection and norm, and the gated PLE residual in every decoder layer.
- KV sharing: the last 2 of 6 layers project Q only and read the K/V of the last
  non-shared layer of their type. With layer types [S, S, F, S, S, F] the shared
  sliding layer 4 reads layer 3 and the shared full layer 5 reads layer 2, so the
  test also catches a "previous layer" mapping.
- ``attention_k_eq_v=False`` with ``num_global_key_value_heads`` unset: the
  global layers keep the model-wide 2 KV heads (E4B: 2 x 512 global, 2 x 256
  sliding).
- A prompt longer than the sliding window, and decode steps past it.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest \
        test/vllm_neuron/model/gemma4/tiny/test_tiny_gemma4_e4b_e2e.py -v
"""

import os

import numpy as np
import pytest
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig
from vllm import LLM, SamplingParams

pytestmark = [pytest.mark.fast, pytest.mark.forked]

SLIDING_WINDOW = 32
PROMPT_LEN = 48
MAX_TOKENS = 24

TINY_GEMMA4_E4B_CONFIG = Gemma4TextConfig(
    vocab_size=512,
    hidden_size=512,
    intermediate_size=1024,
    num_hidden_layers=6,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=128,
    global_head_dim=256,
    max_position_embeddings=512,
    sliding_window=SLIDING_WINDOW,
    layer_types=[
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ],
    num_kv_shared_layers=2,
    hidden_size_per_layer_input=64,
    vocab_size_per_layer_input=512,
    final_logit_softcapping=30.0,
    attention_k_eq_v=False,
    tie_word_embeddings=True,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
)


def test_kv_sharing_map():
    """The config adapter maps each shared layer to HF's store_full_length_kv layer."""
    from vllm_neuron.model.gemma4.config import Gemma4Config

    cfg = Gemma4Config.from_configs(TINY_GEMMA4_E4B_CONFIG)
    assert cfg.num_global_key_value_heads == 2
    assert cfg.global_head_dim == 256
    assert [cfg.kv_source_layer(i) for i in range(6)] == [0, 1, 2, 3, 3, 2]
    assert [cfg.stores_shared_kv(i) for i in range(6)] == [
        False,
        False,
        True,
        True,
        False,
        False,
    ]


@pytest.fixture(scope="module")
def tiny_e4b(tmp_path_factory):
    """A random-weight tiny E-variant model saved in bf16, plus its prompt."""
    model_dir = str(tmp_path_factory.mktemp("tiny_gemma4_e4b"))
    torch.manual_seed(0)
    model = Gemma4ForCausalLM(TINY_GEMMA4_E4B_CONFIG)
    # Larger weights than the 0.02 init make the next-token distribution peaky, so
    # the greedy path is not decided by bf16 noise.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 2:
                p.normal_(0.0, 0.035)
            elif "norm" in name or "layer_scalar" in name:
                p.uniform_(0.5, 1.5)
    model.to(torch.bfloat16).save_pretrained(model_dir)
    g = torch.Generator().manual_seed(1)
    prompt = torch.randint(3, 512, (PROMPT_LEN,), generator=g).tolist()
    return model_dir, prompt


def _hf_logits(model_dir, token_ids, dtype=torch.float32):
    """HF logits (after the final soft cap) at every position of ``token_ids``."""
    model = Gemma4ForCausalLM.from_pretrained(model_dir, dtype=dtype)
    model.eval()
    with torch.no_grad():
        return model(torch.tensor([token_ids])).logits[0].float()


def _read_debug_logits(logits_dir):
    """Logits rows the runner dumped, ordered by generated position."""
    rows = {}
    for name in sorted(os.listdir(logits_dir)):
        if not name.endswith(".bin"):
            continue
        with open(os.path.join(logits_dir, name), "rb") as f:
            num_items, vocab = (int(x) for x in np.fromfile(f, np.int64, 2))
            for _ in range(num_items):
                _, pos = (int(x) for x in np.fromfile(f, np.int64, 2))
                rows[pos] = np.fromfile(f, np.float32, vocab)
    return torch.from_numpy(np.stack([rows[p] for p in sorted(rows)]))


def _run(model_dir, prompt, tp_size, logits_dir):
    llm = LLM(
        model=model_dir,
        max_num_seqs=1,
        max_model_len=256,
        block_size=16,
        tensor_parallel_size=tp_size,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=128,
        additional_config={
            "neuron_config": {
                "num_batched_tokens_buckets": [128, 256],
                "debug_logits_dir": logits_dir,
            }
        },
    )
    out = llm.generate(
        [{"prompt_token_ids": prompt}],
        SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True),
    )[0].outputs[0]
    return list(out.token_ids), _read_debug_logits(logits_dir)


@pytest.mark.parametrize("tp_size", [1, 2])
def test_matches_hf(tiny_e4b, tp_size, tmp_path):
    model_dir, prompt = tiny_e4b
    tokens, logits = _run(model_dir, prompt, tp_size, str(tmp_path / "logits"))
    assert len(tokens) == MAX_TOKENS
    assert logits.shape[0] == MAX_TOKENS
    window = slice(PROMPT_LEN - 1, PROMPT_LEN - 1 + MAX_TOKENS)
    ref = _hf_logits(model_dir, prompt + tokens)[window]
    # The bf16 HF forward is the noise floor of a bf16 port (three-way check).
    ref_bf16 = _hf_logits(model_dir, prompt + tokens, torch.bfloat16)[window]

    # Greedy agreement at every position (HF is teacher-forced on the port's
    # tokens). A flip is a near tie when the port's token is within twice the HF
    # bf16 error of HF's top logit at that position.
    noise = (ref_bf16 - ref).abs().max(dim=-1).values
    mismatch = []
    for i in range(MAX_TOKENS):
        top = int(ref[i].argmax())
        if tokens[i] != top:
            gap = float(ref[i, top] - ref[i, tokens[i]])
            if gap > 2 * float(noise[i]):
                mismatch.append((i, tokens[i], top, round(gap, 3)))
    err = (logits - ref).abs().mean(dim=-1)
    floor = (ref_bf16 - ref).abs().mean(dim=-1)
    ratio = float(err.mean() / floor.mean())
    cos = torch.nn.functional.cosine_similarity(logits, ref, dim=-1)
    cos_floor = torch.nn.functional.cosine_similarity(ref_bf16, ref, dim=-1)
    print(
        f"tp={tp_size} tokens={tokens} mean|dlogit| port={float(err.mean()):.4f} "
        f"hf_bf16={float(floor.mean()):.4f} R={ratio:.3f} min cos port="
        f"{float(cos.min()):.6f} hf_bf16={float(cos_floor.min()):.6f}"
    )
    print("per-position mean|dlogit| port   ", [round(float(x), 3) for x in err])
    print("per-position mean|dlogit| hf_bf16", [round(float(x), 3) for x in floor])
    assert not mismatch, f"greedy token differs from HF at {mismatch}"
    # A wrong PLE term or KV-sharing source moves the logits far past bf16 noise.
    assert ratio < 1.5, f"port error is {ratio:.2f}x the HF bf16 error"
