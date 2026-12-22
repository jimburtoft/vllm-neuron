# SPDX-License-Identifier: Apache-2.0
"""DSpark speculative decoding (served as method dflash) on CPU with the tiny target + a tiny random draft:
greedy output must equal plain greedy decoding (spec decode verifies every draft with the target)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = r'''
import json, os, sys
from vllm import LLM, SamplingParams
ckpt, draft, spec = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
kvd = sys.argv[4] if len(sys.argv) > 4 else "auto"
# TP4: one KV head per rank, as full Ergo at TP64 (the draft's torch decode fallback takes one KV head per rank)
kw = dict(model=ckpt, tensor_parallel_size=4, max_model_len=256, max_num_seqs=2, block_size=32, enforce_eager=True,
          enable_prefix_caching=False, num_gpu_blocks_override=64, skip_tokenizer_init=True,
          max_num_batched_tokens=256, enable_expert_parallel=True, kv_cache_dtype=kvd,
          additional_config={"neuron_config": {"ep_degree": 2}})
# DFlash needs every draft layer in one KV-cache group. With 2 target layers the hybrid manager splits the draft
# layers over groups, so the default puts every layer in one group (--disable-hybrid-kv-cache-manager);
# ERGO_TEST_HYBRID_KV=1 keeps the hybrid manager (needs a target with several global layers, see below)
kw["disable_hybrid_kv_cache_manager"] = os.environ.get("ERGO_TEST_HYBRID_KV", "0") != "1"
if spec:
    kw["speculative_config"] = {"method": "dflash", "model": draft, "num_speculative_tokens": 7}
llm = LLM(**kw)
P = [[2, 17, 99, 512, 7, 1000, 33, 44], [2] + list(range(300, 330))]
outs = llm.generate([{"prompt_token_ids": p} for p in P], SamplingParams(max_tokens=16, temperature=0, ignore_eos=True),
                    use_tqdm=False)
print("IDS " + json.dumps([list(o.outputs[0].token_ids) for o in outs]))
'''


def _run(ckpt, draft, spec, env, kvd="auto"):
    r = subprocess.run([sys.executable, "-c", SCRIPT, ckpt, draft, "1" if spec else "0", kvd], env=env, capture_output=True,
                       text=True, timeout=3000)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("IDS ")]
    assert line, r.stdout[-4000:] + r.stderr[-4000:]
    return json.loads(line[-1][4:])


@pytest.mark.slow
def test_dspark_greedy_equals_plain(tiny_checkpoint, tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    from make_tiny_checkpoint import build_dspark

    draft = build_dspark(str(tmp_path / "dspark"), tiny_checkpoint)
    env = dict(os.environ, VLLM_NEURON_CPU_MODE="1", HF_HUB_OFFLINE="1", VLLM_CACHE_ROOT=str(tmp_path / "vc"),
               ERGO_MOE_EPG="2")
    plain = _run(tiny_checkpoint, draft, False, env)
    spec = _run(tiny_checkpoint, draft, True, env)
    print("plain", plain, "\nspec ", spec)
    assert plain == spec
    # FP8 KV: the verify step attends over the drafted rows' FP8-rounded K/V of the same step, while plain decode
    # writes one token at a time; on random weights (near-flat logits) that flips near-ties. Require the same
    # tokens up to the first divergence in >= 8 positions per sequence.
    plain8 = _run(tiny_checkpoint, draft, False, env, "fp8")
    spec8 = _run(tiny_checkpoint, draft, True, env, "fp8")
    print("plain fp8", plain8, "\nspec fp8 ", spec8)
    for a, b in zip(plain8, spec8):
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))
        assert first >= 8, (a, b)


def test_dspark_sampling_matches_upstream_algorithm():
    """propose_query_block: drafts from block positions 0..N-1 (anchor sampling) with the sequential Markov bias,
    as upstream vLLM DSparkSpeculator._sample_sequential (greedy). Checked on a stub backbone."""
    import torch

    from ergo_mxfp4_neuron.dspark import ErgoDSparkDraft

    torch.manual_seed(0)
    R, bl, H, V, r = 3, 8, 16, 50, 4
    nd = bl - 1
    m = ErgoDSparkDraft.__new__(ErgoDSparkDraft)
    torch.nn.Module.__init__(m)
    m.config = type("C", (), {"block_size": bl, "vocab_size": V, "torch_dtype": torch.float32})()
    m.num_speculative_tokens = nd
    m.world_size = 1
    m.on_device_sampling_config = None
    hidden = torch.randn(R * bl, H)
    m.model = lambda ids, pos, meta: hidden
    W = torch.randn(V, H)
    m.lm_head = lambda h: h @ W.t()
    m.markov_w1 = torch.randn(V, r)
    m.markov_w2 = torch.randn(V, r)
    anchors = torch.tensor([5, 17, 42])
    ids = torch.full((R, bl), 4); ids[:, 0] = anchors
    got, _ = m.propose_query_block(ids.reshape(-1), None, None, None)
    # reference: upstream _sample_sequential with sample_from_anchor=True
    want = []
    for q in range(R):
        prev = int(anchors[q]); row = []
        for i in range(nd):
            logits = hidden[q * bl + i] @ W.t() + m.markov_w1[prev] @ m.markov_w2.t()
            prev = int(torch.argmax(logits)); row.append(prev)
        want.extend(row)
    assert got.tolist() == want


@pytest.mark.slow
def test_dspark_hybrid_kv_greedy_equals_plain(tmp_path):
    """Hybrid KV manager on (sliding target layers keep window-sized KV): with Ergo's 3:1 sliding:global pattern the
    draft's full-attention layers join the global-layer groups, so the DFlash one-group check holds (8 target layers:
    6 sliding + 2 global, plus 2 draft layers -> vLLM groups [sw x3], [sw x3], [global x2 + draft x2])."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
    from make_tiny_checkpoint import build, build_dspark

    ckpt = build(str(tmp_path / "ergo8"), layers=8, global_every=4)
    draft = build_dspark(str(tmp_path / "dspark8"), ckpt)
    env = dict(os.environ, VLLM_NEURON_CPU_MODE="1", HF_HUB_OFFLINE="1", VLLM_CACHE_ROOT=str(tmp_path / "vc"),
               ERGO_MOE_EPG="2")
    # The 8-layer random model is numerically chaotic (vLLM BF16 vs HF fp32 logit gaps ~1-2 already at prefill), so
    # its spec output need not equal plain greedy (the k+1-row verify graph rounds differently from 1-row decode).
    # The hybrid KV manager must not change anything: same output with and without it.
    spec = _run(ckpt, draft, True, env)
    spec_hyb = _run(ckpt, draft, True, dict(env, ERGO_TEST_HYBRID_KV="1"))
    print("spec ", spec, "\nspec hybrid", spec_hyb)
    assert spec == spec_hyb
