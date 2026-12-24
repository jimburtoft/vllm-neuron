# SPDX-License-Identifier: Apache-2.0
"""Pair-space decode MoE (large batch) vs the grouped decode MoE, end to end on CPU with the tiny checkpoint at
TP4 x EP2 and 20 concurrent sequences (above ERGO_EPG_DEC_PAIRS_MIN_T)."""
import json
import os
import subprocess
import sys

import pytest

SCRIPT = r'''
import json, os, sys
from vllm import LLM, SamplingParams
ckpt, dld = sys.argv[1], sys.argv[2]
llm = LLM(model=ckpt, tensor_parallel_size=4, max_model_len=256, max_num_seqs=32, block_size=32, enforce_eager=True,
          enable_prefix_caching=False, num_gpu_blocks_override=256, skip_tokenizer_init=True,
          max_num_batched_tokens=256, enable_expert_parallel=True,
          additional_config={"neuron_config": {"ep_degree": 2, "debug_logits_dir": dld}})
P = [[2] + [(97 * i + 13 * t) % 3000 + 500 for t in range(9 + i % 5)] for i in range(20)]
outs = llm.generate([{"prompt_token_ids": p} for p in P], SamplingParams(max_tokens=6, temperature=0, ignore_eos=True),
                    use_tqdm=False)
print("IDS " + json.dumps([list(o.outputs[0].token_ids) for o in outs]))
'''


def _run(ckpt, env, dld):
    os.makedirs(dld, exist_ok=True)
    r = subprocess.run([sys.executable, "-c", SCRIPT, ckpt, dld], env=env, capture_output=True, text=True, timeout=3000)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("IDS ")]
    assert line, r.stdout[-3000:] + r.stderr[-3000:]
    return json.loads(line[-1][4:])


@pytest.mark.slow
def test_pairs_vs_grouped(tiny_checkpoint, tmp_path):
    env = dict(os.environ, VLLM_NEURON_CPU_MODE="1", HF_HUB_OFFLINE="1", VLLM_CACHE_ROOT=str(tmp_path / "vc"),
               ERGO_MOE_EPG="2")
    grouped = _run(tiny_checkpoint, dict(env, ERGO_EPG_DEC_PAIRS_MIN_T="100000"), str(tmp_path / "g"))
    mark = tmp_path / "mark"
    pairs = _run(tiny_checkpoint, dict(env, ERGO_EPG_DEC_PAIRS_MIN_T="1", ERGO_DEBUG_HSPLIT_MARK=str(mark)),
                 str(tmp_path / "p"))
    used = [ln for ln in mark.read_text().splitlines() if ln.startswith("pairs ")] if mark.exists() else []
    assert used, "pair-space decode path never ran"
    same = sum(a == b for a, b in zip(grouped, pairs))
    print("same sequences", same, "of", len(grouped))
    # identical math up to fp32 summation order: allow a near-tie divergence in at most 2 of 20 sequences
    assert same >= len(grouped) - 2, (grouped, pairs)


@pytest.mark.slow
def test_down_fp8_vs_x8(tiny_checkpoint, tmp_path):
    """ERGO_DOWN_FP8=1 (fp8 down rows, gathered decode / dense prefill) vs the x8 records: the weights are bit-exact,
    so only fp32 summation order differs."""
    env = dict(os.environ, VLLM_NEURON_CPU_MODE="1", HF_HUB_OFFLINE="1", VLLM_CACHE_ROOT=str(tmp_path / "vc"),
               ERGO_MOE_EPG="2")
    base = _run(tiny_checkpoint, dict(env, ERGO_EPG_DEC_PAIRS_MIN_T="1"), str(tmp_path / "b"))
    mark = tmp_path / "mark"
    fp8 = _run(tiny_checkpoint, dict(env, ERGO_DOWN_FP8="1", ERGO_DEBUG_HSPLIT_MARK=str(mark)), str(tmp_path / "f"))
    lines = mark.read_text().splitlines() if mark.exists() else []
    assert any(ln.startswith("pairs ") for ln in lines) and any(ln.startswith("blocks ") for ln in lines), lines[:5]
    same = sum(a == b for a, b in zip(base, fp8))
    print("same sequences", same, "of", len(base))
    assert same >= len(base) - 2, (base, fp8)
