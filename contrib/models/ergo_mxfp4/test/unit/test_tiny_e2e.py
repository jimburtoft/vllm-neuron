# SPDX-License-Identifier: Apache-2.0
"""Tiny random checkpoint end to end on CPU through vLLM: TP1 and TP4 with expert groups (EP 2 x I-TP 2, the trn2
layout at small scale) produce the same prefill logits up to bf16 rounding and the same greedy tokens up to the
first near-tie.

Random weights give near-flat logits, so two candidates can be one bf16 ULP apart; a divergence is accepted only
where the TP1 top-2 gap is within NEAR_TIE.

Slow (~2 min on 8 CPU cores). Run with: VLLM_NEURON_CPU_MODE=1 pytest test/unit/test_tiny_e2e.py -m slow
"""
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pytest

PROMPTS = [[2, 17, 99, 512, 7, 1000, 33, 44], [2] + list(range(300, 420)), [2] + list(range(500, 627))]
MAX_LOGIT_DIFF = 0.05   # bf16 logits of magnitude ~2: a few ULP
NEAR_TIE = 0.05
SCRIPT = r'''
import json, os, sys
from vllm import LLM, SamplingParams
tp, ckpt, dld = int(sys.argv[1]), sys.argv[2], sys.argv[4]
kvd = sys.argv[5] if len(sys.argv) > 5 else "auto"
nc = {"debug_logits_dir": dld}
kw = dict(model=ckpt, tensor_parallel_size=tp, max_model_len=512, max_num_seqs=1, block_size=32,
          enforce_eager=True, enable_prefix_caching=False, num_gpu_blocks_override=64, skip_tokenizer_init=True,
          kv_cache_dtype=kvd, max_num_batched_tokens=512)
if tp > 1:
    nc["ep_degree"] = 2
    kw["enable_expert_parallel"] = True
kw["additional_config"] = {"neuron_config": nc}
llm = LLM(**kw)
ids = []
for p in json.loads(sys.argv[3]):  # one request at a time: one logits file per step
    o = llm.generate([{"prompt_token_ids": p}], SamplingParams(max_tokens=6, temperature=0, ignore_eos=True),
                     use_tqdm=False)[0]
    ids.append(list(o.outputs[0].token_ids))
print("IDS " + json.dumps(ids))
'''


def _read_steps(d):
    """[step] -> logits row (one request per step)."""
    out = []
    for f in sorted(glob.glob(os.path.join(d, "step_*_dp0.bin")), key=lambda p: int(p.split("step_")[1].split("_")[0])):
        n, V = np.fromfile(f, dtype=np.int64, count=2)
        raw = open(f, "rb").read()[16:]
        out.append(np.frombuffer(raw[16:16 + V * 4], dtype=np.float32).copy())
    return out


def _run(tp, ckpt, env, dld, kv_dtype="auto"):
    os.makedirs(dld, exist_ok=True)
    r = subprocess.run([sys.executable, "-c", SCRIPT, str(tp), ckpt, json.dumps(PROMPTS), dld, kv_dtype], env=env,
                       capture_output=True, text=True, timeout=3000)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("IDS ")]
    assert line, r.stdout[-3000:] + r.stderr[-3000:]
    return json.loads(line[-1][4:]), _read_steps(dld)


@pytest.mark.slow
def test_tp1_vs_tp4_ep(tiny_checkpoint, tmp_path):
    env = dict(os.environ, VLLM_NEURON_CPU_MODE="1", HF_HUB_OFFLINE="1", VLLM_CACHE_ROOT=str(tmp_path / "vc"))
    ids1, lg1 = _run(1, tiny_checkpoint, env, str(tmp_path / "l1"))
    ids4, lg4 = _run(4, tiny_checkpoint, dict(env, ERGO_MOE_EPG="2"), str(tmp_path / "l4"))
    print("TP1", ids1, "\nTP4", ids4)
    # first step of each request = the prefill logits: same input on both sides
    steps_per_req = len(lg1) // len(PROMPTS)
    for r in range(len(PROMPTS)):
        a, b = lg1[r * steps_per_req], lg4[r * steps_per_req]
        assert float(np.abs(a - b).max()) < MAX_LOGIT_DIFF, (r, float(np.abs(a - b).max()))
    for r, (x, y) in enumerate(zip(ids1, ids4)):
        first = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None)
        if first is None:
            continue
        row = lg1[r * steps_per_req + first]
        top2 = np.sort(row)[-2:]
        assert top2[1] - top2[0] <= NEAR_TIE, (r, first, x, y, float(top2[1] - top2[0]))


@pytest.mark.slow
def test_fp8_kv_vs_bf16_kv(tiny_checkpoint, tmp_path):
    """FP8 (e4m3, unit scale, trn2 clamp 240) KV cache vs BF16 KV at TP4 x EP2: prefill logits are identical (the
    prefill attends over the un-quantized K/V of the step), decode logits stay within FP8 rounding, tokens equal up
    to the first near-tie."""
    env = dict(os.environ, VLLM_NEURON_CPU_MODE="1", HF_HUB_OFFLINE="1", VLLM_CACHE_ROOT=str(tmp_path / "vc"),
               ERGO_MOE_EPG="2", NEURON_PLATFORM_TARGET_OVERRIDE="trn2")
    ids_b, lg_b = _run(4, tiny_checkpoint, env, str(tmp_path / "lb"), "auto")
    ids_f, lg_f = _run(4, tiny_checkpoint, env, str(tmp_path / "lf"), "fp8")
    print("BF16", ids_b, "\nFP8 ", ids_f)
    steps = len(lg_b) // len(PROMPTS)
    worst = 0.0
    for r in range(len(PROMPTS)):
        assert float(np.abs(lg_b[r * steps] - lg_f[r * steps]).max()) == 0.0, r  # prefill: same bf16 K/V
        first = next((i for i, (p, q) in enumerate(zip(ids_b[r], ids_f[r])) if p != q), len(ids_b[r]))
        for i in range(1, min(first + 1, steps)):  # decode steps fed the same tokens
            worst = max(worst, float(np.abs(lg_b[r * steps + i] - lg_f[r * steps + i]).max()))
        if first < len(ids_b[r]):
            row = lg_b[r * steps + first]
            top2 = np.sort(row)[-2:]
            assert top2[1] - top2[0] <= NEAR_TIE, (r, first, ids_b[r], ids_f[r], float(top2[1] - top2[0]))
    assert worst < 0.25, worst
