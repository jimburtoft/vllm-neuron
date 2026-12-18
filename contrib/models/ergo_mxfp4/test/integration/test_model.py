# SPDX-License-Identifier: Apache-2.0
"""Integration test: full Ergo (MXFP4 release) on one trn2.48xlarge, TP 64, LNC 2.

Greedy continuations of a few prompts are compared with a reference file of HF greedy / teacher-forced results
(``tools/hf_teacher_forced.py`` writes one; set ``ERGO_REF``). A token that differs from the reference is accepted
only when the reference ranks it within ``NEAR_TIE`` nats of its top-1 at that step (near-tie). Without a reference
file the test checks two factual answers.

    export ERGO_CHECKPOINT_PATH=/nvme/ergo-mx NEURON_LOGICAL_NC_CONFIG=2 ERGO_MOE_EPG=16 ERGO_FP8=shared,dense
    pytest contrib/models/ergo_mxfp4/test/integration/test_model.py -m integration -s

The first run compiles for ~1-2 h (two buckets); later runs load from VLLM_CACHE_ROOT.
"""
import json
import os

import pytest

CHECKPOINT_ENV = "ERGO_CHECKPOINT_PATH"
REF_ENV = "ERGO_REF"
NEAR_TIE = 0.5
MAX_NEW = 60


def _llm():
    from vllm import LLM

    if os.environ.get("NEURON_LOGICAL_NC_CONFIG") != "2":
        pytest.fail("set NEURON_LOGICAL_NC_CONFIG=2 (the tested configuration)")
    os.environ.setdefault("ERGO_MOE_EPG", "16")
    return LLM(
        model=os.environ[CHECKPOINT_ENV], tensor_parallel_size=64, enable_expert_parallel=True,
        max_model_len=1024, max_num_seqs=1, block_size=32, enable_prefix_caching=False,
        num_gpu_blocks_override=256, gpu_memory_utilization=0.9, max_num_batched_tokens=128,
        additional_config={"neuron_config": {"ep_degree": int(os.environ["ERGO_MOE_EPG"]),
                                             "num_batched_tokens_buckets": [128], "num_seqs_buckets": [1]}},
    )


@pytest.mark.integration
def test_model_accuracy():
    if CHECKPOINT_ENV not in os.environ:
        pytest.skip(f"set {CHECKPOINT_ENV} to a local copy of Amazon-FMR/Ergo")
    from vllm import SamplingParams

    llm = _llm()
    ref_path = os.environ.get(REF_ENV)
    if not ref_path:
        tok = llm.get_tokenizer()
        qa = [("What is 17 * 23?", "391"), ("What is the capital of France? Answer in one word.", "Paris")]
        for q, want in qa:
            p = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
            out = llm.generate([p], SamplingParams(max_tokens=200, temperature=0), use_tqdm=False)[0]
            assert want in out.outputs[0].text, out.outputs[0].text
        return
    ref = json.load(open(ref_path))
    bad = []
    for i, case in enumerate(ref["cases"]):
        want = case["greedy_ids"][:MAX_NEW]
        out = llm.generate([{"prompt_token_ids": case["prompt_ids"]}],
                           SamplingParams(max_tokens=len(want), temperature=0, ignore_eos=True), use_tqdm=False)[0]
        got = list(out.outputs[0].token_ids)
        first = next((k for k, (a, b) in enumerate(zip(got, want)) if a != b), None)
        if first is None:
            continue
        st = case["steps"][first]
        ids, lg = st["top_ids"], st["top_logits"]
        if got[first] not in ids or lg[0] - lg[ids.index(got[first])] > NEAR_TIE:
            bad.append((i, first, got[first], want[first]))
    assert not bad, bad
