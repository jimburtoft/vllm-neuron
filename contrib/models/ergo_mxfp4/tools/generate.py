#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run vLLM (Neuron plugin) greedy on reference prompts and compare token ids.

  VLLM_NEURON_CPU_MODE=1 python generate.py --model /tmp/ergo-tiny --ref ref_tiny.json --tp 1
  (on trn2.48xlarge) python generate.py --model /nvme/ergo-mx --ref ref.json --tp 64 --ep --ep-degree 16

Reports, per prompt, the first divergence step and the HF top-k rank / logit gap of the vLLM
token at that step (a near-tie divergence has a tiny gap).
"""

import argparse
import json
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--ep", action="store_true")
    ap.add_argument("--max-model-len", type=int, default=256)
    ap.add_argument("--max-num-seqs", type=int, default=1)
    ap.add_argument("--block-size", type=int, default=32)
    ap.add_argument("--enforce-eager", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--num-blocks", type=int, default=64)
    ap.add_argument("--prompts-only", action="store_true", help="ref has prompts only: just generate and save")
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--buckets", default=None, help="comma list of num_batched_tokens buckets")
    ap.add_argument("--ep-degree", type=int, default=0, help="neuron_config ep_degree (EPG grouped prefill)")
    ap.add_argument("--batch", type=int, default=0, help="if >0: submit all prompts at once (max_num_seqs=batch) and report throughput")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams

    ref = json.load(open(a.ref))
    n_new = ref["new_tokens"]
    kw = dict(
        model=a.model,
        tensor_parallel_size=a.tp,
        max_model_len=a.max_model_len,
        max_num_seqs=a.max_num_seqs,
        block_size=a.block_size,
        enable_prefix_caching=False,
        enable_expert_parallel=a.ep,
        enforce_eager=a.enforce_eager,
        num_gpu_blocks_override=a.num_blocks,
        gpu_memory_utilization=a.gpu_mem,
        max_num_batched_tokens=int(a.buckets.split(",")[-1]) if a.buckets else None,
        additional_config={"neuron_config": {"num_batched_tokens_buckets": [int(x) for x in a.buckets.split(",")]}} if a.buckets else None,
    )
    if a.ep_degree:
        ac = kw.get("additional_config") or {"neuron_config": {}}
        ac["neuron_config"]["ep_degree"] = a.ep_degree
        kw["additional_config"] = ac
    kw = {k: v for k, v in kw.items() if v is not None}
    t0 = time.time()
    llm = LLM(**kw)
    print(f"engine up in {time.time() - t0:.0f}s", flush=True)
    if a.batch:
        sp = SamplingParams(temperature=0.0, max_tokens=n_new, ignore_eos=True)
        reqs = [{"prompt_token_ids": c["prompt_ids"]} for c in ref["cases"]] * ((a.batch + len(ref["cases"]) - 1) // len(ref["cases"]))
        reqs = reqs[:a.batch]
        llm.generate(reqs, sp, use_tqdm=False)
        t0 = time.time(); outs = llm.generate(reqs, sp, use_tqdm=False); dt = time.time() - t0
        ntok = sum(len(o.outputs[0].token_ids) for o in outs)
        print("BATCH", json.dumps({"batch": a.batch, "tokens": ntok, "sec": round(dt, 2), "tok_s": round(ntok / dt, 1),
                                   "ms_per_step": round(1e3 * dt / n_new, 1)}), flush=True)
        return
    sp = SamplingParams(temperature=0.0, max_tokens=n_new, ignore_eos=True, logprobs=None)
    res = []
    total_match = 0
    for c in ref["cases"]:
        t1 = time.time()
        out = llm.generate([{"prompt_token_ids": c["prompt_ids"]}], sp, use_tqdm=False)[0]
        got = list(out.outputs[0].token_ids)
        want = c.get("greedy_ids") or got
        first = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), None)
        info = {"n_prompt": len(c["prompt_ids"]), "vllm_ids": got, "text": llm.get_tokenizer().decode(got), "match_prefix": first if first is not None else len(want),
                "of": len(want), "sec": round(time.time() - t1, 2)}
        if first is not None:
            st = c["steps"][first] if c.get("steps") else {"top_ids": [-1], "top_logits": [0.0]}
            ids, lg = st["top_ids"], st["top_logits"]
            info["hf_top1"] = ids[0]
            info["vllm_tok"] = got[first]
            if got[first] in ids:
                r = ids.index(got[first])
                info["hf_rank_of_vllm_tok"] = r
                info["hf_gap"] = round(lg[0] - lg[r], 5)
            else:
                info["hf_rank_of_vllm_tok"] = ">topk"
        total_match += info["match_prefix"] == info["of"]
        res.append(info)
        print(json.dumps({k: v for k, v in info.items() if k != "vllm_ids"})[:600], flush=True)
    summary = {"model": a.model, "tp": a.tp, "ep": a.ep, "full_match": f"{total_match}/{len(ref['cases'])}",
               "cases": res}
    print("SUMMARY", json.dumps(summary))
    if a.out:
        json.dump(summary, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
