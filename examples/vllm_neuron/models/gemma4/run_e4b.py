# SPDX-License-Identifier: Apache-2.0
"""Offline greedy generation with Gemma4-E4B-it on Trn2 (text decoder only).

Usage:
    python run_e4b.py --tp-size 2
    python run_e4b.py --tp-size 2 --mtp google/gemma-4-E4B-it-assistant

TP 1 needs a KV pool of about 2 GiB (--num-gpu-blocks 8192). See
vllm_neuron/model/gemma4/README.md, section "Gemma4 E4B".
"""

import argparse
import os

from vllm import LLM, SamplingParams

os.environ.setdefault("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "1200")
# The checkpoint has a vision_config, so the platform adds an encoder config.
# The text-only server has no encoder to warm up.
os.environ.setdefault("VLLM_NEURON_SKIP_ENCODER_WARMUP", "1")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-checkpoint", default="google/gemma-4-E4B-it")
    parser.add_argument("--tp-size", type=int, default=2, help="1 or 2")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--num-gpu-blocks",
        type=int,
        default=None,
        help="KV pool override; use 8192 at TP 1",
    )
    parser.add_argument("--mtp", default=None, help="MTP drafter checkpoint")
    parser.add_argument("--num-speculative-tokens", type=int, default=3)
    args = parser.parse_args()

    kwargs = {}
    if args.num_gpu_blocks is not None:
        kwargs["num_gpu_blocks_override"] = args.num_gpu_blocks
    if args.tp_size == 1 and args.num_gpu_blocks is None:
        kwargs["num_gpu_blocks_override"] = 8192
    if args.mtp:
        kwargs["speculative_config"] = {
            "method": "mtp",
            "model": args.mtp,
            "num_speculative_tokens": args.num_speculative_tokens,
        }

    llm = LLM(
        model=args.model_checkpoint,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        tensor_parallel_size=args.tp_size,
        block_size=16,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0},
        additional_config={
            "neuron_config": {
                "quantization": "bf16",
                # 64 is the top_k of the model's generation_config.json.
                "on_device_sampling_config": {"max_top_k": 64},
            }
        },
        **kwargs,
    )

    questions = [
        "What is the capital of France?",
        "Write a Python function that computes the Fibonacci sequence.",
        "Explain in two sentences why the sky is blue.",
        "Count from 1 to 20.",
    ]
    conversations = [[{"role": "user", "content": q}] for q in questions]
    outputs = llm.chat(
        conversations, SamplingParams(max_tokens=args.max_tokens, temperature=0.0)
    )
    for question, output in zip(questions, outputs):
        print(f"Q: {question}\nA: {output.outputs[0].text}\n")


if __name__ == "__main__":
    main()
