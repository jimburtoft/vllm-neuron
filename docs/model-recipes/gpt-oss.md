---
myst:
  html_meta:
    description: "Model recipe for deploying gpt-oss with vLLM on Neuron, including supported checkpoints, feature support, accuracy results, and a link to the end-to-end deployment tutorial for gpt-oss 20B and 120B on Trn3 (MXFP4) or Trn2 (BF16)."
    keywords: "vLLM, Neuron, gpt-oss, gpt-oss-20b, gpt-oss-120b, MoE, MXFP4, model recipe, model card, LLM serving, Trn2, Trn3, Trainium"
    date-modified: "2026-11-06"
---

# GPT-OSS Model Recipe

<!-- Content type: model-card -->
<!-- Jira: NDOC-185 -->

## Introduction

[gpt-oss](https://huggingface.co/openai/gpt-oss-120b) is an open-weight
Mixture-of-Experts (MoE) language model family released by OpenAI, designed for
strong reasoning, tool use, and long-context generation. The published
checkpoints ship with MXFP4-quantized expert weights.

gpt-oss is supported for inference serving with
[vLLM](https://github.com/vllm-project/vllm) using the Neuron SDK on AWS
Trainium2 (`trn2`) and Trainium3 (`trn3`) hardware.

**Compatible model checkpoints:**

| Model | HuggingFace | Hardware | Quantization |
|-------|-------------|----------|--------------|
| gpt-oss-20b | [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | Trn2, Trn3 | BF16 (Trn2), MXFP4 (Trn3) |
| gpt-oss-120b | [openai/gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b) | Trn2, Trn3 | BF16 (Trn2), MXFP4 (Trn3) |

> On Trn3, MXFP4-quantized weights are auto-selected from the published
> checkpoints. On Trn2, both models run in BF16. MXFP4 is Trn3 only.

## Features

Per-model feature availability for gpt-oss. See the
[features guide](../guides/features-guide.md) for configuration details.

| Category | Feature | Status |
|---|---|---|
| **Inputs** | Text | ✅ |
| **Quantization** | MXFP4 weights (Trn3) | ✅ |
| | BF16 weights (Trn2) | ✅ |
| | KV cache FP8 | ✅ |
| **Parallelism** | Tensor parallelism (TP) | ✅ |
| | Data parallelism (DP) | ✅ |
| | Expert parallelism (EP) | ✅ |
| | Pipeline parallelism (PP) | ❌ |
| **Performance** | Continuous batching | ✅ |
| | Segmented prefill | ✅ |
| | Prefix caching (APC) | ✅ |
| | Speculative decoding (EAGLE3) | ✅ |
| | Speculative decoding (P-EAGLE) | ✅ |
| | Disaggregated inference (1P1D / xPyD) | ✅ |
| | Decode megakernel at LNC=1 (Trn3, DI decode, 120B) | ✅ |
| | EAGLE3 with the decode megakernel (Trn3, DI decode, 120B; see [EAGLE3 with the decode megakernel](#eagle3-with-the-decode-megakernel)) | ✅ |
| | On-device sampling (greedy, top-k, top-p) | ✅ |
| **Serving** | Structured outputs / tool calling | ✅ (asynchronous scheduling needs MXFP4, the native route, no speculative decoding, the per-layer decode (`gk_decode: false`), and a batch queue depth of 2; otherwise use `--no-async-scheduling`. See [Structured outputs on MRv2](../guides/features-guide.md#structured-outputs-on-mrv2)) |
| **Compilation** | torch.compile (XLA backend) | ✅ |
| | CPU mode (testing) | ✅ |
| **Runtime** | Model Runner V2 | ✅ (the default, also for the decode megakernel). EAGLE3 with the decode megakernel: MRv2 only |

**Status legend:**

- ✅ Supported: integrated and tested for gpt-oss
- ❌ Not supported: may be considered for future releases

This model runs on [Model Runner V2](../guides/features-guide.md#model-runner-v2) (MRv2) by default. [EAGLE3 with the decode megakernel](#eagle3-with-the-decode-megakernel) runs on MRv2 only.

The [deployment tutorial](../tutorials/tutorial-gpt-oss.md) walks through
deploying gpt-oss 20B and 120B on Trn3 (MXFP4) or Trn2 (BF16) via two paths: a
single-instance server and a disaggregated-inference (separate prefill and
decode) deployment.

### EAGLE3 with the decode megakernel

On the decode server of a disaggregated deployment, the decode megakernel also
verifies EAGLE3 drafts. One kernel runs all decoder layers on the last token and
the draft tokens of each sequence. As an option, one NKI kernel also runs the
whole EAGLE3 draft step. This configuration runs on MRv2 only.

These values are the validated configuration:

| Setting | Validated value |
|---|---|
| Hardware and weights | Trn3, `openai/gpt-oss-120b` with MXFP4 weights |
| Draft model | [RedHatAI/gpt-oss-120b-speculator.eagle3](https://huggingface.co/RedHatAI/gpt-oss-120b-speculator.eagle3), `num_speculative_tokens` 3 |
| Deployment | Six prefill replicas and one decode server (6P1D) on two Trn3 instances, as in the [8K/1K tutorial](../tutorials/tutorial-gpt-oss-120b-8k1k-trn3.md) |
| Decode server | TP8 DP16 EP128 at `NEURON_LOGICAL_NC_CONFIG=1`, `--max-num-seqs 8`, `num_seqs_buckets: [8]`, `embedding_dp_size: 1`, and `lm_head_dp_size: 16` |
| Prefill replicas | TP4 DP1 EP2 at `NEURON_LOGICAL_NC_CONFIG=2`, with the same EAGLE3 draft model |
| KV cache | Packed FP8 on both roles: `--kv-cache-dtype fp8 --block-size 128` and `neuron_config.fp8_packed_kv` |
| Shape | 8,192 input tokens and 1,024 output tokens, `--max-model-len 10240` |
| Compile route | `VLLM_NEURON_BACKEND=neuron_native` |
| `rejection_sample_method` | `standard` (the default) or `synthetic` |

Set this configuration for the EAGLE3 servers. A decode server that does not
meet a requirement of the decode megakernel uses the per-layer decode. With
`neuron_config.gk_decode: true`, it stops at startup and gives the reason.

- Set `VLLM_USE_V2_MODEL_RUNNER=1` on the decode server. Without it, the decode
  server uses the per-layer decode. The prefill replicas use MRv2 by default.
- Keep `neuron_config.gk_variant` unset on the decode server, or set it to
  `c128`. The `c512` and `c1024` decode megakernels have no form that verifies
  drafts.
- Keep `num_speculative_tokens` 3 and the packed FP8 KV cache on the decode
  server. The decode megakernel verifies drafts only in this validated setup.
- Set `VLLM_NEURON_DRAFT_GIGA_KERNEL=1` on the decode server to run the draft
  step as one kernel. The kernel is off by default. Keep it off on the prefill
  replicas. No prefill step uses the kernel, and the flag makes the PyTorch
  draft slower.
- Set `VLLM_NEURON_NIXL_PROGRESS_THREAD_DELAY_US=1000` on the decode server.
  The prefill replicas use 250.
- Set `VLLM_NEURON_RESERVED_HEADROOM_GIB=12.04` on the decode server.
- Set `VLLM_NEURON_RESERVED_HEADROOM_GIB=15.5` and
  `VLLM_NEURON_MIN_KV_BUDGET_GIB=0.5` on each prefill replica. On MRv2, this
  headroom gives a prefill KV budget of 0.70 GiB. This is less than the default
  minimum of 1.0 GiB. These two values are temporary. They change when the KV
  budget of MRv2 counts the draft weights correctly.
- The DMA-order schedule applies only to the decode graph without drafts.
  Unset `VLLM_NEURON_MEGA_DMA_ORDER_CONSTRAINTS_FILE` and
  `VLLM_NEURON_MEGA_DMA_ORDER_DERIVE` on the decode server. The `run_decode.sh`
  script of the 8K/1K tutorial sets the schedule file.

MRv2 also accepts drafts at fixed synthetic rates. Use this to benchmark at a
known acceptance length. Add `"rejection_sample_method": "synthetic"` to
`--speculative-config`. Also add `synthetic_acceptance_length` or
`synthetic_acceptance_rates`. For example, set
`"synthetic_acceptance_length": 2.44`. MRv2 does not support other rejection
methods.

**Known limitations:**

- **The prefill replicas give a higher time to first token (TTFT).** The cause
  in the prefill step is not known.
- **At partial load, the time per output token (TPOT) is higher.** The padding
  rows of the decode batch cause the higher TPOT. At 32 concurrent requests, 96
  of the 128 rows of the decode batch are padding. All padding rows have the
  same input, so they route to the same experts. The ranks of these experts then
  set the time of each verify step. This limitation stays until the expert
  router ignores the padding rows.

## Trn2 performance options (GPT-OSS-20B, trn2.3xlarge)

The published checkpoints load with no `--hf-overrides`. Run TP=4 at **LNC=2**: set
`NEURON_LOGICAL_NC_CONFIG=2` (the release default is LNC=1, where TP=4 puts two cores on each HBM
bank and the FP8 model does not fit). Instances without EFA log a warning and continue.

| `neuron_config` option | Effect on Trn2 |
|---|---|
| `"quantization": "fp8"` | Requantizes the MXFP4 experts to FP8 E4M3 (power-of-two row scales, exact). Decode reads half the expert bytes. **Needs the companion NKI Library branch below**: the bundled NKI Library applies the per-channel FP8 down-projection scales to the wrong columns when the batch rounds up to the 64-request decode graph (GSM8K 0.008 at 64 concurrent requests). |
| `"gpt_oss_fp8_prefill": "auto"` (default) \| `"fp8"` \| `"bf16_copy"` | With FP8: `auto` runs prefill from the FP8 experts when the NKI Library has FP8 prefill (`FP8_DIRECT_MATMUL`, `SUPPORTS_GATE_UP_MAJOR`), else keeps a BF16 expert copy for prefill and caps `gpu_memory_utilization` at 0.80. |
| `"decode_context_length_buckets": [1024, 2048, 4096, 7168]` | Decode graphs at several context lengths, so short requests do not pay for `max_model_len`. |
| `"num_batched_tokens_buckets": [128, 256, 512, 1024, 2048]` | Smaller prefill graphs for short prompts; the last entry equals `max_num_batched_tokens`. |
| `"on_device_sampling_config": {"all_greedy": true}` | Greedy-only serving skips the general sampler. |

Companion NKI Library (FP8 fixes, gate/up-major FP8 layout, FP8 prefill, hybrid prefill MoE):
`pip install "git+https://github.com/jimburtoft/nki-library.git@gptoss-trn2-perf-2.34"`, then clear
the compile caches.

Recommended starting point (`NEURON_LOGICAL_NC_CONFIG=2`):

```bash
vllm serve openai/gpt-oss-20b --tensor-parallel-size 4 --max-model-len 8192 \
  --max-num-batched-tokens 2048 --max-num-seqs 64 --block-size 128 --no-enable-prefix-caching \
  --additional-config '{"neuron_config": {"quantization": "fp8",
      "num_batched_tokens_buckets": [128, 256, 512, 1024, 2048],
      "decode_context_length_buckets": [1024, 2048, 4096, 7168],
      "on_device_sampling_config": {"all_greedy": true}}}'
```

Measured on trn2.3xlarge with SDK 2.34 (vllm-neuron 0.32.0.1.3.0, Model Runner V2; re-checked within 2 % on the
`Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203` DLAMI), random
prompts, 128 output tokens, output tokens/s (decode step p50):

| Prompt tokens, concurrency | release BF16 | FP8 + NKI Library branch | |
|---|---:|---:|---:|
| 128, 16 | 345 (39.5 ms) | 668 (21.0 ms) | 1.93x |
| 128, 64 | 664 (69.9 ms) | 1,317 (37.4 ms) | 1.98x |
| 512, 16 | 325 (40.9 ms) | 616 (21.9 ms) | 1.90x |
| 512, 64 | 593 (75.6 ms) | 1,133 (41.3 ms) | 1.91x |
| 4,000, 16 | 181 (60.0 ms) | 300 (35.5 ms) | 1.66x |
| 4,000, 64 | 241 (156.5 ms) | 384 (98.6 ms) | 1.59x |

GSM8K-CoT (250 questions, 64 concurrent): 0.896 (release BF16: 0.876). Model Runner V1 (`VLLM_USE_V2_MODEL_RUNNER=0`)
measures the same within 1 %. Every component can be switched back with
an environment variable or `neuron_config` key; see the top of `vllm_neuron/model/gpt_oss/model_bf16.py`.

### Packed prefill for short prompts (opt-in)

`VLLM_NEURON_MAX_PREFILLS_PER_BATCH=16` lets one prefill step carry several whole, fresh prompts (up to the largest
prefill bucket), on Model Runner V2 and V1, next to segmented prefill and prefix caching: a step of fresh prompts
without a prefix-cache hit runs a packed full-prefill graph, and a chunk of a long prompt or a cache hit runs the
segmented graph alone. Attention stays per prompt. Output tokens/s with FP8: 64-token prompts 828 / 2,140 at 16 / 64
concurrent requests (679 / 1,349 without; time to first token 141 / 351 ms vs 371 / 1,399 ms); 512-token prompts
703 / 1,488 (616 / 1,133). With prefix caching on as well: 828 / 2,148 and 705 / 1,430. Prompts longer than the largest bucket are unchanged. Knobs:
`VLLM_NEURON_PACKED_PREFILL_MAX_TOKENS`, `VLLM_NEURON_PACKED_PREFILL_MIXED=0`, `VLLM_NEURON_PACKED_PREFILL_SPEC=0`.

### EAGLE3 speculative decoding (Trn2)

Add `--max-model-len 4096 --max-num-seqs 16`, `"num_seqs_buckets": [1, 4, 16]`,
`"decode_context_length_buckets": [1024, 2048]` and
`--speculative-config '{"method": "eagle3", "model": "RedHatAI/gpt-oss-20b-speculator.eagle3", "num_speculative_tokens": 1}'`.
Chat prompts, 256 output tokens, FP8: 225 / 420 / 959 tokens/s at 1 / 4 / 16 concurrent requests, acceptance
0.68-0.69, GSM8K 0.896. With packed prefill (`VLLM_NEURON_MAX_PREFILLS_PER_BATCH=8`): 227 / 372 / 1,045, no hang
in 7 starts.
The release build fails to compile EAGLE3 on GPT-OSS at TP=4 LNC=2 (`NCC_INKI016 Cannot resize cache blocks for
block KV` in the decode mask of the verify graph at 4 rows); this branch sizes the sliding-window block table for
the speculative-decoding row buckets.

### Packed FP8 KV cache for long requests (opt-in)

Add `--kv-cache-dtype fp8` and `"fp8_packed_kv": true`. KV cache 1,511,925 tokens (2x the BF16 cache) at the same
speed: 620 / 1,155 tokens/s at 512-token prompts and 306 / 394 at 4,000-token prompts (16 / 64 concurrent),
GSM8K 0.864. With EAGLE3 and packed prefill: 219 / 420 / 1,022 tokens/s, GSM8K 0.892. It helps when the BF16 cache cannot hold every running request. With `--max-num-seqs 128`, 6,000-token prompts and 1,024 output tokens: 882 / 1,122 / 1,196 tokens/s at 32 / 64 /
128 concurrent requests (BF16 cache: 789 / 966 / 789), and 128 requests beat 64 at short prompts too (1,426 vs 1,323).

## Trn3 performance options

On Trn3 the model runs the published MXFP4 checkpoint natively (`model_mxfp4.py`, MX
matmul kernels); no `quantization` setting is needed. Use `tensor_parallel_size=8`: the
MXFP4 weight loaders reject TP=4 (per-rank intermediate size 768 is not a multiple of 512).
Don't set `quantization="fp8"` on Trn3: MXFP4 at TP=8 is faster, and FP8 at TP=8 runs with the
BF16 prefill copy (see `gpt_oss_fp8_prefill` above).

Changes on this branch for the MXFP4 path:
- segmented prefill writes only the new token slots into the paged KV cache
  (`GPTOSS_MX_KV_WRITE=kernel` restores the in-kernel write, whose wrapper copies the
  whole cache per layer);
- prefill padding tokens get no MoE blocks (`GPTOSS_MASK_PAD_ROUTE`);
- decode compiles at `-O3` (`GPTOSS_DECODE_OPT`).

Recommended starting point (one Trn3 instance, 8 logical cores at LNC=2;
`NEURON_LOGICAL_NC_CONFIG=2`):

```python
LLM(model="openai/gpt-oss-20b", tensor_parallel_size=8, max_model_len=8192,
    block_size=128, max_num_batched_tokens=2048, enable_prefix_caching=False,
    additional_config={"neuron_config": {
        "num_batched_tokens_buckets": [128, 256, 512, 1024, 2048],
        "decode_context_length_buckets": [1024, 2048, 4096, 7168],
        "on_device_sampling_config": {"all_greedy": True}}})
```

`num_batched_tokens_buckets` compiles smaller prefill graphs, so short prompts do not pay
for the full 2048-token chunk. Each entry must be a multiple of 128 and the last must equal
`max_num_batched_tokens`. Leave `VLLM_NEURON_BACKEND` unset and do not pass
`--optimization-level`.

Measured on one Trn3 instance (2 devices, TP=8, LNC=2), SDK 2.34 (vllm-neuron 0.32.0.1.3.0), offline, greedy:

| | time to first token, 128 / 512 / 2,048 / 4,096 tokens | decode step, batch 1 / 8 / 32 |
|---|---|---|
| 2.34 release plugin (with `--hf-overrides`) | 22.5 / 34.3 / 74.3 / 146.8 ms | 3.01 / 11.71 / 12.04 ms |
| this branch | 22.2 / 33.3 / 73.8 / 144.9 ms | 2.99 / 11.71 / 12.04 ms |

On SDK 2.34 the release plugin is as fast as this branch on Trn3, and greedy outputs are identical. On SDK 2.33 this
branch was 4x faster on time to first token. On Trn3 the branch is needed only to load the published checkpoint without
`--hf-overrides '{"quantization_config": {}}'`.

## Accuracy Evaluation

Accuracy measured on real hardware with **MXFP4** weights (Trn3), medium
reasoning effort.

| Benchmark | gpt-oss-120b (MXFP4) |
|-----------|:--------------------:|
| GSM8K-CoT | 88.8% |
| AIME25 (avg@8, medium) | 78.75% |
| GPQA-diamond (medium) | 72.22% |

## Tutorials

- [Tutorial: Deploy gpt-oss with vLLM Neuron](../tutorials/tutorial-gpt-oss.md)
  — End-to-end single-instance and disaggregated-inference deployment recipe for
  gpt-oss 20B and 120B.
- [Prefix caching benchmark tutorial](../tutorials/tutorial-prefix-caching-gpt-oss-benchmarking.md)
  — Benchmark prefix caching with gpt-oss across open-source datasets.
- [High-performance GPT-OSS 120B implementation for 8K/1K serving on Trn3](../tutorials/tutorial-gpt-oss-120b-8k1k-trn3.md)
  — The 6P1D configuration on two Trn3 instances with the decode megakernel,
  and the scripts that run it and its benchmark.
