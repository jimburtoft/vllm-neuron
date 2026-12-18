# Amazon Ergo (MXFP4 release) on Trn2

Serve [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo) (`ErgoForCausalLM`, `model_type` `ergo`) with vLLM on
one `trn2.48xlarge` through the `vllm-neuron` plugin, from the **MXFP4 release** (`Amazon-FMR/Ergo`, 626 GB). The
routed experts stay packed (E2M1 values + UE8M0 block scales, ~8.4 GiB per NeuronCore at TP 64) and are dequantized
inside NKI kernels on the GpSimd engine, so the whole 1.1T-parameter model fits on one node.

> **Note:** Contrib models are community contributions and may have limited testing compared to the
> officially-supported models under `vllm_neuron/model/`. The compatibility matrix below records what was tested.
> Another Ergo contrib (`contrib/models/ergo`, MXFP8 checkpoint) may exist in your checkout; see
> [Coexisting with another Ergo contrib](#coexisting-with-another-ergo-contrib).

## Model

| | |
|---|---|
| Architecture | decoder-only MoE, 1.1T parameters, 64 layers, hidden 8192 |
| Attention | 64 Q / 8 KV heads, `head_dim` 128, per-head QK RMSNorm; 3 local layers (RoPE, 512-token sliding window) per global layer (no position embedding) |
| MLP | layer 0 dense ReLU²; layers 1-63: sigmoid top-8 router over 256 non-gated ReLU² experts (`moe_intermediate_size` 4096) with a per-expert output RMSNorm, plus a shared expert |
| Norms | sandwich RMSNorm (4 per layer) with learned residual gates |
| Checkpoint | `Amazon-FMR/Ergo` (MXFP4 routed experts, BF16 everything else). The unmodified `config.json` loads (its `quantization_config` `mxfp4` is handled by this contrib, not by vLLM) |

## Implementation

`src/` (package `ergo_mxfp4_neuron`):

| File | Role |
|---|---|
| `plugin.py` | `vllm.general_plugins` entry point: HF config / tokenizer registration and vLLM model registration |
| `hf_config.py` | minimal `ErgoConfig` + tokenizer mapping for transformers < 5.25 (vLLM 0.32 pins transformers < 5.20) |
| `config.py` | Neuron model config parse (flat and nested RoPE forms) |
| `model.py` | `ErgoForCausalLM`: decoder layers, router, MoE paths, FP8 dense / shared expert, LM head |
| `gemma3_base/` | the sandwich-norm GQA decoder this model builds on: sliding-window KV, decode attention, deferred KV write-back |
| `attention_decode_fp8.py` | the plugin's torch decode-attention fallback with an FP8 / `[out, in]` QKV weight option |
| `kernels/mx_expert.py` | NKI MX expert kernels (below) |
| `kernels/fp8_mlp.py`, `kernels/lm_head.py` | FP8 dense MLP and LM head helpers |

### MoE layout (TP 64, LNC 2)

`ERGO_MOE_EPG=16`: 16 expert groups. Group *g* = the 4 logical NeuronCores of Trn2 device *g* and holds experts
16*g* .. 16*g*+15, each split on the intermediate dimension over those 4 cores (I/4 = 1024 columns per core). Every
cross-core reduction of expert outputs stays inside one device (on-chip links); only one small combine per layer
crosses devices. This is the Trn2 mapping of the EP16 x TP8 layout used for Ergo on Trn3.

- **Decode** (`_forward_epg_decode_grouped`): each core runs only its group's routed experts; the partial outputs are
  reduce-scattered along H inside the device, the per-expert RMSNorm takes the full-H sum of squares (tiny in-device
  all-reduce), and one TP all-reduce of `[2, B, H]` sums the groups and the shared expert.
- **Prefill** (`_forward_epg_blocks`): the step's (token, route) pairs of the group's experts are gathered into
  128-row expert blocks and one kernel call runs each block's expert on its rows only; the output is written in the
  H-split layout of the in-device reduce-scatter.

### NKI MX expert kernels (`kernels/mx_expert.py`)

Trn2 has no MX matmul, so the weights are dequantized in SBUF and multiplied as FP8 / BF16:

- Weights are repacked at load into "x8 records" (`repack_x8`): 20-byte records (a scale word + 4 data words, 32
  E2M1 codes) that the GpSimd **TensorDequantize** instruction (E2M1 -> float8_e5m2, group-8 scale) consumes
  directly. A per-output-column power-of-two offset keeps every block's scale shift inside the instruction's exact
  window (load fails loudly if a column's nonzero scales span more than 26 binades; Ergo's span at most 14).
- `mx_moe_slots_f32` / `mx_moe_slots_hs_bf16`: a runtime loop over a list of routed local experts (decode), with
  either an fp32 or an H-split bf16 output.
- `mx_moe_blocks_hs_bf16`: token-grouped expert blocks (prefill).

The instruction is emitted the way `nki.experimental.dequantize` (nki 0.7 / 0.8) emits it: an inline-asm
TensorDequantize on GpSimd. **`nki.experimental` is not a stable API**; this was verified with nki 0.7.0 / neuronx-cc
2.28 (SDK 2.33) and needs re-verification on other SDKs. The torch twins (`ref_x8_*`) give the same values and run in
CPU mode.

## Usage

```bash
pip install -e .                               # vllm-neuron (this repository)
pip install -e contrib/models/ergo_mxfp4
python contrib/models/ergo_mxfp4/tools/fetch_release.py --out /nvme/ergo-mx --jobs 16   # or huggingface-cli download
```

Serve (one `trn2.48xlarge`; the settings of the measured run below):

```bash
export NEURON_LOGICAL_NC_CONFIG=2               # vllm-neuron 0.32 defaults to LNC 1; this model is tuned for LNC 2
export ERGO_MOE_EPG=16 ERGO_FP8=shared,dense
export NEURON_LIBTORCH_PARALLEL_COMPILE_WORKERS=16 VLLM_NEURON_BARRIER_TIMEOUT=28800
vllm serve /nvme/ergo-mx --served-model-name ergo \
    --tensor-parallel-size 64 --enable-expert-parallel \
    --max-model-len 4096 --max-num-seqs 64 --block-size 32 --no-enable-prefix-caching \
    --max-num-batched-tokens 512 --num-gpu-blocks-override 16384 --gpu-memory-utilization 0.9 \
    --additional-config '{"neuron_config": {"ep_degree": 16, "num_batched_tokens_buckets": [128, 512], "num_seqs_buckets": [1, 4, 8, 16, 32, 64]}}'
```

- `ep_degree` must equal `ERGO_MOE_EPG` (it creates the in-device expert groups).
- `--num-gpu-blocks-override`: the default KV budget plus the compile scratchpad and collective rings overflow 24 GiB
  per core at warmup. 16384 blocks of 32 tokens fit (59 concurrent 4K-token requests). The block count is part of
  the decode graph shapes: changing it recompiles decode.
- Cold compile: ~3.5 h for these buckets (512 NEFFs; set `NEURON_LIBTORCH_PARALLEL_COMPILE_WORKERS`, without it the
  per-rank compiles serialize). Later starts load from `VLLM_CACHE_ROOT` in ~30 min.
- Prefill buckets: 512 measured best. 2048 compiles but is 2.35x slower per token on this design.
- Weight load: the checkpoint directory must hold only the release's `*.safetensors` (vllm-neuron 0.32 opens every
  file in the directory).

## Results (one trn2.48xlarge, TP 64, LNC 2)

Greedy, no speculative decoding, random-token prompts of exact length, fixed-length outputs, >= 60 s per level, zero
failed requests. These numbers were measured on vllm-neuron 0.29 with the same model code (the port to 0.32 changed
imports and the decode-mask call only); a 0.32 hardware re-run is pending.

Peak output throughput (KV-bound at 59 running requests):

| input / output tokens | peak output tok/s | TPOT p50 at peak | c=1 TTFT / TPOT |
|---|---|---|---|
| 128 / 512 | 329 | 163 ms | 0.19 s / 29.4 ms |
| 128 / 128 | 246 | 191 ms | 0.20 s / 29.4 ms |
| 2048 / 512 | 182 | 230 ms | 1.50 s / 29.4 ms |
| 2048 / 128 | 66.5 (29 running) | 261 ms | 1.50 s / 29.6 ms |

Decode inter-token latency at ~1K context: 29.4 / 43.3 / 57.8 ms at batch 1 / 4 / 8.
Time to first token: 0.45 / 2.25 / 6.1 / 11.8 s at 300 / 3K / 8K / 16K prompt tokens.

Accuracy: teacher-forced against a layer-streamed HF BF16 reference on 8 prompts x 60 tokens (`tools/hf_teacher_forced.py`):
463-469 / 480 argmax matches, max logit gap 1.5-4.1 (gaps above 1 only in free-text reasoning preambles). Chat
answers checked ("17 x 23" -> 391, "capital of France" -> Paris).

## Compatibility

| | |
|---|---|
| vLLM / vllm-neuron | 0.32.0 / 0.32.0.1.4.0 (CPU-mode tests); hardware numbers above on 0.29.0.1.2.0 |
| Neuron SDK | 2.33 (hardware); 2.34 not yet verified |
| Instance | `trn2.48xlarge` (TP 64, LNC 2) |
| Python | 3.12 |

Not tested: Trn3, multi-node, speculative decoding, sampling (all runs greedy), contexts above 16K, prefix caching.

## Tests

CPU (no checkpoint, a random tiny model in the release layout):

```bash
VLLM_NEURON_CPU_MODE=1 pytest contrib/models/ergo_mxfp4/test/unit -m "not slow"     # ~15 s
VLLM_NEURON_CPU_MODE=1 pytest contrib/models/ergo_mxfp4/test/unit -m slow           # TP1 vs TP4 x EP2, ~1 min
```

Hardware: `test/integration/test_model.py` (full model, TP 64) compares greedy continuations against a reference file
produced with `tools/hf_teacher_forced.py`.

## Coexisting with another Ergo contrib

The plugin registers `ErgoMxfp4ForCausalLM` (always) and `ErgoForCausalLM` (the checkpoint's name, unless
`ERGO_MXFP4_REGISTER_DEFAULT=0`). With two Ergo contribs installed, the plugin that loads last owns
`ErgoForCausalLM` and the `ergo` HF config key. To pin this one: `ERGO_MXFP4_REGISTER_DEFAULT=0` and
`--hf-overrides '{"architectures": ["ErgoMxfp4ForCausalLM"]}'`.
