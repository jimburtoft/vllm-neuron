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

- **Decode, small batch** (`_forward_epg_decode_grouped`, < 16 rows): each core runs only its group's routed
  experts over the batch; the partial outputs are reduce-scattered along H inside the device, the per-expert RMSNorm
  takes the full-H sum of squares (tiny in-device all-reduce), and one TP all-reduce of `[2, B, H]` sums the groups
  and the shared expert.
- **Decode, large batch** (`_forward_epg_decode_pairs`, >= `ERGO_EPG_DEC_PAIRS_MIN_T` = 16 rows): the group's routed
  (token, route) pairs (~B x 8 / 16 of them) are gathered into one 128-row tile; `mx_moe_pairs_hs_f32` runs each routed
  expert over the tile with h masked to the expert's own rows and accumulates the down projection across experts in
  SBUF, so one `[128, H]` output (not `[16, B, H]`) goes through the reduce-scatter, norm and a one-hot combine.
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
- `mx_moe_pairs_hs_f32`: pair-tile decode (cross-expert accumulation in SBUF).
- `mx_moe_pairs_gd_hs_f32` / `mx_moe_blocks_fp8_hs_bf16` (opt-in, `ERGO_DOWN_FP8=1`): ReLU^2 row skip in the down
  projection, see below.

The instruction is emitted the way `nki.experimental.dequantize` (nki 0.7 / 0.8) emits it: an inline-asm
TensorDequantize on GpSimd. **`nki.experimental` is not a stable API**; this was verified on hardware with nki
0.7.0 / neuronx-cc 2.28 (SDK 2.33) and nki 0.8.0 / neuronx-cc 2.29 (SDK 2.34), and needs re-verification on other
SDKs. The torch twins (`ref_x8_*`) give the same values and run in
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
- For more concurrent requests use the FP8 KV cache ([below](#fp8-kv-cache)).
- Prefill buckets: 512 measured best. 2048 compiles but is 2.35x slower per token on this design.
- Weight load: the checkpoint directory must hold only the release's `*.safetensors` (vllm-neuron 0.32 opens every
  file in the directory).

## Results (one trn2.48xlarge, TP 64, LNC 2)

vllm-neuron 0.32.0.1.3.0 on the SDK 2.34 DLAMI, this folder as committed. Greedy, no speculative decoding (see [DSpark](#speculative-decoding-dspark)),
random-token prompts of exact length, fixed-length outputs, >= 60 s per level, zero failed requests
(`serve_bench`).

**FP8 KV cache** (`--kv-cache-dtype fp8`, 32768 blocks = 126 concurrent at 2K context, single-step prefill),
pair-space decode MoE (default from 16 decode rows):

| input / output tokens | c=1 | 8 | 32 | 64 | 128 | 256 | TPOT p50 at peak | c=1 TTFT / TPOT |
|---|---|---|---|---|---|---|---|---|
| 128 / 512 | 33 | 125 | 296 | 423 | 606 | **620** (126 running) | 172 ms | 0.20 s / 30.0 ms |
| 1024 / 512 | 30 | 89 | 148 | 174 | 196 | **198** (126 running) | 384 ms | 1.96 s / 30.0 ms |

**BF16 KV cache** (16384 blocks = 59 concurrent at 4K context, grouped decode MoE): 128 / 512 gives
33 / 126 / 249 / 285 / **295** tok/s at c = 1 / 8 / 32 / 64 / 128 (59 running).

Decode step time vs batch (FP8 KV, 128-token context, median inter-token latency):

| decode batch | 1 | 16 | 32 | 64 | 126 |
|---|---|---|---|---|---|
| grouped decode MoE | 30.0 ms | 84 | 123 | 184 | 305 |
| pair-space decode MoE (default) | 30.0 ms | 84 | 97 | 127 | **150** |
| decode tok/s (pair-space) | 33 | 191 | 329 | 505 | **840** |

Decode inter-token latency at ~1K context, batch 1 / 4 / 8: 29.8 / 45.7 / 59.9 ms (FP8 KV), 30.0 / 47.0 / 61.0 ms
(BF16 KV). Time to first token: 0.41 s (300 tokens), 1.94 s (1.8K tokens) with FP8 KV; 0.43 / 2.18 s at 300 / 3K
with BF16 KV.

Accuracy: teacher-forced against a layer-streamed HF BF16 reference on 8 prompts x 60 tokens
(`tools/hf_teacher_forced.py`, the engine's greedy continuation scored token by token):

| KV cache | argmax matches | max logit gap |
|---|---|---|
| BF16 | 458 / 480 | 3.02 |
| FP8 (e4m3) | 453 / 480 | 5.53 |

Every mismatch is in a free-text reasoning preamble (where near-ties are common); the deterministic prompts
(counting, code, a pangram) match exactly with both caches. Chat answers checked with both caches ("17 x 23" -> 391,
"capital of France" -> Paris).

### Long context (max-model-len 8192)

Recommended: packed FP8 KV (`"fp8_packed_kv": true` in `neuron_config`, `--kv-cache-dtype fp8`) with
`--max-num-batched-tokens 1024` (segmented prefill), prefill buckets `[512, 1024]`, 32768 blocks: vLLM reports 65
concurrent 8k sequences (BF16 KV: 23). The segmented prefill reads a compact BF16 copy of the step's blocks
(`GEMMA3_PACKED_SEG_COMPACT=1`, default: the packed segmented kernel read gave wrong output on trn2), decode uses
the stock kernel on the packed cache, and the sliding-window decode table is rounded to 1024 tokens so the packed
kernel applies. (An unpacked FP8 cache needs single-step prefill, and the 8192-token prefill graph does not fit.)

Chat prompts (long code excerpts), 1024 output tokens, output tok/s:

| total context (in / out) | c=1 (TTFT / TPOT) | c=8 | c=16 | c=32 | peak | BF16 KV c=1 / peak (23 running) |
|---|---|---|---|---|---|---|
| 2k (1000 / 1024) | 34.8 (0.87 s / 27.9 ms) | 116.6 | 165.1 | 259.4 | **358.9** (64 running) | 30.8 / 161.8 |
| 4k (3000 / 1024) | 32.9 (2.56 s / 28.0 ms) | 98.0 | 130.3 | 182.5 | **226.4** | 29.1 / 124.4 |
| 8k (7000 / 1024) | 29.6 (5.94 s / 28.0 ms) | 74.2 | 91.5 | 114.3 | **130.0** | 26.2 / 85.0 |

`--max-num-seqs 64`: more does not help, because each request reserves full-context blocks at admission.

### FP8 KV cache

```bash
vllm serve /nvme/ergo-mx ... --kv-cache-dtype fp8 --max-model-len 2048 --max-num-batched-tokens 2048 \
    --max-num-seqs 128 --num-gpu-blocks-override 32768 \
    --additional-config '{"neuron_config": {"ep_degree": 16, "num_batched_tokens_buckets": [128, 512, 2048], "num_seqs_buckets": [1, 4, 8, 16, 32, 64, 128]}}'
```

- e4m3 with unit per-tensor K/V scales (the checkpoint has no KV scales). Measured K / V magnitudes of the release
  stay far inside the +-240 range Trn2 uses for e4m3 (layer 0: |K| <= 8.7 after the QK RMSNorm, |V| <= 18).
- vllm-neuron turns segmented (chunked) prefill off for an unpacked FP8 cache, so every prompt must prefill in one
  step: `--max-num-batched-tokens` >= `--max-model-len`, and the prefill buckets must reach it. The model refuses a
  chunked configuration with an error instead of attending to each chunk alone.
- Cold compile ~3.5 h for these buckets (640 NEFFs).

### Speculative decoding (DSpark)

The release's DSpark draft (`Amazon-FMR/Ergo-dspark`: 5 dense layers, 8-token draft block, Markov head) runs through
vllm-neuron's V1 DFlash speculator; the plugin registers the draft (`src/dspark.py`).

```bash
vllm serve /nvme/ergo-mx ... --kv-cache-dtype fp8 --max-model-len 2048 --max-num-batched-tokens 2048 \
    --max-num-seqs 32 --num-gpu-blocks-override 12288 \
    --speculative-config '{"method": "dflash", "model": "/nvme/ergo-dspark", "num_speculative_tokens": 7}' \
    --additional-config '{"neuron_config": {"ep_degree": 16, "num_batched_tokens_buckets": [128, 512, 2048], "num_seqs_buckets": [1, 4, 8, 16, 32]}}'
```

- `method` is `dflash` (vllm-neuron 0.32 has no `dspark` method); `num_speculative_tokens` must be 7 (block size - 1).
- Keep the hybrid KV manager (the default). The DFlash proposer needs every draft layer in one KV group; with Ergo's
  3:1 sliding:global pattern vLLM puts the 5 draft layers with the 16 global layers, so the check holds. With
  `--disable-hybrid-kv-cache-manager` all 69 layers keep full-context KV and only 4096 blocks fit.
- `--max-num-seqs` at most 32: vllm-neuron's DFlash verifies at most 256 tokens per step (32 x 8).
- FP8 KV: the draft's V projections reach 1e4 (past e4m3), so each draft layer gets a power-of-two V scale derived
  from the checkpoint; K (RMS-normed) uses a unit scale.
- Sampling works (`temperature`, `top_p`): a draft token is accepted when it equals the target's sampled token, which
  keeps the target distribution exactly with a greedy draft. Per-request `seed` is not supported by the on-device
  sampler (with or without speculative decoding).

16 chat prompts (natural EOS, max 256 tokens), FP8 KV, same prompts without and with DSpark (greedy):

| concurrent requests | 1 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| per-request tok/s, no spec | 33.8 | 20.4 | 16.6 | 12.0 | |
| per-request tok/s, DSpark | **88-100** | 44.6 | 32.9 | 25.7 | 12.6 |
| total tok/s, no spec | 31.5 | 49.9 | 87.0 | 125.6 | |
| total tok/s, DSpark | **74-83** | 96.8 | 149.1 | 228.3 | 240.4 |
| DSpark acceptance length (1 + accepted / draft) | 5.2-5.9 | 4.24 | 4.07 | 4.36 | 4.17 |

(DSpark at 1 request: two runs, 4096 blocks without the hybrid manager / 12288 with it.) With sampling
(`top_p` 0.95) acceptance length stays ~4: T 0.7 gives 76 / 159 / 224 tok/s at 1 (per request) / 8 / 16, T 1.0 gives
71 / 143 / 219. DSpark helps most at low concurrency. At 32 concurrent it gains little over 16, and plain decode on
the fixed-length benchmark above reaches 296 tok/s at 32 and 620 tok/s at 126 concurrent: for throughput at high
concurrency, serve without speculative decoding.

### ReLU^2 row skip in the down projection (`ERGO_DOWN_FP8=1`, opt-in)

Ergo's experts apply ReLU^2 before the down projection, so most of its inputs are exactly zero. Measured on chat
decode (`tools/relu2_sparsity.py`, all 63 MoE layers): 88.8 % zeros, and per expert and TP rank the union of
nonzero channels over its routes is 11 % of the rows at batch 1, 15 % at 16, 29 % at 126. The idea follows the
vLLM GPU work on Ergo's activation sparsity (vLLM blog, 2026-12-22).

- Down weights are loaded as float8_e5m2 rows with one power-of-two scale per expert (`repack_down_fp8`; exact
  for every expert of the release: an MXFP4 value has at most 2 significant bits).
- Decode (`mx_moe_pairs_gd_hs_f32`): per expert, column sums of h give the active channels
  (`nonzero_with_count`); 128-row passes gather only those rows of W (and of h^T) with indirect DMA. The pass
  count is equalized across the two LNC programs (`nki.lnc.core_barrier`): the programs of one core must take the
  same runtime control flow.
- Prefill (`mx_moe_blocks_fp8_hs_bf16`): the same fp8 rows, dense.
- Cost: +2.95 GiB/rank of weights (14.66 vs 11.71 GiB used before KV), so the 126-concurrent / 32768-block
  throughput config does not fit. It is a mode for up to ~32 concurrent requests at 2K context. At 8K context it
  halves the KV cache (11 instead of 23 concurrent) and lowers peak throughput 20-27 %.

FP8 KV, 12288 blocks, `--max-num-seqs 32` (same instance as the tables above):

| concurrent | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| decode step, default (ms) | 29.8 | | 47.3 | 60.8 | 83.7 | 97.2 |
| decode step, `ERGO_DOWN_FP8=1` (ms) | 31.0 | | 44.6 | 56.7 | **69.9** | 94.8 |
| 128/512 tok/s, default | 33.2 | 43.3 | 81.8 | 125.5 | 178.0 | 295.6 |
| 128/512 tok/s, `ERGO_DOWN_FP8=1` | 31.8 | 46.2 | 87.1 | 133.8 | **209.3** | 306.2 |

Accuracy (HF teacher-forced, 8 prompts x 60 tokens): 467 / 480 at batch 1, 461 / 480 with 32 concurrent
(default: 453 / 480 and 462 / 480).

DSpark at max-model-len 8192 with packed FP8 KV (as above, 16384 blocks, `--max-num-seqs 16`, decode buckets up to
16), same chat prompts:

| total context | c=1 tok/s (TPOT) | c=4 | c=8 | c=16 (peak) | no spec: c=1 / peak |
|---|---|---|---|---|---|
| 2k | **67.4** (14.1 ms) | 135.0 | 183.7 | 282.7 | 34.8 / 358.9 |
| 4k | **53.8** (16.1 ms) | 107.4 | 137.9 | 184.5 | 32.9 / 226.4 |
| 8k | **45.1** (16.7 ms) | 76.7 | 92.5 | 113.0 | 29.6 / 130.0 |

DSpark doubles the single-request speed; at 32 concurrent its 256-row verify step doubles the step time, so for
throughput serve without speculative decoding. Long prompts prefill in several chunks here: the plugin ends every
non-final chunk on a KV block (`prefill_chunk_align.py`). vLLM reserves `num_speculative_tokens` slots of the step
budget for the drafter, so chunks would otherwise be 2041 tokens long and the next chunk would start off a block,
which segmented attention does not support (wrong output).

## Compatibility

| | |
|---|---|
| vLLM / vllm-neuron | 0.32.0 / 0.32.0.1.3.0 (hardware, SDK 2.34 DLAMI) and 0.32.0.1.4.0 (CPU-mode tests) |
| Neuron SDK | 2.34 (neuronx-cc 2.29.16866, nki 0.8.0); earlier runs on 2.33 |
| Instance | `trn2.48xlarge` (TP 64, LNC 2) |
| Python | 3.12 |

Not tested: Trn3, multi-node, sampling without speculative decoding, contexts above 16K, prefix caching,
packed FP8 KV (`fp8_packed_kv`), FP8 KV with chunked prefill.

vllm-neuron 0.32 rounds the trimmed sliding-window decode block table to 128 tokens; at LNC 2 Ergo's 512-token window
then fails to compile (`NCC_INKI016`, vllm-neuron issue #307). The plugin rounds it to `lnc * 128`
(`src/swa_lnc_rounding.py`, opt-out `ERGO_MXFP4_SWA_LNC_ROUNDING=0` once the plugin has the fix).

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
