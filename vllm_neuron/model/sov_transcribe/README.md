# SOV-Transcribe-1 on AWS Trainium2

[SOV-Transcribe-1](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Transcribe-1) is an audio transcription
model: a Whisper large-v3 audio encoder (32 layers, 128 mel bins), a 2-layer projector (375 audio tokens per 30-second
window), and a Gemma 4 26B-A4B mixture-of-experts text decoder (30 layers, hidden size 2816, 128 experts, top-8). It
transcribes up to 30 minutes of audio. This folder serves it with vLLM on one Trainium2 device (TP=4, logical NeuronCore
config 2), with the [SOV-Transcribe-1-DFlash](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Transcribe-1-DFlash)
block-diffusion draft for speculative decoding.

| Component | Where |
|---|---|
| Audio encoder, projector, processor, factory | `vllm_neuron/model/sov_transcribe/` |
| Gemma 4 MoE decoder (dedup expert decode kernel, item-loop prefill kernel, vendored attention_tkg) | `vllm_neuron/model/gemma4/`, `vllm_neuron/functional/moe/` |
| DFlash draft (Qwen3 architecture, 5 layers, block 16) | `vllm_neuron/model/qwen3/dflash_model.py`, `vllm_neuron/vllm/spec_decode/dflash.py` |

## Requirements

- One `trn2.3xlarge` (or one device of a `trn2.48xlarge`).
- Neuron SDK 2.34: vLLM 0.32.0, `vllm-neuron` 0.32.0.1.3.0, `neuronx-cc` 2.29, `nki` 0.8.0, Neuron runtime 2.36.
  - **Neuron DLAMI 2.34 (Ubuntu 24.04):** use its vLLM 0.32 virtual environment.
  - **Until the 2.34 DLAMI is out:** start from the SDK 2.33.1 DLAMI and upgrade the host packages (driver 2.32.6.0,
    runtime-lib 2.36.8.0, collectives 2.36.0.0, tools 2.34.29.0), reboot, then create a Python 3.12 virtual environment
    with `vllm==0.32.0 vllm-neuron==0.32.0.1.3.0 neuronx-cc==2.29.16866.0 nki==0.8.0 libtorch-neuronx-lite==2.13.0.1.0.4452`
    from `https://pip.repos.neuron.amazonaws.com`.
- About 60 GB of disk for the two checkpoints, and a 64 GB swap file (the compiler can use more than the host RAM on
  the large prefill graphs).

## Install

```bash
source <your vLLM 0.32 Neuron venv>/bin/activate
git clone -b sov-transcribe/0.32.0.1.3.0 https://github.com/jimburtoft/vllm-neuron.git
pip install --no-deps -e vllm-neuron          # replaces the venv's vllm-neuron with this branch
pip install soundfile librosa
hf download salesforce-sovereign-intelligence/SOV-Transcribe-1
hf download salesforce-sovereign-intelligence/SOV-Transcribe-1-DFlash
export NEURON_LOGICAL_NC_CONFIG=2 NEURON_SKIP_EFA_AFFINITY=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
```

`examples/vllm_neuron/models/sov_transcribe/serve.sh` starts either configuration below. The first start compiles
every graph; later starts load them from `VLLM_CACHE_ROOT`.

## Configurations

Both use DFlash and greedy decoding. All switches are environment variables read at startup; unset means off.

### Single-request latency (`serve.sh latency`)

`max_model_len 16384`, `max_num_seqs 1`, BF16 KV cache, verify width 15 drafts (7 from 2279 prompt tokens).

| Area | Switches |
|---|---|
| MoE decode / verify | `VLLM_NEURON_GEMMA4_MOE_DECODE=dedup` (each routed expert read once per step), `_DEDUP_MIN_TOKENS=1`, `_DEDUP_SLOTS=88`, `_DEDUP_KMAJOR=1`, `VLLM_NEURON_GEMMA4_ROUTER=exact` |
| MoE prefill | `VLLM_NEURON_GEMMA4_MOE_PREFILL=itemloop` (per-expert token items, weights loaded once), with `_ITEMLOOP_*` options in `serve.sh` |
| Expert weights | `VLLM_NEURON_GEMMA4_MOE_FP8=1`: FP8 expert weights with per-channel scales (**precision change**, see Accuracy) |
| Prefill | `VLLM_NEURON_GEMMA4_PREFILL_ROUTER=nkif`, `VLLM_NEURON_GEMMA4_PREFILL_NORM_KERNEL=1`, `VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_TABLES_KERNEL=1`, `VLLM_NEURON_GEMMA4_FUSED_QKV_KV2=1`, `VLLM_NEURON_FIRST_CHUNK_FULL_PREFILL=1` (+ `_MAX_TOKENS=2048`), `VLLM_NEURON_SOV_TRANSCRIBE_ENCODER_DMAJOR=1` |
| MoE layout | `VLLM_NEURON_GEMMA4_MOE_HIDDEN_TILE=128` (expert kernels work on the unpadded hidden size 2816) |
| Decode | `VLLM_NEURON_GEMMA4_PREGEN_MASK=1`, `VLLM_NEURON_GEMMA4_SHARDED_GREEDY=1` (needs `"max_logprobs": 0`), DFlash draft options `VLLM_NEURON_DFLASH_FAST_MASK=1 _MASK_U8=1 _SHARDED_ARGMAX=1 _SKIP_BLOCK_KV_WRITE=1` |

### Throughput (`serve.sh throughput`)

`max_model_len 8192`, `max_num_seqs 64` (decode batch buckets 1, 16, 32, 48, 64), FP8 KV cache, FP8 expert weights,
hybrid KV cache manager, verify width 7.

| Area | Switches |
|---|---|
| Admission | `VLLM_NEURON_SWA_REAL_ADMISSION=1` + `VLLM_NEURON_ADMISSION_DECODE_ONLY=1` (charge each request its real KV peak; sliding-window groups shrink after prefill), `VLLM_NEURON_GEMMA4_KV_SAME_SHAPE=1`, `VLLM_NEURON_RESERVED_HEADROOM_GIB=5.0` |
| Attention | `NKILIB_ATTN_TKG_GROUP_KTP=1` (batched K transpose), `NKILIB_ATTN_TKG_BHSD=1` (d-contiguous verify output store) |
| Fused kernels | `VLLM_NEURON_GEMMA4_MOE_EPILOGUE_KERNEL=1`, `VLLM_NEURON_GEMMA4_ATTN_EPILOGUE_KERNEL=1` |
| MoE | dedup decode as above with `_DEDUP_MAX_TOKENS=512`, `_DEDUP_SKIP_PAD=1`; `VLLM_NEURON_GEMMA4_MOE_FP8=1` + `VLLM_NEURON_GEMMA4_MOE_X_FP8=1` (FP8 expert weights and FP8 x FP8 double_row matmuls, **precision change**); prefill on the item-loop kernel (`VLLM_NEURON_GEMMA4_MOE_PREFILL=itemloop`) |
| Prefill batching | `VLLM_NEURON_MAX_PREFILLS_PER_BATCH=4`, `VLLM_NEURON_PACKED_PREFILL_MAX_TOKENS=2048` (up to 4 short prompts per prefill step) |
| DFlash | `VLLM_NEURON_AUX_HIDDEN_BUF=1` (persistent draft-feature buffer, no per-call allocation), `VLLM_NEURON_DFLASH_SWA_TRIM=1`, `VLLM_NEURON_DFLASH_TRIM_HEAD=1`, plus the draft options above |
| Admission-side kernels | `VLLM_NEURON_SOV_TRANSCRIBE_ENCODER_DMAJOR=1`, `VLLM_NEURON_GEMMA4_PREFILL_ROUTER=nki8` |

## Performance

Measured on one `trn2.3xlarge`, Neuron SDK 2.34 (upgraded 2.33.1 DLAMI as above), with `serve.sh` from this folder, on a
public 48-clip set, 3 clips per length bucket: 0-30 s clips from
LibriSpeech test-clean/test-other and Earnings-22 chunks, 1-10 min deterministic cuts from Earnings-22 calls. Chat
completions endpoint, greedy decoding, `max_tokens` 4096 (latency) / 64 + 6 per audio second (throughput).

### Single request (`serve.sh latency`), median of 3 warm runs per clip, median over the bucket's clips

| Audio length | Latency (s) | Audio length | Latency (s) |
|---|---|---|---|
| 0-5 s | 0.112 | 2 min | 0.907 |
| 5-10 s | 0.136 | 3 min | 2.029 |
| 10-15 s | 0.183 | 4 min | 2.685 |
| 15-20 s | 0.165 | 5 min | 4.302 |
| 20-25 s | 0.207 | 6 min | 5.746 |
| 25-30 s | 0.320 | 7 min | 8.836 |
| 1 min | 0.522 | 8 min | 7.956 |
| | | 9 min | 14.193 |
| | | 10 min | 10.882 |

Latency follows the number of output tokens. The 9-minute bucket includes two clips on which greedy decoding repeats a
passage (see Accuracy), which makes their outputs, and their latency, longer.

### Throughput (`serve.sh throughput`)

`max_model_len 8192`, `max_num_seqs 64` (decode batch buckets 1, 16, 32, 48, 64), FP8 KV cache, FP8 expert weights,
hybrid KV cache manager, verify width 7.

| Area | Switches |
|---|---|
| Admission | `VLLM_NEURON_SWA_REAL_ADMISSION=1` + `VLLM_NEURON_ADMISSION_DECODE_ONLY=1` (charge each request its real KV peak; sliding-window groups shrink after prefill), `VLLM_NEURON_GEMMA4_KV_SAME_SHAPE=1`, `VLLM_NEURON_RESERVED_HEADROOM_GIB=5.0` |
| Attention | `NKILIB_ATTN_TKG_GROUP_KTP=1` (batched K transpose), `NKILIB_ATTN_TKG_BHSD=1` (d-contiguous verify output store) |
| Fused kernels | `VLLM_NEURON_GEMMA4_MOE_EPILOGUE_KERNEL=1`, `VLLM_NEURON_GEMMA4_ATTN_EPILOGUE_KERNEL=1` |
| MoE | dedup decode as above with `_DEDUP_MAX_TOKENS=512`, `_DEDUP_SKIP_PAD=1`; `VLLM_NEURON_GEMMA4_MOE_FP8=1` + `VLLM_NEURON_GEMMA4_MOE_X_FP8=1` (FP8 expert weights and FP8 x FP8 double_row matmuls, **precision change**); prefill on the item-loop kernel (`VLLM_NEURON_GEMMA4_MOE_PREFILL=itemloop`) |
| Prefill batching | `VLLM_NEURON_MAX_PREFILLS_PER_BATCH=4`, `VLLM_NEURON_PACKED_PREFILL_MAX_TOKENS=2048` (up to 4 short prompts per prefill step) |
| DFlash | `VLLM_NEURON_AUX_HIDDEN_BUF=1` (persistent draft-feature buffer, no per-call allocation), `VLLM_NEURON_DFLASH_SWA_TRIM=1`, `VLLM_NEURON_DFLASH_TRIM_HEAD=1`, plus the draft options above |
| Admission-side kernels | `VLLM_NEURON_SOV_TRANSCRIBE_ENCODER_DMAJOR=1`, `VLLM_NEURON_GEMMA4_PREFILL_ROUTER=nki8` |

## Performance

Measured on one `trn2.3xlarge`, Neuron SDK 2.34 (upgraded 2.33.1 DLAMI as above), with `serve.sh` from this folder, on a
public 48-clip set, 3 clips per length bucket: 0-30 s clips from
LibriSpeech test-clean/test-other and Earnings-22 chunks, 1-10 min deterministic cuts from Earnings-22 calls. Chat
completions endpoint, greedy decoding, `max_tokens` 4096 (latency) / 64 + 6 per audio second (throughput).

### Single request (`serve.sh latency`), median of 3 warm runs per clip, median over the bucket's clips

| Audio length | Latency (s) | Audio length | Latency (s) |
|---|---|---|---|
| 0-5 s | 0.113 | 2 min | 0.906 |
| 5-10 s | 0.136 | 3 min | 2.026 |
| 10-15 s | 0.183 | 4 min | 3.386 |
| 15-20 s | 0.162 | 5 min | 5.255 |
| 20-25 s | 0.207 | 6 min | 6.700 |
| 25-30 s | 0.320 | 7 min | 10.404 |
| 1 min | 0.522 | 8 min | 8.992 |
| | | 9 min | 12.080 |
| | | 10 min | 11.963 |

### Throughput (`serve.sh throughput`), the 0-8 min buckets of the same set

| Concurrent requests | RTFx (audio seconds per second) |
|---|---|
| 128 | 297 |
| 256 | 305 |

RTFx counts the audio of completed requests over wall time, from the first request to the last completion. A
`trn2.48xlarge` runs 16 such servers (one per device): we measured 97.5-98 % of 16x the single-device RTFx with the
servers pinned to their device's NUMA node.

## Accuracy

Word error rate with the Open ASR Leaderboard English normalizer:

| Set | `serve.sh latency` | `serve.sh throughput` (c=128) |
|---|---|---|
| LibriSpeech, 12 clips 0-30 s | 2.84 % | 2.95 % |
| Earnings-22 cuts 1-10 min, 26 clips without decoding loops | 10.9 % | — |
| Earnings-22 cuts 1-8 min, 24 clips (same clips for both) | 18.3 % | 18.4 % |

The long-cut references are aligned-segment text, so insertions at the cut boundaries count as errors. On 2-4 of the 30
long cuts (7, 8 and 9 minutes) greedy decoding falls into a loop and repeats a passage until it recovers or reaches
`max_tokens`. It happens with and without speculative decoding, with BF16 and FP8 expert weights, and on 7- and 8-minute
clips in every configuration we ran, so it is not caused by a serving option; which of the 9-minute clips loops depends
on the verify width. Those clips dominate the WER of the full long-cut set; use that number to
compare configurations, not as an absolute quality number. Per clip, the two configurations differ by at most 0.8 WER
points on the clips without loops.

Both configurations use FP8 expert weights (`VLLM_NEURON_GEMMA4_MOE_FP8=1`). Transcripts are not token-identical to a
BF16-expert run (mostly punctuation and casing near ties); WER is unchanged within run-to-run noise.

## Known limitations

- `NKILIB_ATTN_TKG_FA_TILE` / `VLLM_NEURON_GEMMA4_FA_DYNAMIC` (flash attention below the 8192-token threshold) are
  present but fail at decode warmup on the pre-generated mask path; leave them off.
- The throughput configuration needs `--kv-cache-dtype fp8`: with a BF16 KV cache the decode kernels at batch 16 exceed
  a DMA descriptor limit at compile time.
- Several servers on one host (for example one per device of a `trn2.48xlarge`) need separate `VLLM_CACHE_ROOT`,
  `--port` and `NEURON_VISIBLE_DEVICES=<first core>-<last core>` (a core range), and their own `TMPDIR`. Pin each server's
  host threads to its device's NUMA node (`taskset`), or single-request latency varies by tens of percent under load.
