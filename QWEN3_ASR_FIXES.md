# Qwen3-ASR fixes for vllm-neuron 0.32.0.1.3.0 (SDK 2.34)

This branch is the public `v0.32.0.1.3.0` release (vLLM 0.32.0, SDK 2.34) plus the Qwen3-ASR changes below. They were
first written and measured on vllm-neuron 0.29.0.1.2.0 / SDK 2.33 (branch `qwen3-asr/0.29-champion`) and are ported
to 0.32 here.

> **Status: ported and measured on SDK 2.34 for throughput (Model Runner V2, the default).** Rows still marked **TBD**
> (single stream, speculative decoding, per-change A/Bs) are not re-measured yet. The 0.29 / SDK 2.33 column is kept
> only so the expected direction of each change is visible.

**On SDK 2.33 / vllm-neuron 0.29.0.1.2.0?** The 0.29 branch and its instructions stay as they were:
[`qwen3-asr/0.29-champion`, QWEN3_ASR_FIXES.md](https://github.com/jimburtoft/vllm-neuron/blob/qwen3-asr/0.29-champion/QWEN3_ASR_FIXES.md)
(with nkilib branch `qwen3-asr/2.33-champion`). Do not mix the two: the 0.32 branch needs the SDK 2.34 environment
and the `qwen3-asr/2.34-champion` nkilib.

**Champion stack (clone both):**
- vllm-neuron: `https://github.com/jimburtoft/vllm-neuron`, branch `qwen3-asr/0.32-champion` (this branch)
- nkilib: `https://github.com/jimburtoft/nki-library`, branch `qwen3-asr/2.34-champion`. It holds two single-token
  decode kernel improvements and the batched-decode improvement, ported to the SDK 2.34 nkilib; see
  `QWEN3_ASR_CHAMPION.md` there.

```bash
git clone -b qwen3-asr/0.32-champion https://github.com/jimburtoft/vllm-neuron.git
git clone -b qwen3-asr/2.34-champion https://github.com/jimburtoft/nki-library.git
source vllm-neuron/qwen3_asr/setup_champion.sh $PWD/nki-library   # sets PYTHONPATH, private NKI caches, OMP_NUM_THREADS
```

Run inside an SDK 2.34 vLLM environment (vllm 0.32.0, nki 0.8.x). SDK 2.34 ships nkilib inside the nki wheel
(`site-packages/nkilib`); the script puts the champion nkilib (`src/nkilib_src`) first on `PYTHONPATH` and checks that
`vllm_neuron` and `nkilib` resolve to the clones.

## What changed in vllm-neuron 0.32 that matters here

- **Model Runner V2 is the default runner for Qwen3-ASR, and the recommended one.** Every runner-side change on this
  branch (packed prefill, block-aligned packed rows, multimodal packing) is implemented for Model Runner V2 as well as
  V1. The in-graph async reorders (`VLLM_NEURON_MM_ASYNC_REORDER`, `VLLM_NEURON_ASYNC_PREFILL_REORDER`) belong to the
  V1 runner; Model Runner V2 reads the decode tokens from device-resident request state and has no host swap to remove.
- **Model Runner V2 at TP=1 no longer waits for the in-flight step before a new request's prefill.** The stock runner
  read the previous step's tokens back before every admission that runs the prefill graph (to complete the lazy TP
  sampling collective). At TP=1 there is no such collective; the read left the device idle 4.5-7 ms per admission
  (2 s clips: device 84 % busy, 267 req/s). This branch skips it at TP=1 and keeps spare request-state rows so an
  admission never needs a slot of the in-flight step: 315 req/s, device 98.6 % busy, transcripts unchanged.
  `VLLM_NEURON_V2_ADMISSION_JOIN=1` restores the stock behavior.
- **No per-request torchcodec attempt when FFmpeg is missing.** vLLM 0.32 decodes request audio with torchcodec
  first. The torchcodec wheel imports without a system FFmpeg (the Neuron DLAMI has none), so every request tried to
  load libtorchcodec, failed, logged a warning and fell back to soundfile: ~7 ms of API-server CPU per request vs
  0.16 ms for soundfile on a 2 s clip. On short clips this capped the server at ~385 req/s with the API servers at
  ~580 % CPU. This branch checks once per process whether torchcodec's FFmpeg core loads and, if not, goes straight to
  soundfile (one log line per process). Hosts with FFmpeg are unchanged; `VLLM_NEURON_AUDIO_TORCHCODEC_PROBE=0` turns
  it off. `--media-io-kwargs '{"audio":{"audio_backend":"soundfile"}}'` does not reach the transcription path in
  vLLM 0.32, so it is not a workaround.
- **LNC=1 is the default on trn2.** Set `NEURON_LOGICAL_NC_CONFIG=2` for an LNC=2 layout.
- **Encoder config:** use `encoder_graph_shapes` (`[[block_size, num_blocks], ...]`). `num_encoder_input_buckets` /
  `encoder_attention_block_size` are deprecated. The encoder cache block is 1 token by default.
- **Already in 0.32 (not carried on this branch):** LNC launch grids, the TP1 argmax `NCC_IDDT901` workaround,
  encoder sharding before the conv frontend, `rope_parameters` / `hf_text_config` reads, the GQA decode mask folded
  layout and the QK-swap `kv_heads` check, encoder warmup per graph, and the API-server accept fix (vLLM 0.32's
  least-loaded accept replaces our SO_REUSEPORT listeners).
- **Speculative decoding** with a multimodal model is served by the V1 runner only (the 0.32 runner policy falls back
  from Model Runner V2 by itself).

## The changes

| change | switch (default) | 0.29 reference (SDK 2.33) | 0.32 / SDK 2.34 |
|---|---|---|---|
| Encoder GELU in fp32 | always | fixes the LNC=1 encoder TP2 accuracy miss; encoder −7 % | TBD |
| Fused encoder attention | `VLLM_NEURON_QWEN3_ASR_ENC_ATTN` (`fused`; `cte` = previous path) | +3.8 % RTFx | TBD |
| Fused encoder conv frontend | `VLLM_NEURON_QWEN3_ASR_ENC_CONV=nki` (off: `torch`) | within noise | TBD |
| Fused lm_head + greedy argmax | `VLLM_NEURON_QWEN3_ASR_LMHEAD=fused` (off: `stock`); TP1 all-greedy, no logits gather | within noise | TBD |
| Packed FP8 KV cache | `--kv-cache-dtype fp8_e4m3` + `"fp8_packed_kv": true` (off); `UNSAFE_FP8FNCAST=1` on trn2 | KV capacity 2x, +4 % RTFx at LNC1 | TBD |
| In-graph async decode reorder (V1 runner) | `VLLM_NEURON_MM_ASYNC_REORDER` (on; `0` = off) | +7.4 % RTFx | TBD (V1 only) |
| Async prefill→decode reorder (V1 runner) | `VLLM_NEURON_ASYNC_PREFILL_REORDER` (on; `0` = off) | +1.6 % RTFx | TBD (V1 only) |
| Prefill KV write in whole blocks | `VLLM_NEURON_QWEN3_ASR_PREFILL_OPT` (`kvblock`; `none` = per-token write; also takes the opt-in `mlpfuse`, `gqa`) | +3.3 % RTFx | TBD |
| Prefill bucket 416 for 30 s clips | config: `"num_batched_tokens_buckets": [128,256,416,512,1024]` | +3.9 % RTFx | TBD |
| Packed prefill for short clips | `VLLM_NEURON_MAX_PREFILLS_PER_BATCH` (1 = off), `VLLM_NEURON_PACK_MULTIMODAL=1`, `VLLM_NEURON_PACKED_PREFILL_MAX_TOKENS` (2048) | 2 s clips +60 % req/s | with FP8 KV needs the alignment below; then 2 s +12-23 %, 8 s +10 % (both runners) |
| Block-aligned packed rows | `VLLM_NEURON_PACKED_PREFILL_ALIGN=32` (= KV block size; 0 = off) | — (not needed on 0.29) | keeps the whole-block KV write on packed steps: packed prefill 256 x 16 rows 86 -> 26 ms with FP8 KV |
| Model Runner V2: no admission join at TP=1 | always at TP=1 (`VLLM_NEURON_V2_ADMISSION_JOIN=1` = stock) | — | 2 s +18 %, 8 s +17 %, 30 s +6 % (MRv2) |
| No per-request torchcodec attempt without FFmpeg | always (`VLLM_NEURON_AUDIO_TORCHCODEC_PROBE=0` = stock) | — (vLLM 0.29 had no torchcodec path) | 2 s packed 385 -> 513-517 req/s; 8 s packed +3 %; 30 s +1-2 % |
| Encoder call grouping for packed steps | always (with packing) | needed for packing | TBD |
| No split of a multimodal prompt when prefill is single-shot | always | fixes wrong transcripts under load | TBD |
| DFlash / Eagle3 target | `--speculative-config` (off) | 1.75x single stream on in-domain audio | TBD (V1 runner) |
| DFlash draft block mask with torch ops; > 256 verify tokens; reduced draft vocab | with a DFlash draft | fixes halved acceptance at LNC2, 2–8 requests | TBD |
| Skip speculation for long prompts | `"spec_decode_max_prompt_len": N` in neuron_config (off) | — | TBD |
| Argmax ties to the lowest token id | always | matches `torch.argmax` | TBD |

## Results (SDK 2.34)

One trn2.3xlarge, SDK 2.34 vLLM environment, `qwen3_asr/setup_champion.sh`, Model Runner V2 (default), TP1 × DP8,
LNC=1, FP8 KV, `--max-num-seqs 48`. Client: `vllm bench serve --backend openai-audio --endpoint
/v1/audio/transcriptions`, Earnings22 clips, greedy, 256-token cap, `--mm-processor-cache-gb 0`. Throughput is the
plateau (the next concurrency step adds < 5 %); session-to-session spread on 2 s clips is about ±7 %.

| configuration | 30 s clips (RTFx) | 8 s clips (RTFx) | 2 s clips (req/s) |
|---|---|---|---|
| stock v0.32.0.1.3.0 | 1,522–1,557 | 1,063 | 201 |
| champion (no packing) | 2,377–2,416 | 1,746–1,748 | 313–316 |
| champion + packed prefill, aligned rows (budget 1024) | 2,276 (packing does not help 30 s; use budget 256 or off) | **1,876–1,949** | **511–517** |
| 0.29 champion on SDK 2.33 (reference, same week) | 2,431–2,440 | 1,783–1,792 (1,817 packed) | 319 (505–515 packed) |

| single stream (TP4, LNC=2, 30 s clip) | TTFT p50 | ITL p50 | E2E p50 |
|---|---|---|---|
| stock v0.32.0.1.3.0 | TBD | TBD | TBD |
| champion | TBD | TBD | TBD |

- **FLEURS (400 utterances per language, forced / auto language), champion + aligned packing (budget 1024) on Model
  Runner V2:** en 4.61 / 4.68, de 6.33 / 6.12, fr 5.80 / 5.85 WER; zh 4.28 / 4.30 CER. Unpacked: en 4.65, de 6.31, fr 5.80 WER,
  zh 4.27 CER (forced). Parity.
- **Transcripts (2,048 × 2 s clips):** Model Runner V2 unpacked is identical to the V1 runner (0 differ); packed
  differs on 16 clips (one-word near-ties, e.g. "five percent" / "5%"), as packing did on 0.29.
- **Earnings22 WER:** TBD (0.29 champion: 6.01 %).

## Recommended settings

```bash
source vllm-neuron/qwen3_asr/setup_champion.sh $PWD/nki-library   # OMP_NUM_THREADS=1, UNSAFE_FP8FNCAST=1, low-latency completion off
# LNC=1 is the 0.32 default on trn2: 8 replicas at TP1.
export NEURON_LOGICAL_NC_CONFIG=1 VLLM_NEURON_RESERVED_HEADROOM_GIB=2 VLLM_NEURON_DISABLE_PARALLEL_TRACE=1
vllm serve Qwen/Qwen3-ASR-1.7B --tensor-parallel-size 1 --data-parallel-size 8 --max-num-seqs 48 \
  --kv-cache-dtype fp8_e4m3 --max-model-len 1024 --max-num-batched-tokens 1024 --no-enable-prefix-caching --dtype bfloat16 \
  --additional-config '{"neuron_config":{"quantization":"bf16","num_batched_tokens_buckets":[128,256,416,512,1024],"num_seqs_buckets":[1,2,4,8,16,32,48],"decode_context_length_buckets":[512],"fp8_packed_kv":true},"encoder_neuron_config":{"encoder_graph_shapes":[[128,1],[128,2],[128,4]],"dp_size":1}}'
```

- `VLLM_NEURON_RESERVED_HEADROOM_GIB` and `VLLM_NEURON_DISABLE_PARALLEL_TRACE` were needed on 0.29; whether 0.32
  still needs them is TBD.
- **Firmware:** the SDK 2.34 runtime's firmware 1.26.4 (slower GpSimd loop-end DRAIN in NKI `fori_loop`s) was tested
  by swapping in the 2.33.1 firmware file: end-to-end throughput within noise on every clip length (a few 25 ms decode
  graphs are 4–5 % slower in isolation). No action needed for this model.
- **Short clips (packed prefill, up to about 10 s):** add
  `VLLM_NEURON_MAX_PREFILLS_PER_BATCH=16 VLLM_NEURON_PACK_MULTIMODAL=1 VLLM_NEURON_PACKED_PREFILL_MAX_TOKENS=1024 VLLM_NEURON_PACKED_PREFILL_ALIGN=32`
  and use `"num_batched_tokens_buckets":[128,256,512,1024]`, `"decode_context_length_buckets":[256,512]`.
  `VLLM_NEURON_PACKED_PREFILL_ALIGN=32` is required with FP8 KV: without it a packed step writes the FP8 K cache per
  token, and packing gains nothing (2 s: 311 vs 309 req/s unpacked). Budget 1024 is best for 2 s clips (513–517
  vs 474–483 req/s at 256) but lets 30 s prompts (403 tokens) pack in pairs, which costs 30 s clips about 6 %
  (2,276 vs 2,413 RTFx): for mixed traffic with long clips use `VLLM_NEURON_PACKED_PREFILL_MAX_TOKENS=256`. Packing needs
  single-shot prefill (`--max-num-batched-tokens` >= `--max-model-len`, no `kv_segment_size_buckets`, no prefix
  caching); otherwise it logs why it is off and runs one prompt per step. The encoder cache size for packed steps
  (`encoder_cache_num_blocks`, now in 1-token blocks by default) is TBD.
- **Benchmarks with repeated audio:** add `--mm-processor-cache-gb 0`.

## Speculative decoding with a DFlash draft (opt-in, off by default)

Qwen3-ASR is a DFlash / Eagle3 speculative decoding target on this branch. Speculation runs only with
`--speculative-config`; without it the graphs and outputs are unchanged. On vllm-neuron 0.32 the server runs it on
the V1 runner. Keep `num_speculative_tokens = block_size - 1`. Results on SDK 2.34: TBD.
