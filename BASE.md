# base-0.29-opt: optimized vllm-neuron base for release 0.29.0.1.2.0

This branch is `v0.29.0.1.2.0` (`eb6cb36`) plus the model-agnostic levers that were built on separate
port branches of this fork. Start new 0.29 ports from this branch, not from a sibling port.

- Every lever is behind a flag. A flag that changes numerics or memory is **off** by default. Only fixes
  that make a stock path compile or stop a silent fallback are on by default.
- Model-specific code (Gemma3, Mellum, GPT-OSS MoE / FP8 experts, Phi-3, Ministral 3, Muse) is **not** here.
  Those ports keep it on their own branches. Mistral (`MistralForCausalLM` on llama3, no sliding window),
  Qwen2 (`Qwen2ForCausalLM` on llama3 with a fused Q/K/V bias) and the Qwen3 packed-prefill opt-in are included
  because each is a registration, one guard or one optional parameter.
- Each lever cites its champion commit (the commit cherry-picked here, `-x` trailers on each commit) and the
  project branch it came from. The other copies of a lever are listed so they can be retired.

## Levers

| # | Lever | Flag (default) | Champion commit (source branch) | Other copies, not used | Known traps |
|---|---|---|---|---|---|
| 1 | **Packed prefill**: several whole prompts per prefill step, V1 and Model Runner V2 | `VLLM_NEURON_MAX_PREFILLS_PER_BATCH=<K>` (1 = off); `VLLM_NEURON_PACKED_PREFILL_MAX_TOKENS` (**2048**, rounded down to a bucket and capped at `max_num_batched_tokens`; `0` = the largest bucket) | `d2c9a8a` + `dbf05c5` (mistral-trn2-0.29; port of muse-glimmer `7e8ac77`), llama3 opt-in `2ce1f1e`, Qwen3 opt-in `7ca0060` (qwen3-packed-0.29) | gemma3 `8ec1ed8` raw-env runner hooks (dropped here), torchtpu `00d1425` (GDN-specific), qwen3-omni `eb34a81` / `c763782` | Needs single-shot prefill unless mixed mode is on. No prefix caching, no speculative decoding except EAGLE3+GPT-OSS. A model must declare `supports_packed_prefill` and honour `packed_bound_min/max`. **MoE models that find padding by `argmax(positions)` drop later prompts' tokens** (positions restart per prompt; mellum `bf74eae`). Cap the budget (`..._MAX_TOKENS=512`) when prompts are ~1k, or two 1k prompts share a step (phi4 0.32: 1k/1k -18 %). |
| 1b | Packed prefill **mixed mode** (packing next to segmented prefill, V1 only) | `VLLM_NEURON_PACKED_PREFILL_MIXED` (**1**) | `6190166` (gptoss-trn2-perf-0.29) | 0.32 port (also with APC) | V2 runner: off. Prefix caching still disables packing on 0.29. Each bucket up to the packed limit compiles a packed and a segmented graph (2x prefill compile). |
| 1c | Packed prefill + EAGLE3 await guard | `VLLM_NEURON_PACKED_SPEC_SYNC` (**1**) | `d573abe` + `b54ac02` (gptoss-trn2-perf-0.29) | -- | Only reachable with EAGLE3 + GPT-OSS packing (lever 1). Without it 4/12 fresh starts hung on the first packed step. |
| 2 | **Real-peak KV admission** (admit by prompt + max_tokens + in-flight, per KV group) | `VLLM_NEURON_KV_REAL_ADMISSION=1` (off). Aliases: `VLLM_NEURON_SWA_REAL_ADMISSION=1`, `VLLM_NEURON_KV_ADMIT=tokens` | `8ed08db` (mistral-trn2-0.29; hand port of the sarvam design, also proposed upstream), canonical name `e7a413c` (this branch) | gemma3 `8ec1ed8` (same `kv_admission.py`), Isaac05 `270d797` (`VLLM_NEURON_KV_ADMIT`), a second internal design (`admission_policy`) | Works on dense models unchanged (Mistral 10k: 42 -> 208 live). It admits more requests, so a KV cap that only just loads can fail at run time: re-check HBM after raising concurrency. Ignored (warning) with a KV connector or DCP. |
| 2b | SWA early free (out-of-window blocks freed at prefill end) | `VLLM_NEURON_SWA_EARLY_FREE=1` (off; needs lever 2) | gemma3 `8ec1ed8` | sarvam (upstream proposal) | Only sliding-window KV groups. |
| 3 | **SWA ring** (fixed per-request ring of window blocks) | `VLLM_NEURON_SWA_RING=1` (off) | gemma3 `8ec1ed8` (`vllm_neuron/vllm/core/swa_ring.py`) | muse-glimmer `3da03b5` | Refuses segmented prefill, prefix caching, speculative decoding, jump-forward and DCP (raises at start). Long prompts need `--max-num-batched-tokens` >= the prompt. |
| 3b | SWA table alignment | always `lnc * P_MAX` (fix); `VLLM_NEURON_SWA_ALIGN_TOKENS=<n>` raises it (unset) | `e2bb593` + `3fe9cde` (swa-sprior-shard-alignment-0.29) | muse-glimmer `74066d90`, gemma3 `VLLM_NEURON_SWA_ALIGN_TOKENS` | Without the fix a 1024 window at LNC=2 fails `NCC_INKI016 ... multiple of (sprior_n_prgs * p_max)`. |
| 3c | SWA decode tables narrowed to the decode ctx bucket | `VLLM_NEURON_SWA_CTX_BUCKETS=1` (off) | gemma3 `8ec1ed8` | -- | Buckets must be multiples of 256. |
| 4 | **GQA decode with >1 KV head per rank** (per-head block table, llama3 BF16 and static FP8) | always on where the kernel can run | `baf524c`..`b9d52da`, `56c61cc`, `003004b` (llama-gqa-decode-kernel-0.29 / mistral-trn2-0.29) | upstream generic fix (0.32 only), gemma3 `dee952e`, muse-glimmer `bdba4e22` | Single-token decode only by default. Multi-token (EAGLE3 draft) is lever 4b. |
| 4a | GQA decode mask in the kernel's folded layout | `VLLM_NEURON_GQA_MASK_FOLD` (**1**; 0 for a model that folds its own mask) | `0a90083` (gqa-decode-mask-layout-0.29) | gemma3 `dee952e` (`GEMMA3_MASK_FOLD_KV`) | Without it odd batches with 2 KV heads/rank give wrong tokens, silently. |
| 4b | GQA per-head table for multi-token decode | `VLLM_NEURON_LLAMA3_GQA_MULTI_TOKEN=1` (**off** here; on in gpt-oss) | `5dc5254` (gptoss-trn2-perf-0.29) | -- | Measured only with a GPT-OSS target + llama3 EAGLE3 draft. A llama3 target's verify step was not measured, so the base keeps the single-token gate. |
| 5 | **Packed FP8 KV + GQA decode** (llama3 BF16 + static FP8) | `fp8_packed_kv: true` + `--kv-cache-dtype fp8` (off) | ministral3 `1d676cd` (via phi4 `b11c9d6`) + `a909905` (ministral3-trn2-0.29) | gpt-oss `13f0c64` / `63864d3`, qwen3-asr `9cff84d8`, muse-glimmer `a82d060` | Phi-4 (5 KV heads/rank) fails `NCC_IGCA030` on 0.29 (nkilib qkv_cte SBUF). |
| 5b | Packed FP8 K writes without a cache read; whole-block full-prefill KV write | `VLLM_NEURON_PREFILL_KV_BLOCK_WRITE` (**packed**; `all` / `off`) | helpers from gpt-oss `fcf37dc`, `2fea5fe`, `72c5ef4` | phi4 0.32 llama3 wiring (not here) | **Helpers only**: no stock model on this base calls them. GPT-OSS wiring stays on gptoss-trn2-perf-0.29. A port wires them in its `_write_paged_kv_cache`. |
| 6 | **Segmented-prefill K/V scatter** instead of whole-cache transposes (llama3) | always on | `2186422` (mistral-trn2-packed-0.29 `06fe801`) | upstream generic fix (0.32 only) | -- |
| 6b | Paged-KV prefill write of mapped slots only (`qkv_proj(use_block_kv=True)`) | always on | `297370e` (qkv-slot-only-kv-write-0.29) | -- | Affects gpt_oss, llama3, llama3 static FP8, qwen3 mxfp8. |
| 7 | **Sampler `cascaded_max` limits** | always on; `VLLM_NEURON_ARGMAX_ROW_SPLIT` (**1**) | `57f1b8d` (tp1-argmax-batch-0.29), `8b75fe0` + `66f65c8` (argmax-nki-free-size-guard-0.29), row split from gemma3 `8ec1ed8` | gpt-oss `acf74ec`, muse-glimmer `2b6f9498`, torchtpu, upstream 0.32 fixes | The guard alone falls back to `torch.max` above 16,384 elements per partition. The row split keeps the NKI kernel by calling it on row slices; `=0` gives the guard-only behaviour. `all_greedy` with vocab 151,936 still fails at TP1/TP4 on 0.29 (lambda). |
| 7b | Per-step greedy sampler graph, replicated decode embedding (llama3) | `VLLM_NEURON_PER_STEP_GREEDY=1`, `VLLM_NEURON_REPLICATED_DECODE_EMBEDDING=1` (off) | `b73e5bd`, `2cd406a`, `a593bf5` (mistral-trn2-0.29) | -- | Per-step greedy doubles the decode compile time. |
| 8 | **Fused decode RMSNorms** (llama3 BF16) | `VLLM_NEURON_FUSE_DECODE_NORMS=1` (off) | `4c64257` (mistral-trn2-0.29) | ministral3 `18bbfde`, gemma3 `GEMMA3_FUSE_*` (slower there) | -2..-6 % decode on Mistral/Phi-4; **+2-4 % (worse) under EAGLE3** (4-token verify). Gemma3's MLP fusion was 5.7 % slower: measure per model. |
| 9 | FP8 ROW MLP / attention / LM head self-quantized from BF16 (llama3) | `VLLM_NEURON_FP8_ROW_MLP=1`, `VLLM_NEURON_FP8_ROW_CTE` (**1** when ROW MLP on), `VLLM_NEURON_FP8_ROW_ATTN=1`, `VLLM_NEURON_FP8_LM_HEAD=1` (off) | `08c74da`..`90c8333`, `f59e695` (mistral-trn2-0.29) | -- | ROW CTE needs the tile-size fix in `43ae7e6`. The decode down-proj scale-offset fix for nkilib's non-column-tiled TKG MLP (`0ad93d78`, from `e9f6de4` on fix/fp8-row-mlp-tp2-0.29) is required whenever I/rank > 7168 (for example Qwen2.5-7B TP2, Llama/Mistral 7-8B TP1). Without it about 40 % of channels are mis-scaled and no error is raised. It patches itself out once nkilib is fixed. FP8 ATTN and LM head cost GSM8K (-1..-2 pp); not recommended. |
| 10 | Decode ctx bucket from live rows only | always on | `420e715` runner part (gptoss-trn2-perf-0.29; backport of an upstream 0.32 fix) | -- | -- |
| 11 | Modular-flow MAC threshold override | `VLLM_NEURON_MODULAR_FLOW_MAC_THRESHOLD=<int>` (10) | `85d7987` (modular-flow-mac-threshold-0.29) | gemma3 `8ec1ed8` copy | `1e15` keeps in-kernel KV writes in one partition (Gemma3-4B 69 -> 17.9 ms/step). |
| 12 | Misc. start-up fixes | always on | `dc9d0a0` (safetensors index filter), `480be32` (no split of a single-shot multimodal prompt), `09cb233` (LNC-aware launch grids), `77cb594` (refuse chunked prefill when segmented is off), `c77251b` (EAGLE3 target layer count), `e25a8d6` (static-FP8 MLP I split), EFA skip from `acf74ec` | -- | trn2.3xlarge no longer needs `NEURON_SKIP_EFA_AFFINITY=1` (it only silences the warning). |
| 13 | `moe_tkg` accepts `float8_e4m3fn` expert weights | always on | `1e6a90a` functional part (mellum-trn2-0.29) | -- | Only reached by models that pass FP8 ROW experts. |
| 14 | Mistral registration (`MistralForCausalLM` on llama3) | -- | `fb88295` (mistral-trn2-0.29) | 0.32 port | A non-null `sliding_window` is rejected (llama3 has no SWA). |
| 15 | Qwen2 / Qwen2.5 registration (`Qwen2ForCausalLM` on llama3) + optional fused Q/K/V bias (`LlamaConfig.attention_bias`) | -- (the Qwen2 factory sets the bias) | `2cb9f6d` + `ab8781e` (qwen2-trn2-0.29) | -- | Rejects `use_sliding_window: true`, non-default rope scaling, and the bias with FP8 ROW attention / attention DP / DCP. **FP8 KV is inaccurate** (K bias up to ~414; GSM8K 4.75 %). FP8 ROW MLP at TP2 was 0.75 % before the scale-offset fix (row 9). With the fix: 91.75 % at TP2, 90.5 % at TP4. See `vllm_neuron/model/qwen2/README.md`. |
| 16 | **`head_dim` derived** when the HF config has none (`hidden_size // num_attention_heads`), plus a load-time check of `q_proj` / `k_proj` rows vs `heads * head_dim` | always on | this branch (from the qwen2 pilot) | qwen2 factory copy in `2cb9f6d` (now redundant) | Before: `LlamaConfig.head_dim` defaulted to 64 for any config without the key; shapes stayed consistent and the output was garbage. An explicit `head_dim` is kept. The check skips quantized checkpoints. |
| 17 | **Prefill async build**: an all-new-prompt (packed) prefill step is built while the previous step still runs instead of after a blocking readback; a decode step after a sync takes the token fixup instead of a full re-prep. Host-only, no graph change | `VLLM_NEURON_PREFILL_ASYNC_BUILD=1` (**off**) | this branch (`prefill-host-gap-0.29`) | -- | V1 runner + async scheduling only. Off for spec decode, multimodal, KV connectors, prompt embeds. Qwen2.5-7B TP4: prefill->prefill device gap 6.5 ms -> 3 us; c16 1k/1k TTFT p50 309 -> 282 ms; peaks +2.1 % (1k/1k) / +4.5 % (3k/256); GSM8K-400 and row check PASS. c1 TTFT unchanged (no previous step to overlap). Opt-in tracer `VLLM_NEURON_STEP_TRACE=<prefix>` (`utils/step_trace.py`). |

Not carried (model-specific, or not yet generic): decode MoE dedup / expert-major / routed kernels, MoE
prefill kernel choice (`shard_on_i_hybrid`), YaRN / LongRoPE / partial rotary, Gemma3 / Mellum / GPT-OSS /
Phi-3 / Ministral 3 / Muse model code, `decode_context_min_batch` (0.32 only), the sarvam/torchtpu GDN
packed-prefill state reset. Ports keep those and should cite their source commit.

## Knob tuning (not code)

These are config values that every project re-tuned. Start from these and measure.

- `decode_context_length_buckets` (neuron_config): biggest single lever for long-`max_model_len` servers
  (Mistral 10k: decode 29.8 -> 14.2 ms at BS32). On 0.29 it **forces Model Runner V1**. Buckets must be <
  `max_model_len`.
- `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION` (0.30 default): 0.55-0.6 on a 7-12B dense model at TP4. The highest
  value that loads depends on the largest prefill graph; a value that loads can still fail at run time.
- `num_batched_tokens_buckets`: add 128 / 256 for short prompts.
- `on_device_sampling_config.all_greedy` / `max_top_k: 32`: 2-4 % decode for greedy-only traffic.

## Regression (trn2.3xlarge, SDK 2.33 DLAMI, 2026-11-29)

Each project's own recipe, NKI Library branch and accuracy gate; fresh compile caches per arm.

| Model | Arm | Accuracy (base / project best) | Throughput (base / project best) |
|---|---|---|---|
| Mistral-7B-Instruct-v0.3 (dense) | this branch, `vllm_neuron/model/mistral/README.md`-style 10k recipe + real-peak admission | GSM8K-400 61.5 % / 59.6-60.9 % (1319) | 1k/1k plateau (c128-512) 3,172 / 3,164 tok/s |
| gemma-3-12b-it (SWA) | + Gemma3 model from gemma3-trn2-perf-0.29 `48d3630`, `tools/gemma3/run.sh offline-2k`, `VLLM_NEURON_GQA_MASK_FOLD=0` | fp32 first-divergence gate PASS, max gap 0.218 / 0.218; 83/83 requests match the gated rows | 2k/2k b83 1,825 / 1,832 tok/s |
| Mellum2.1-12B-A2.5B (MoE + SWA) | + Mellum model from mellum-trn2-0.29 `f00fec2`, `tools/mellum/preset.sh throughput`, `VLLM_NEURON_PACKED_PREFILL_MAX_TOKENS=8192` | GSM8K-1319 @512 95.2 % / 95.2-95.5 % | 1k/1k c512 4,884 / 4,873 tok/s |

Re-check after the `head_dim` derivation (`2fa5753a`, trn2.3xlarge, SDK 2.33 DLAMI, 2026-11-30, fresh caches):

| Model | Arm | GSM8K-400 (now / recorded) | 1k/1k c256 output tok/s (now / recorded) |
|---|---|---|---|
| Qwen2.5-7B-Instruct (no `head_dim` in config) | `vllm_neuron/model/qwen2/README.md` recipe, `serve_bench` | 91.25 % / 90.25 % (HF BF16 91.0 %) | 6,472 / 6,486 (-0.2 %) |
| Mistral-7B-Instruct-v0.3 | 10k recipe above, `vllm bench serve` | 61.75 % / 61.5 % | 3,163 / 3,172 (-0.3 %) |

Porting notes from the regression:
- A model that builds its own GQA-folded decode mask (Gemma3 `dee952e`) must set `VLLM_NEURON_GQA_MASK_FOLD=0`,
  or the mask is folded twice at odd batches with >1 KV head per rank (same tok/s, wrong tokens).
- The packed budget default (2048, not the largest bucket) cost Mellum 4.6 % at 1k/1k c512; 8192 restored it. Tune it per workload.
- Models on the gemma3-lineage packing must declare `supports_packed_prefill = True` and take the bounds from
  the attention metadata (`packed_bound_min/max`).
