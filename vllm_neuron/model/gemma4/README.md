# Gemma4 31B

BF16 text decoder for the Gemma4 31B multimodal model from Google. Only the text
decoder is implemented. The loader skips the vision and audio weights.

## Architecture

| Parameter                    | Value                          |
|------------------------------|--------------------------------|
| hidden_size                  | 5376                           |
| num_hidden_layers            | 60                             |
| num_attention_heads          | 32                             |
| vocab_size                   | 262144                         |
| intermediate_size            | 21504                          |
| rms_norm_eps                 | 1e-6                           |
| max_position_embeddings      | 262144                         |
| tie_word_embeddings          | True                           |
| final_logit_softcapping      | 30.0                           |
| Activation                   | GeGLU (gelu_pytorch_tanh)      |
| Embedding scaling            | multiply by sqrt(hidden_size)  |

### Heterogeneous layer design

Gemma4 uses two layer types with different head dimensions and KV head counts:

| Property              | SWA (Sliding Window)   | Global (Full Attention) |
|-----------------------|------------------------|-------------------------|
| head_dim              | 256                    | 512                     |
| num_kv_heads          | 16                     | 4                       |
| RoPE theta            | 10,000                 | 1,000,000               |
| partial_rotary_factor | 1.0 (full rotation)    | 0.25 (partial rotation) |
| attention_k_eq_v      | No (separate V proj)   | Yes (V copies K)        |
| sliding_window        | 1024                   | None (full context)     |

Layer pattern (60 layers): 50 SWA layers, with the 10 global layers at the indices
5, 11, 17, 23, 29, 35, 41, 47, 53, and 59 -- every sixth layer starting at 5. The
pattern is read from the checkpoint's `layer_types` list, not assumed.

## Key Differences from Reference

- **Heterogeneous layers.** The SWA layers and the global layers have different
  `head_dim` and `num_kv_heads` values. The KV cache has one group for each layer type.
- **`attention_k_eq_v` on the global layers.** The global layers have no V projection.
  The loader copies the K weights into the V slot of the fused QKV tensor.
- **Proportional RoPE on the global layers.** The global layers rotate 25% of the head
  dimension (`partial_rotary_factor` 0.25) with theta 1,000,000. The SWA layers rotate
  the full head dimension with theta 10,000.
- **QK norm and V norm.** An RMSNorm with a learned scale applies to Q and to K after
  the projection. An RMSNorm without a learned scale applies to V.
- **Four norms for each layer plus `layer_scalar`.** Each layer has `input_layernorm`,
  `post_attention_layernorm`, `pre_feedforward_layernorm`, and
  `post_feedforward_layernorm`. A learned scalar for each layer multiplies the residual.
- **Logit soft-capping.** The final logits are `tanh(logits / 30.0) * 30.0`.
- **No `1/sqrt(head_dim)` scaling.** Attention uses `scaling = 1.0`. The QK norm
  replaces the scale.
- **Multimodal checkpoint keys.** The text weights are under the prefix
  `model.language_model.`. The loader strips the prefix and skips the
  `model.vision_tower.` and audio weights.

## Running the Model

### Prerequisites

- A Trainium2 instance (trn2.48xlarge or trn2p.48xlarge)
- The model weights, downloaded locally or referenced by the Hugging Face model ID
- The Neuron SDK dependencies (neuronx-cc, libtorch-neuronx-lite, nki-library)
- A transformers release with native `gemma4` support (`requirements/core.txt` pins it)

### Quick start

The 31B example scripts and the model recipe come from the 31B branch. They are
not on `neuron-staging` yet. For E4B, see [Gemma4 E4B](#gemma4-e4b).

```bash
python examples/vllm_neuron/models/gemma4/run.py \
    --model-checkpoint /path/to/gemma-4-31b-it \
    --tp-size 8 \
    --max-model-len 4096 \
    --max-num-seqs 4
```

### Online serving

```bash
vllm serve /path/to/gemma-4-31b-it \
    --tensor-parallel-size 8 \
    --max-model-len 4096 \
    --max-num-seqs 4 \
    --kv-cache-dtype fp8_e4m3 \
    --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}' \
    --additional-config '{"neuron_config": {"block_table_align_tokens": 2048, "on_device_sampling_config": {"max_top_k": 64}, "num_batched_tokens_buckets": [4096], "num_seqs_buckets": [4]}}'
```

For the measured full-node configurations, see the
[model recipe](../../../docs/model-recipes/gemma4-31b.md) and start the
server with `examples/vllm_neuron/models/gemma4/serve_recommended.sh`.

#### Sampling: set `max_top_k` to the `top_k` of the model

If you serve with sampling enabled (not `all_greedy`), set `max_top_k` explicitly:

```bash
    --additional-config '{"neuron_config": {"on_device_sampling_config": {"max_top_k": 64}, "num_batched_tokens_buckets": [4096], "num_seqs_buckets": [4]}}'
```

`max_top_k` is a compile-time capacity, not a request parameter. It is the loop bound of
the rotational top-k kernel in the traced graph. The kernel runs `ceil(max_top_k/8)`
passes and scans the vocabulary shard 3 times in each pass. The default is 256
(`model/neuron_config.py`), which is 32 passes. The `generation_config.json` of Gemma4
asks for `top_k=64`, which is 8 passes. The per-request `top_k` masks the extra 192
sorted candidates immediately, so they are pure overhead.

Measured on gemma-4-31b-it, TP=32, 8K in / 500 out, concurrency 8 (BF16 + FP8 KV, `-O2`):

| `max_top_k` | passes | median ITL | output tok/s |
|---|---:|---:|---:|
| 256 (default) | 32 | 47.16 ms | 146.9 |
| **64** (recommended) | 8 | **26.69 ms** | **237.0** |
| `all_greedy: true` | 0 | 20.15 ms | 295.6 |

TTFT does not change. Prefill samples one token and never runs the loop. This is an
ITL and throughput lever only. A request with a `top_k` above `max_top_k` is clamped
without a warning. Size `max_top_k` to the largest `top_k` that the endpoint honors,
rounded up to a multiple of 8.

### Configuration options

| Parameter                 | Recommended        | Notes                                                        |
|---------------------------|--------------------|--------------------------------------------------------------|
| tensor_parallel_size      | 8, 16, or 32       | 16 with `--data-parallel-size 4` fills one trn2.48xlarge     |
| max_model_len             | multiple of 2048   | A partial 128-block K-load fold costs about 8 ms per decode step |
| block_table_align_tokens  | 2048               | Pads the block table to whole K-load folds                   |
| kv_cache_dtype            | fp8_e4m3           | The recommended KV cache dtype                               |
| kv_segment_size_buckets   | one of 512-8192    | One segment size for each server; match the uncached chunk   |
| max_top_k                 | 64                 | Compile-time; the default 256 costs about 20 ms per step     |
| limit_mm_per_prompt       | image/video/audio 0 | Keeps vLLM on the text processor path                       |

### Environment variables

The Gemma4 model reads these variables through `vllm_neuron/envs.py`. The defaults
are the validated configuration. Change them only for an experiment.

| Variable | Default | Purpose |
|---|---|---|
| `VLLM_NEURON_GEMMA4_SHARDED_SAMPLER` | `1` | Shard the lm_head logits over TP and run the distributed two-step top-k |
| `VLLM_NEURON_GEMMA4_V_DMA_CAP` | `32` | Cap in tokens of one batched V-prior DMA of the decode kernels. A larger batch exceeds the 64 KB descriptor at bf16 `head_dim` 512. `0` keeps the nkilib caps |
| `VLLM_NEURON_GEMMA4_DECODE_BACKEND` | `tkg` | Decode attention backend of the global layers |
| `VLLM_NEURON_GEMMA4_SWA_DECODE_BACKEND` | `tkg` | Decode attention backend of the SWA layers |
| `VLLM_NEURON_GEMMA4_SWA_PREFILL_KERNEL` | `1` | Use the NKI prefill kernel on the SWA layers |
| `VLLM_NEURON_GEMMA4_GLOBAL_PREFILL_KERNEL` | `1` | Use the NKI prefill kernel on the global layers |
| `VLLM_NEURON_GEMMA4_TKG_FUSE_OPROJ` | `1` | Fuse the output projection into the decode attention kernel |

## Gemma4-31B full forward, call graph (x -> y = x calls y)

Traced from the call sites in `model.py` at the shipped defaults: TP16, 60 layers,
paged fp8 KV, on-device sampling, and **opts-off** -- no speculative decoding, no
prompt embeds, and no structured-output logit mask. Knobs are the
`VLLM_NEURON_GEMMA4_*` variables in `vllm_neuron/envs.py`; the defaults are the
ones listed under [Environment variables](#environment-variables).

Legend: `[NKI: ...]` = a NKI kernel reached through
`libtorch_neuronx_lite.nki.nki_hop.wrap_nki`; `[torch]` = plain PyTorch lowered by
the compiler; `[coll]` = a collective on the TP group.

```text
Gemma4ForCausalLM.forward
└── Gemma4Model.forward
    ├── VocabDimShardedEmbedding(scatter_tokens=is_prefill)            [torch]
    │   └── [coll] reduce_scatter(dim=0) on prefill  /  all_reduce on decode
    ├── x embed_scale  (sqrt(5376) rounded on CPU to match HF)         [torch]
    ├── NF.merge_prompt_embeds  (identity when inputs_embeds is None)  [torch]
    ├── 60 x Gemma4DecoderLayer.forward
    │   ├── input_layernorm -> Gemma4RMSNorm  (fp32 accumulate)        [torch]
    │   ├── Gemma4Attention.forward   (dispatch: max_query_len > decode_token_threshold)
    │   │   ├── PREFILL
    │   │   │   ├── [coll] all_gather(dim=0)   leave sequence parallel
    │   │   │   └── forward_prefill
    │   │   │       ├── kv heads per rank == 1  (TP16)
    │   │   │       │   ├── NF.qkv_proj   QKV + per-head Q/K RMSNorm + RoPE, one pass
    │   │   │       │   │                                [NKI: nkilib.core.qkv.qkv]
    │   │   │       │   └── Gemma4VNorm(v)   V is evict-only in the kernel   [torch]
    │   │   │       ├── kv heads per rank > 1  (e.g. TP8 -- the kernel corrupts K/V there)
    │   │   │       │   ├── torch.matmul(qkv_proj_weight)              [torch]
    │   │   │       │   ├── _apply_qk_norm / Gemma4VNorm               [torch]
    │   │   │       │   └── Gemma4RotaryEmbedding -> _apply_partial_rotary  [torch]
    │   │   │       ├── k_cache.index_put_ / v_cache.index_put_        [torch]
    │   │   │       │   └── x k_scale / v_scale + clamp when the KV cache is fp8
    │   │   │       ├── chunked prefill (kv_segment_size set)
    │   │   │       │   └── _segmented_prefill_attention
    │   │   │       │       ├── SWA layer -> _segmented_prefill_attention_swa
    │   │   │       │       │   ├── _gather_prior_window  last 1024 prior tokens  [torch]
    │   │   │       │       │   ├── SWA_PREFILL_KERNEL=1 -> NF.flash_attention
    │   │   │       │       │   │       (sliding_window, k_prior/v_prior/prior_used_len)
    │   │   │       │       │   │                  [NKI: nkilib.core.attention.attention_cte]
    │   │   │       │       │   └── =0 -> F.scaled_dot_product_attention + explicit
    │   │   │       │       │            causal/window/valid-prior mask          [torch]
    │   │   │       │       └── global layer -> _segmented_prefill_attention_global
    │   │   │       │           ├── GLOBAL_PREFILL_KERNEL=1 -> NF.flash_attention
    │   │   │       │           │      (whole prior; fp8 prior dequantised first)
    │   │   │       │           │                  [NKI: nkilib.core.attention.attention_cte]
    │   │   │       │           └── =0 -> _segmented_prefill_attention_global_torch_ref [torch]
    │   │   │       ├── single-shot prefill -> NF.flash_attention
    │   │   │       │       (causal; sliding_window added on the SWA layers)
    │   │   │       │                          [NKI: nkilib.core.attention.attention_cte]
    │   │   │       ├── torch.matmul(o_proj_weight)                    [torch]
    │   │   │       └── [coll] reduce_scatter(dim=0)   re-enter sequence parallel
    │   │   └── DECODE -> forward_decode
    │   │       ├── DECODE_BACKEND / SWA_DECODE_BACKEND = "sdpa" -> _forward_decode_sdpa
    │   │       │       debug and CPU-equivalence path only                     [torch]
    │   │       └── = "tkg" (default, both layer types) -> _forward_decode_kernel
    │   │           ├── torch.matmul(qkv_proj_weight)                  [torch]
    │   │           ├── _apply_qk_norm / Gemma4VNorm                   [torch]
    │   │           ├── Gemma4RotaryEmbedding -> _apply_partial_rotary [torch]
    │   │           ├── k_cache.index_put_ / v_cache.index_put_        [torch]
    │   │           ├── SWA layer, 1 kv head per rank, <= 128 rows, TKG_FUSE_OPROJ=1
    │   │           │   └── attention_tkg_raw_oproj_partitioned
    │   │           │       [NKI: nkilib.models.gemma4.attention.attention_tkg
    │   │           │             (partitioned_kv_load)
    │   │           │           + nkilib.core.output_projection.output_projection_tkg]
    │   │           ├── otherwise, once per KV head group -> attention_tkg_raw
    │   │           │   ├──        [NKI: nkilib.core.attention.attention_tkg]
    │   │           │   └── torch.matmul(o_proj_weight)                [torch]
    │   │           └── [coll] all_reduce(output)
    │   ├── _fused_norm_residual(post_attention_layernorm)   fp32       [torch]
    │   ├── Gemma4MLP.forward(is_prefill=not is_decode)
    │   │   ├── prefill: [coll] all_gather(dim=0)
    │   │   ├── NF.mlp   gate/up/down + fused pre-feedforward RMSNorm,
    │   │   │            GELU tanh-approx                 [NKI: nkilib.core.mlp.mlp]
    │   │   │   └── CPU mode only: Gemma4 applies its own fp32 RMSNorm first and
    │   │   │       calls NF.mlp unfused, because the torch fallback norms in
    │   │   │       the input dtype                                    [torch]
    │   │   └── [coll] reduce_scatter(dim=0) on prefill  /  all_reduce on decode
    │   ├── _fused_norm_residual(post_feedforward_layernorm)  fp32      [torch]
    │   └── x layer_scalar   per-layer learned scale                    [torch]
    ├── norm -> Gemma4RMSNorm  (fp32 accumulate)                       [torch]
    └── prefill: [coll] all_gather(dim=0)   leave sequence parallel for good

Gemma4ForCausalLM.forward, continued
├── one-hot [S, T] @ [T, H] row select at sampling_positions           [torch]
│       a matmul, not index_select: the gather lowered incorrectly for s_active > 1
├── lm_head -> ColumnParallelLinear(gather_output = not sharded_sampler) [torch]
├── _apply_logit_softcapping  30 * tanh(logits / 30) in fp32           [torch]
├── Sampler.forward -> NF.sample   (vocab-sharded when SHARDED_SAMPLER=1)
│   ├── all_greedy -> distributed argmax
│   │   ├── [NKI: nkilib.core.max.cascaded_max]
│   │   └── [coll] all_gather of the per-rank (value, index)
│   └── otherwise -> topk  (ceil(max_top_k / 8) passes; max_top_k = 64)
│       ├── [NKI: vendored rotational_topk]
│       ├── [coll] all_gather of the per-rank top-k values and indices
│       └── temperature / top-p / multinomial                          [torch]
├── clamp(sampled_tokens, max=vocab_size - 1)                          [torch]
└── SHARDED_SAMPLER=1 and logprobs enabled: [coll] all_gather(logits, dim=1)
```

Three things the tree makes visible that are easy to get wrong:

- **Sequence parallelism spans the whole backbone, not one attention block.** The
  scatter happens once inside `embed_tokens`, and the tensor stays row-sharded
  until the `all_gather` after the final norm. Attention and the MLP each gather
  and re-scatter around themselves on the prefill path.
- **The KV-cache write is plain `index_put_`.** There is no kernel and no
  deferred-write buffer on either path.
- **`can_run_kernel` falls back silently.** Setting a kernel knob to `1` does not
  prove the kernel ran; confirm it from the compiled artifact or a profile.

## Module Structure

```text
vllm_neuron/model/gemma4/
├── __init__.py                  # Exports Gemma4ForConditionalGeneration
├── README.md                    # This file
├── config.py                    # Gemma4Config dataclass with per-layer accessors
├── factory.py                   # Factory class registered with the vLLM ModelRegistry
├── attention_tkg_raw.py         # Decode attention wrapper: nkilib attention_tkg (global layers)
├── attention_tkg_raw_oproj_partitioned.py  # Decode attention + fused o_proj wrapper (sliding layers)
├── gemma_mtp.py                 # MTP drafter (Gemma4AssistantForCausalLM)
└── model.py                     # Full model: attention, MLP, decoder, weight loading
```

The MTP proposer is in `vllm_neuron/vllm/spec_decode/gemma4.py`.

## Test Structure

```text
test/vllm_neuron/model/gemma4/
├── test_gemma4_e4b_assistant.py      # MTP drafter of an E-variant target vs HF parts (CPU)
└── tiny/
    ├── test_tiny_gemma4_e4b_e2e.py   # Tiny E-variant target vs HF, TP 1 and 2 (CPU)
    └── test_tiny_gemma4_e4b_mtp_e2e.py  # Tiny MTP spec decode vs non-spec (CPU)

test/models/gemma4/gemma4_e4b/bf16/e2e/
└── test_logits.py                    # Gemma4-E4B logit validation, TP 1 and 2
```

The Gemma4-31B tests below come from the 31B branch. They are not on
`neuron-staging` yet.

```text
test/models/gemma4/gemma4_31b/bf16/
├── modules/
│   ├── test_attention.py             # Attention component tests
│   ├── test_attention_mechanics.py   # Attention mask and KV mechanics
│   ├── test_mlp.py                   # MLP component tests
│   ├── test_rmsnorm.py               # RMSNorm component tests
│   ├── test_rope.py                  # RoPE component tests
│   └── test_weight_loaders.py        # Weight loader tests
├── e2e/
│   ├── test_logits.py                # Greedy logit validation (offline and online)
│   └── test_gsm8k.py                 # GSM8K chain-of-thought evaluation
└── performance/
    ├── test_isolated_decode.py       # Isolated decode step timing
    ├── test_isolated_prefill.py      # Isolated prefill timing
    └── test_pareto.py                # Serving Pareto sweep
```

## Feature Status

| Feature                    | Status | Notes                                              |
|----------------------------|--------|----------------------------------------------------|
| TP (head sharding)         | ✅     | TP 8, 16, and 32 (32 query heads)                  |
| DP (data parallel)         | ✅     | Four TP=16 replicas fill one trn2.48xlarge         |
| PP (pipeline parallel)     | ❌     | Not supported                                      |
| EP (expert parallel)       | ❌     | Not applicable; dense model                        |
| Segmented prefill          | ✅     | One segment size for each server, 512 to 8192      |
| Prefix caching (APC)       | ✅     | Requires segmented prefill                         |
| On-device sampling         | ✅     | Greedy, top-k, and top-p; set `max_top_k` to 64    |
| FP8 KV cache               | ✅     | `--kv-cache-dtype fp8_e4m3`; the recommended dtype |
| MTP speculative decoding   | ✅     | Model Runner V1; validated on E4B (see below)      |
| EAGLE3 speculative decoding| ❌     | Not supported                                      |
| Logit softcapping          | ✅     | `tanh(x/30)*30` before sampling                    |
| Heterogeneous KV cache     | ✅     | Per-layer head_dim through LayerSpec               |
| torch.compile              | ✅     | Full-graph compilation                             |
| Tied embeddings            | ✅     | lm_head shares the embed_tokens weights            |
| BF16 inference             | ✅     | All ops in bfloat16                                |
| MXFP4 quantization         | ❌     | Not implemented                                    |
| Vision encoder             | ❌     | Text decoder only; the loader skips the vision weights |

## Weight Loading

The Gemma4 checkpoint keys have the prefix `model.language_model.`. The weight
loader does these steps:

- Strip the `model.language_model.` prefix
- Fuse Q, K, and V into one QKV tensor (with KV replication on the global layers)
- Copy the K weights to V on the global layers (`attention_k_eq_v`)
- Load the QK norm weights (`q_norm`, `k_norm`)
- Load the `layer_scalar` of each layer
- Tie `lm_head` to `embed_tokens` (`tie_word_embeddings`)
- Skip all vision encoder weights (prefix `model.vision_tower.`)

# Gemma4 E4B

The same package serves the text decoder of `google/gemma-4-E4B-it`. The
E-variants add two features to the 31B design: per-layer input embeddings (PLE)
and KV sharing. The loader skips the vision and audio weights.

## E4B Architecture

| Parameter                    | Value                                     |
|------------------------------|-------------------------------------------|
| hidden_size                  | 2560                                      |
| num_hidden_layers            | 42 (35 SWA, 7 global at 5, 11, ..., 41)   |
| num_attention_heads          | 8                                         |
| num_key_value_heads          | 2 on both layer types                     |
| head_dim                     | 256 (SWA), 512 (global)                   |
| attention_k_eq_v             | False (each layer has a V projection)     |
| sliding_window               | 512                                       |
| intermediate_size            | 10240                                     |
| vocab_size                   | 262144                                    |
| hidden_size_per_layer_input  | 256 (PLE table [262144, 42 * 256])        |
| num_kv_shared_layers         | 18 (layers 24 to 41)                      |
| final_logit_softcapping      | 30.0                                      |

## E4B Differences from the 31B

- **Per-layer input embeddings (PLE).** `embed_tokens_per_layer` gives a
  256-wide vector for each layer and each token. The model adds a projection of
  the token embedding, normalizes it, and scales the sum by `2^-0.5`. After the
  MLP residual, each layer adds `norm(W_p(gelu_tanh(W_g h) * ple_i))`, and then
  multiplies by `layer_scalar`.
- **KV sharing.** Layers 24 to 41 have no K/V projection and no KV cache. A
  shared SWA layer reads the cache of layer 22. A shared global layer reads the
  cache of layer 23. The checkpoint has K/V weights for the shared layers. The
  loader skips them, as HF does.
- **Two KV heads on the global layers.** `attention_k_eq_v` is False, so
  `num_global_key_value_heads` does not apply (the same rule as transformers).
- **SWA decode frame.** The frame is two sliding windows (1024 tokens). The
  runner aligns it to `P_MAX * LNC`.
- **TP degrees.** TP 1, 2 and 4 are possible (8 query heads, 2 KV heads). TP 8
  is not.
- **TP 1 KV pool.** The weights use 15.15 GiB of the 24 GiB of a logical core.
  The PLE table is 5.6 GiB of that. The compile-time HBM check of the decode
  graph counts the KV pool three times (input, output, and a scratch copy of a
  pooled buffer). At TP 1, set `--block-size 16 --num-gpu-blocks-override 8192`
  (2 GiB). 10240 blocks pass the compile check, but a server with five decode
  buckets ran out of device memory at c=16 with 10240 blocks.
- **Prefill MLP.** At TP 1 and TP 2 the prefill MLP uses the torch fallback,
  because the intermediate size for each rank (10240 or 5120) is larger than the
  tile limit of the NKI prefill MLP kernel.

## E4B Running the Model

```bash
python examples/vllm_neuron/models/gemma4/run_e4b.py --tp-size 2
python examples/vllm_neuron/models/gemma4/run_e4b.py --tp-size 2 \
    --mtp google/gemma-4-E4B-it-assistant
```

```bash
vllm serve google/gemma-4-E4B-it \
    --tensor-parallel-size 2 \
    --max-model-len 4096 \
    --max-num-seqs 8 \
    --block-size 16 \
    --no-enable-prefix-caching \
    --limit-mm-per-prompt '{"image":0,"video":0,"audio":0}' \
    --additional-config '{"neuron_config": {"quantization": "bf16", "on_device_sampling_config": {"max_top_k": 64}}}'
```

- Set `VLLM_NEURON_SKIP_ENCODER_WARMUP=1`. The checkpoint has a vision config,
  but the text-only server has no encoder to warm up. The validation runs also
  set `VLLM_NEURON_DISABLE_INPUT_DEDUP=1`.
- For TP 1, add `--num-gpu-blocks-override 8192`.
- For MTP, add `--speculative-config '{"method": "mtp", "model": "google/gemma-4-E4B-it-assistant", "num_speculative_tokens": 3}'`.
- For prefix caching, use segmented prefill: replace `--no-enable-prefix-caching`
  with `--enable-prefix-caching --max-num-batched-tokens 1024`, and add
  `"kv_segment_size_buckets": [1024], "num_batched_tokens_buckets": [1024]` to
  the `neuron_config`.
- The tokenizer adds no `<bos>` to a raw completion prompt, and Gemma4 needs
  `<bos>`. HF gives a degenerate output without it, and so does this port. Use
  the chat endpoint, or start the prompt text with `<bos>`.

## E4B Feature Status

| Feature                     | TP 1 | TP 2 | Notes |
|-----------------------------|------|------|-------|
| Serving (online, offline)   | ✅   | ✅   | TP 1 needs the KV pool override above |
| On-device sampling          | ✅   | ✅   | Gathered full-vocab logits; the sharded sampler is off for E-variants (see Known Issues) |
| Prefix caching (APC)        | ❓   | ✅   | Requires segmented prefill; not validated at TP 1 |
| MTP speculative decoding    | ✅   | ✅   | Drafter `google/gemma-4-E4B-it-assistant`; Model Runner V1 |
| Prefill MLP NKI kernel      | ❌   | ❌   | Kernel unavailable for the shape: torch fallback |
| Decode attention NKI kernel | ✅   | ✅   | V-prior DMA capped at 32 tokens (`VLLM_NEURON_GEMMA4_V_DMA_CAP`) |
| Disaggregated inference     | ❓   | ✅   | NeuronNixlConnector, hybrid KV manager on, MTP on the decode engines (see below) |
| FP8 KV cache                | ❓   | ❓   | Not validated on E4B |
| TP 4                        | ❓   | ❓   | Possible (8 query heads), not validated |

## E4B Known Issues

- **Sharded sampler.** With `VLLM_NEURON_GEMMA4_SHARDED_SAMPLER=1` and
  `max_top_k` sampling, E4B at TP 2 gives the correct first token and then
  `<unused1>` loops. A CPU run of the same path gives the correct tokens. The
  E-variants use the gathered path by default. Set the variable explicitly to
  use the sharded path.
- **Pooled KV buffer copy.** neuronx-cc copies a pooled hybrid KV buffer in a
  decode graph where an NKI attention kernel reads the buffer and a later write
  updates it. The copy doubles the KV memory, and it limits the KV pool at TP 1.
- **Disaggregated inference.** Use the hybrid KV manager (the default). It gives
  the SWA and global groups different block sizes at one page length, which the
  connector accepts between engines of the same block size, TP and DCP degree.
  With `--disable-hybrid-kv-cache-manager`, the SWA and global slabs differ in
  size, and the connector refuses them ("All K/V slabs must have the same size").
  Prefill engines: prefix caching on, a KV segment of 4096 tokens at
  `--max-model-len 131072` (an 8192-token segment does not load), and
  `--num-gpu-blocks-override`. Decode engines: prefix caching off, MTP in the
  speculative config, and `--num-gpu-blocks-override`. Put
  `"enforce_handshake_compat": false` in `kv_connector_extra_config`, because only
  the decode engines have the speculative config.

## E4B Validation (Trn2, LNC 2)

| Check | TP 1 | TP 2 |
|-------|------|------|
| Logit test, online seq1024 (`agg_sigma_ratio`, gate 1.25) | 0.97, pass | 0.96, pass |
| Teacher-forced E2E vs HF fp32 (Step 11, 3 prompts x 32 tokens) | not run | 96/96 tokens |
| Greedy chat prompts vs HF fp32 | 8 x 64 tokens: all identical | 8 x 128 tokens: 5 identical; 3 differ at a near-tie (fp32 gap 0.001 to 0.027, bf16 noise 0.38 to 0.51) |
| Component equivalence (28 tests, CPU) | R = 1.000 (max 1.0004) | |
| Prefix caching | | 2752 of 2784 prompt tokens hit on a repeat; repeat output identical |
| MTP k = 3, 8 chat prompts x 128 tokens | AL 2.03 | AL 1.98 (per position 52 / 27 / 19 %); vs HF fp32: 4 identical, 4 differ at a near-tie |

## E4B Performance Smoke

Measured on one trn2.48xlarge (64 logical cores at LNC 2) with `vllm bench
serve`, random prompts, `--ignore-eos`, BF16, `max_top_k` 64, no tuning. The
values are p50.

| Config | Workload | Concurrency | TTFT (ms) | TPOT (ms) | Output tok/s |
|--------|----------|-------------|-----------|-----------|--------------|
| TP 2 | 2k in / 256 out | 1  | 178   | 29.5 | 33  |
| TP 2 | 2k in / 256 out | 16 | 1422  | 42.2 | 336 |
| TP 2 | 8k in / 1k out  | 1  | 574   | 29.5 | 33  |
| TP 2 | 8k in / 1k out  | 16 | 4514  | 41.4 | 350 |
| TP 1 | 2k in / 256 out | 1  | 228   | 69.4 | 14  |
| TP 1 | 2k in / 256 out | 16 | 41560 | 77.7 | 73  |
| TP 1 | 8k in / 1k out  | 1  | 882   | 69.5 | 14  |
| TP 1 | 8k in / 1k out  | 16 | 88148 | 77.9 | 67  |

- One trn2.48xlarge holds 32 TP 2 replicas or 64 TP 1 replicas.
- The TP 1 KV pool (8192 blocks, 61,455 tokens) holds 6 requests of 10k
  tokens, so the c=16 TTFT at TP 1 includes the queue time.
- The TP 2 server uses `--max-num-batched-tokens 8192` with prefill buckets
  2048 and 8192. The TP 1 server uses segmented prefill with 2048-token chunks,
  because the TP 1 prefill bucket of 2048 tokens with a KV segment of 8192 fails
  to compile (NCC_IBIR229, state buffer).
- With `all_greedy`, the TP 2 TPOT is 23.4 ms (c=1) and 36.4 ms (c=16). The
  difference is the full-vocabulary top-k of the gathered sampler.
- With MTP (k = 3) at TP 2, 2k in / 256 out, c=1: TTFT 140 ms, TPOT 19.2 ms,
  45 output tok/s. The acceptance length on the random prompts is 1.76.
