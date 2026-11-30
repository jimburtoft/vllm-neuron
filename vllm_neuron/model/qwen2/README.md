# Qwen2 / Qwen2.5 (dense) on the Llama 3 path

`Qwen2ForCausalLM` runs on `vllm_neuron/model/llama3` with a fused Q/K/V bias. Tested with
`Qwen/Qwen2.5-7B-Instruct` on trn2.3xlarge, TP=4, LNC=2, SDK 2.33 (vllm 0.29.0).

| Feature | Status | Notes |
|---|---|---|
| TP 1 / 2 / 4 | yes | 28 heads, 4 KV heads: 1 KV head per rank at TP4, 2 at TP2 |
| Q/K/V bias | yes | fused next to the QKV weight, `[1, qkv]` per rank; prefill and decode kernels |
| `head_dim` | derived | Qwen2 configs have no `head_dim`; the factory sets `hidden_size // num_attention_heads` (the Llama config default would otherwise be used) |
| Packed prefill | yes | `VLLM_NEURON_MAX_PREFILLS_PER_BATCH` |
| Fused decode norms | yes | `VLLM_NEURON_FUSE_DECODE_NORMS=1` |
| FP8 ROW MLP | yes (TP2 needs the ROW scale-offset fix in `functional/mlp.py`) | GSM8K-400 TP4 90.5 %, TP2 91.75 %. Without the fix TP2 is 0.75 %: I/rank 9472 turns TKG column tiling off, and nkilib's non-tiled ROW down projection then reads the wrong scales for its last PSUM tile |
| FP8 KV cache | **no** | the K bias reaches several hundred in some layers; with scale 1.0 the FP8 K cache destroys accuracy |
| Sliding window | no | `use_sliding_window: true` is rejected |
| rope scaling (YaRN) | no | rejected |
| FP8 ROW attention, attention DP, DCP | no | rejected with a bias |

Serving recipe (1k-class prompts, `max_model_len` 4096):

```bash
export NEURON_SKIP_EFA_AFFINITY=1 VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.6 VLLM_NEURON_KV_REAL_ADMISSION=1 \
  VLLM_NEURON_MAX_PREFILLS_PER_BATCH=16 VLLM_NEURON_FUSE_DECODE_NORMS=1 VLLM_NEURON_FP8_ROW_MLP=1
vllm serve Qwen/Qwen2.5-7B-Instruct --tensor-parallel-size 4 --max-model-len 4096 \
  --max-num-batched-tokens 4096 --max-num-seqs 512 --no-enable-prefix-caching \
  --additional-config '{"neuron_config": {"on_device_sampling_config": {"max_top_k": 32},
                        "decode_context_length_buckets": [1024, 2048]}}'
```

- `decode_context_length_buckets` selects Model Runner V1 on 0.29. On V1, chat requests with `logprobs` fail
  (`IndexError` in the chat logprobs path); drop the buckets if you need logprobs.
- `max_num_seqs` 768 or 1024 (KV cap 0.6-0.65) loads but fails HBM allocations at run time under 1k/1k load.
