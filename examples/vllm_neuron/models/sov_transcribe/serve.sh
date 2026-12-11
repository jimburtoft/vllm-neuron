#!/usr/bin/env bash
# Serve SOV-Transcribe-1 + DFlash on one Trainium2 device (TP=4, LNC=2) with the vLLM 0.32 Neuron plugin.
# usage: serve.sh latency|throughput [extra vllm serve args...]
#   latency     one request at a time (max_num_seqs 1, max_model_len 16384, BF16 KV)
#   throughput  many concurrent requests (max_num_seqs 64, max_model_len 8192, FP8 KV, FP8 experts)
# Env: PORT (8000), VLLM_CACHE_ROOT (compiled graphs), NEURON_VISIBLE_DEVICES (core range, e.g. 4-7 for device 1).
set -euo pipefail
MODE=${1:?latency|throughput}; shift
MODEL=${MODEL:-salesforce-sovereign-intelligence/SOV-Transcribe-1}
DRAFT=${DRAFT:-salesforce-sovereign-intelligence/SOV-Transcribe-1-DFlash}
export NEURON_LOGICAL_NC_CONFIG=2 NEURON_SKIP_EFA_AFFINITY=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=8
export VLLM_MAX_AUDIO_DECODE_DURATION_S=1800
# MoE decode / verify: each routed expert is read once per step
export VLLM_NEURON_GEMMA4_MOE_DECODE=dedup VLLM_NEURON_GEMMA4_MOE_DEDUP_MIN_TOKENS=1 VLLM_NEURON_GEMMA4_ROUTER=exact
export VLLM_NEURON_GEMMA4_MOE_DEDUP_SLOTS=88 VLLM_NEURON_GEMMA4_MOE_CTE_BLOCK=auto VLLM_NEURON_GEMMA4_MOE_CTE_SKIP_WEIGHT=1
# DFlash draft step
export VLLM_NEURON_DFLASH_FAST_MASK=1 VLLM_NEURON_DFLASH_MASK_U8=1 VLLM_NEURON_DFLASH_SHARDED_ARGMAX=1 VLLM_NEURON_DFLASH_SKIP_BLOCK_KV_WRITE=1
# Decode: sharded greedy argmax (requires max_logprobs 0) and one attention mask per step
export VLLM_NEURON_GEMMA4_SHARDED_GREEDY=1 VLLM_NEURON_GEMMA4_PREGEN_MASK=1
# Prefill / encoder
export VLLM_NEURON_SOV_TRANSCRIBE_ENCODER_DMAJOR=1 VLLM_NEURON_GEMMA4_PREFILL_ROUTER=nki8
ENC='{"encoder_graph_shapes": [[375, 1], [375, 2], [375, 4], [375, 8], [375, 20]], "tp_size": 4, "dp_size": 1}'
NC='"quantization": "bf16", "num_batched_tokens_buckets": [512, 1024, 2048, 4096, 8192], "on_device_sampling_config": {"all_greedy": true}, "max_logprobs": 0'
if [ "$MODE" = latency ]; then
  # Verify width: 15 drafts, 7 from 2279 prompt tokens (3 min of audio), 5 from 3029 (4 min) when STABLE_H2D is on
  export VLLM_NEURON_DFLASH_LONG_PROMPT_TOKENS=2279 VLLM_NEURON_DFLASH_LONG_VERIFY_TOKENS=7
  if [ "${STABLE_H2D:-1}" = 1 ]; then
    # Fixed device addresses for the per-step inputs and small outputs, so the runtime keeps its DMA rings
    # cached instead of rebuilding them each step; needs the persistent draft-feature buffer
    export VLLM_NEURON_STABLE_H2D=1 VLLM_NEURON_AUX_HIDDEN_BUF=1 VLLM_NEURON_DFLASH_VERIFY_TIERS=3029:5
  fi
  export VLLM_NEURON_GEMMA4_MOE_DEDUP_KMAJOR=1
  # 16-draft verify steps unroll 40 expert slots instead of 88 (the 7-draft steps keep 88)
  export VLLM_NEURON_GEMMA4_MOE_DEDUP_SLOTS_WIDE=40 VLLM_NEURON_GEMMA4_MOE_DEDUP_SLOTS_WIDE_MIN_ROWS=16
  # Item-loop prefill MoE with FP8 expert weights (precision change)
  export VLLM_NEURON_GEMMA4_MOE_FP8=1 VLLM_NEURON_GEMMA4_MOE_PREFILL=itemloop VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_MAX_TOKENS=8192
  export VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_SLOTS=64 VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_SLOTS_MAX_TOKENS=512 VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_UNROLL=8
  export VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_SPLIT_QUEUES=0 VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_GU_SPLIT=4 VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_OUT_BF16=1
  export VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_TABLES=router VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_META_ARITH=1 VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_DEINT_ARITH=1
  export VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_META_SBUF=1 VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_ROW_PAIRS=1
  export VLLM_NEURON_GEMMA4_PREFILL_NORM_TOKEN_MAJOR=1 VLLM_NEURON_GEMMA4_PREFILL_NORM_KERNEL=1 VLLM_NEURON_GEMMA4_PREFILL_NORM_MAX_TOKENS=512
  # Unpadded hidden size in the MoE kernels, one-kernel item tables, fused prefill router, fused QKV at 2 KV heads per rank
  export VLLM_NEURON_GEMMA4_MOE_HIDDEN_TILE=128 VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_TABLES_KERNEL=1 VLLM_NEURON_GEMMA4_FUSED_QKV_KV2=1
  export VLLM_NEURON_GEMMA4_PREFILL_ROUTER=nkif
  export VLLM_NEURON_FIRST_CHUNK_FULL_PREFILL=1 VLLM_NEURON_FIRST_CHUNK_FULL_PREFILL_MAX_TOKENS=2048
  # A 2304-token prefill bucket fits the 3-minute prompt (2279 tokens) instead of padding it to 4096
  NC="${NC/\[512, 1024, 2048, 4096, 8192\]/[512, 1024, 2048, 2304, 4096, 8192]}"
  NC="$NC, \"num_seqs_buckets\": [1], \"decode_context_length_buckets\": [2048, 4096, 8192]"
  ARGS=(--max-model-len 16384 --max-num-seqs 1 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.8 --disable-hybrid-kv-cache-manager)
  K=15
elif [ "$MODE" = throughput ]; then
  # Real-peak KV admission (sliding-window groups shrink after prefill), hybrid KV pool
  export VLLM_NEURON_SWA_REAL_ADMISSION=1 VLLM_NEURON_ADMISSION_DECODE_ONLY=1 VLLM_NEURON_GEMMA4_KV_SAME_SHAPE=1
  export VLLM_NEURON_SWA_TRIM_IN_FULL_GROUP=0 VLLM_NEURON_RESERVED_HEADROOM_GIB=5.0 VLLM_NEURON_DISABLE_PARALLEL_TRACE=1
  export VLLM_NEURON_GEMMA4_MOE_DEDUP_SKIP_PAD=1
  # Attention verify kernel: batched K transpose, d-contiguous output store; fused MoE / attention epilogues
  export NKILIB_ATTN_TKG_GROUP_KTP=1 NKILIB_ATTN_TKG_BHSD=1
  export VLLM_NEURON_GEMMA4_MOE_EPILOGUE_KERNEL=1 VLLM_NEURON_GEMMA4_ATTN_EPILOGUE_KERNEL=1
  # DFlash: persistent draft-feature buffer, window-trimmed sliding draft layers, LM head on verified rows only
  export VLLM_NEURON_AUX_HIDDEN_BUF=1 VLLM_NEURON_DFLASH_SWA_TRIM=1 VLLM_NEURON_DFLASH_TRIM_HEAD=1
  [ "${STABLE_H2D:-0}" = 1 ] && export VLLM_NEURON_STABLE_H2D=1
  # FP8 expert weights (precision change): FP8 x FP8 double_row decode, FP8 item-loop prefill. The freed HBM holds 64 sequences.
  export VLLM_NEURON_GEMMA4_MOE_FP8=1 VLLM_NEURON_GEMMA4_MOE_X_FP8=1 VLLM_NEURON_GEMMA4_MOE_PREFILL=itemloop
  export VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_MAX_TOKENS=8192 VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_SLOTS=64 VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_SLOTS_MAX_TOKENS=512
  export VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_UNROLL=8 VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_SPLIT_QUEUES=0 VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_GU_SPLIT=4
  export VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_OUT_BF16=1 VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_TABLES=router VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_META_ARITH=1
  export VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_DEINT_ARITH=1 VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_META_SBUF=1 VLLM_NEURON_GEMMA4_MOE_ITEMLOOP_ROW_PAIRS=1
  export VLLM_NEURON_GEMMA4_MOE_DEDUP_MAX_TOKENS=512
  # Up to 4 short prompts in one prefill step
  export VLLM_NEURON_MAX_PREFILLS_PER_BATCH=4 VLLM_NEURON_PACKED_PREFILL_MAX_TOKENS=2048
  NC="$NC, \"num_seqs_buckets\": [1, 16, 32, 48, 64]"
  ARGS=(--max-model-len 8192 --max-num-seqs 64 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.9 --kv-cache-dtype fp8)
  K=7
else
  echo "usage: serve.sh latency|throughput" >&2; exit 1
fi
exec vllm serve "$MODEL" --served-model-name sov --tensor-parallel-size 4 --dtype bfloat16 \
  --limit-mm-per-prompt '{"audio": 1}' --no-enable-prefix-caching --mm-processor-cache-gb 0 \
  --additional-config "{\"neuron_config\": {$NC}, \"encoder_neuron_config\": $ENC}" \
  --speculative-config "{\"method\": \"dflash\", \"model\": \"$DRAFT\", \"num_speculative_tokens\": $K}" \
  --port "${PORT:-8000}" "${ARGS[@]}" "$@"
