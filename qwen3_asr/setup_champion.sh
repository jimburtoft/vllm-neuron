#!/usr/bin/env bash
# Set up the Qwen3-ASR champion stack on a trn2 host or inside a vllm-neuron 0.32 / SDK 2.34 environment.
#   vllm-neuron: this checkout (jimburtoft/vllm-neuron, branch qwen3-asr/0.32-champion)
#   nkilib:      jimburtoft/nki-library, branch qwen3-asr/2.34-champion (overlay on the SDK 2.34 nkilib)
# Usage:  source qwen3_asr/setup_champion.sh [nkilib_dir]
# Requires: an SDK 2.34 Python env with vllm 0.32.0, nki 0.8.x and the matching neuronx-cc (the SDK 2.34 DLAMI
#           vLLM venv or the 2.34 vLLM container).
set -e
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
NKI_DIR=${1:-$HERE/../nki-library}
if [ ! -d "$NKI_DIR/src/nkilib_src/nkilib" ]; then
  git clone -q -b qwen3-asr/2.34-champion https://github.com/jimburtoft/nki-library.git "$NKI_DIR"
fi
python - <<PY
import sys
import nki, vllm
v = nki.__version__
if not v.startswith("0.8."):
    sys.exit(f"nki {v}: the champion nkilib is built against SDK 2.34 (nki 0.8.x)")
if not vllm.__version__.startswith("0.32."):
    sys.exit(f"vllm {vllm.__version__}: this branch is built against vllm 0.32")
print("nki", v, "| vllm", vllm.__version__)
PY
# SDK 2.34 ships nkilib inside the nki 0.8 wheel as the top-level package "nkilib" (site-packages/nkilib, no
# nkilib_src). The champion copy lives under src/nkilib_src/nkilib in the nki-library tree; put it first on the path
# so it shadows the bundled copy. Nothing is reinstalled.
export PYTHONPATH="$HERE:$NKI_DIR/src/nkilib_src${PYTHONPATH:+:$PYTHONPATH}"
# A modified nkilib needs PRIVATE NKI caches: the NKI trace-cache key does not hash nkilib source, so a
# shared cache silently serves the stock kernels. The same holds for the NKI kernels in this tree (fused encoder
# attention, conv frontend, lm_head + argmax) and for the vLLM compile cache (keyed on the FX graph, not on kernel
# source). Key all three on both revisions, plus a hash of uncommitted changes, so an edit or a branch switch
# never reuses a stale kernel.
_rev() { local r d; r=$(git -C "$1" rev-parse --short HEAD 2>/dev/null || echo nogit)
  d=$(git -C "$1" diff HEAD 2>/dev/null | sha1sum | cut -c1-6); [ "$d" = "da39a3" ] && echo "$r" || echo "$r-$d"; }
REV="vn$(_rev "$HERE")_nk$(_rev "$NKI_DIR")"
export NKI_TRACE_CACHE_URL=${NKI_TRACE_CACHE_URL:-$HOME/.cache/qwen3-asr-champion/$REV/nki_trace}
export NKI_COMPILE_CACHE_URL=${NKI_COMPILE_CACHE_URL:-$HOME/.cache/qwen3-asr-champion/$REV/nki_compile}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$HOME/.cache/qwen3-asr-champion/$REV/vllm}
mkdir -p "$NKI_TRACE_CACHE_URL" "$NKI_COMPILE_CACHE_URL" "$VLLM_CACHE_ROOT"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}   # required on trn2.3xlarge (12 vCPU)
# FP8 KV (opt-in at serve time: --kv-cache-dtype fp8_e4m3 + "fp8_packed_kv": true) needs this on trn2 so NKI maps
# torch.float8_e4m3fn to the trn2 fp8 type. It only affects FP8 tensors, so it is safe to set for bf16 KV as well.
export UNSAFE_FP8FNCAST=${UNSAFE_FP8FNCAST:-1}
# Turn off the runtime's low-latency completion polling. Its per-worker polling thread uses ~0.64 vCPU each, and the
# 12-vCPU trn2.3xlarge host was saturated at 8 replicas (measured on SDK 2.33: +4.1 % RTFx, WER unchanged, also better
# single stream). Not yet re-measured on SDK 2.34.
export NEURON_RT_XU_WORKER_ENABLE_LOW_LATENCY_COMPLETION=${NEURON_RT_XU_WORKER_ENABLE_LOW_LATENCY_COMPLETION:-0}
# Defaults on this branch (each has an off switch):
#   VLLM_NEURON_MM_ASYNC_REORDER=0        turns off the in-graph async decode reorder (V1 runner).
#   VLLM_NEURON_ASYNC_PREFILL_REORDER=0   turns off the async prefill->decode reorder (V1 runner).
#   VLLM_NEURON_QWEN3_ASR_PREFILL_OPT=none turns off the full-prefill KV write in whole blocks.
#   VLLM_NEURON_QWEN3_ASR_ENC_ATTN=cte    returns the encoder to the attention_cte path.
# Opt-in: VLLM_NEURON_QWEN3_ASR_LMHEAD=fused, VLLM_NEURON_QWEN3_ASR_ENC_CONV=nki, VLLM_NEURON_QWEN3_ASR_PREFILL_OPT
# (mlpfuse,gqa), packed prefill (VLLM_NEURON_MAX_PREFILLS_PER_BATCH, VLLM_NEURON_PACK_MULTIMODAL=1,
# VLLM_NEURON_PACKED_PREFILL_MAX_TOKENS). See QWEN3_ASR_FIXES.md "Recommended settings".
# vllm-neuron 0.32 notes: Model Runner V2 is the default for Qwen3-ASR and LNC=1 is the default on trn2 (set
# NEURON_LOGICAL_NC_CONFIG=2 explicitly for an LNC=2 recipe). Configure the audio encoder with encoder_graph_shapes;
# num_encoder_input_buckets / encoder_attention_block_size are deprecated in 0.32.
# Serve 30 s clips with "num_batched_tokens_buckets": [128,256,416,512,1024] (a 30 s prompt is 403 tokens; 416 instead
# of 512 made each prefill 11 % faster on SDK 2.33).
# Speculative decoding (DFlash draft) is OFF unless you pass --speculative-config. vllm-neuron 0.32 serves a
# multimodal model with speculative decoding on the V1 runner only (it falls back from Model Runner V2 by itself).
python - <<PY
import nkilib, vllm_neuron
assert nkilib.__file__.startswith("$NKI_DIR"), f"nkilib resolves to {nkilib.__file__}, not the champion"
assert vllm_neuron.__file__.startswith("$HERE"), f"vllm_neuron resolves to {vllm_neuron.__file__}"
import nkilib.core.qkv.qkv_tkg as q, nkilib.core.mlp.mlp_tkg.mlp_tkg as m
assert "_qkv_projection_weight_stationary_b1" in dir(q) and "_use_b1_down_column_tiling" in dir(m), "champion kernels missing"
import nkilib.core.attention.attention_tkg as at
assert "fp8st" in at._CR17_FLAGS and "dt4" in at._CR17_FLAGS, f"batched-decode flags {at._CR17_FLAGS}"
print("champion OK: vllm_neuron", vllm_neuron.__file__, "| nkilib", nkilib.__file__, "| rev $REV")
PY
set +e
