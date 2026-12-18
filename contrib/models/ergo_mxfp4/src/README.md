# `ergo_mxfp4_neuron` source

See the [folder README](../README.md) for usage, layout and results.

Environment switches (read at trace time; the defaults are the tested configuration):

| Variable | Default | Meaning |
|---|---|---|
| `ERGO_MOE_EPG` | `1` | expert groups (16 on trn2.48xlarge at TP 64; must equal `neuron_config.ep_degree`) |
| `ERGO_FP8` | (empty) | comma list of FP8 weight groups: `shared`, `dense`, `attn` (`shared,dense` tested) |
| `ERGO_EPG_DEC_GROUPED` | `1` | decode MoE in the in-device expert-group layout |
| `ERGO_EPG_BLOCKS` | `1` | prefill MoE with token-grouped expert blocks |
| `ERGO_EPG_HSPLIT` | `1` | fallback prefill MoE with the H-split combine (when blocks are off) |
| `ERGO_EPG_NB_TIGHT` | `0` | size the prefill block budget to balanced routing (smaller reduce-scatter, but slower prefill measured) |
| `ERGO_EPG_BLOCKS_GATHER` | `0` | gather token rows inside the kernel (measured slower than the host gather) |
| `ERGO_EPG_COMBINE_MM_MAX_T` | `1024` | prefill steps up to this many tokens combine with a one-hot matmul, longer ones by a per-token gather |
| `ERGO_LM_HEAD_FP32` | `1` | fp32 LM-head output |
| `ERGO_MXFP4_REGISTER_DEFAULT` | `1` | also register the checkpoint's `ErgoForCausalLM` name |
