# SPDX-License-Identifier: Apache-2.0
"""
Ergo Config
===========

Checkpoint: ``Amazon-FMR/Ergo-bf16`` (and reduced derivatives): ``model_type: ergo``,
``architectures: ["ErgoForCausalLM"]``. Verified against transformers 5.25.1
``models/ergo/modular_ergo.py``.

  hidden 8192 / 64 layers / 64 Q heads / 8 KV heads / head_dim 128 / vocab 262144.
  Layer 0..num_dense_blocks-1: dense relu2 MLP (first_dense_intermediate_size).
  Other layers: MoE, sigmoid top-k router + e_score_correction_bias (selection only),
  renormalized, x moe_routed_scaling_factor; routed experts relu2(x@up)@down (no gate)
  with a per-expert RMSNorm on each route's output; shared expert relu2 MLP + RMSNorm.
  Attention: fused qkv, per-head q/k RMSNorm; (i+1) % 4 != 0 -> sliding window 512 with
  interleaved RoPE (theta 1e6); every 4th layer global attention with NO position embedding.
  Residual: input_ln -> attn -> post_attn_ln -> gate; pre_ffn_ln -> mlp -> post_ffn_ln -> gate.
  fp32 embeddings / norms / residual gates / router; rms_norm_eps 1e-12.

Reduced checkpoints (fewer layers / experts, e.g. ``tools/make_tiny_checkpoint.py``) keep the native tensor names
and set num_hidden_layers / num_experts / num_experts_per_tok.
"""

import json
from dataclasses import dataclass, field

import torch
from transformers import PretrainedConfig

from vllm_neuron.model.neuron_config import NeuronConfig

_SLIDING = "sliding_attention"
_FULL = "full_attention"


@dataclass
class ErgoConfig:
    vocab_size: int = 262144
    hidden_size: int = 8192
    num_hidden_layers: int = 64
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    head_dim: int = 128
    first_dense_intermediate_size: int = 32768
    num_dense_blocks: int = 1
    moe_intermediate_size: int = 4096
    shared_intermediate_size: int = 8192
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_routed_scaling_factor: float = 8**0.5
    moe_routing_method: str = "sigmoid_topk"
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-12
    rope_theta: float = 1_000_000.0
    sliding_window: int = 512
    global_attention_every_n_layers: int = 4
    global_attention_scale: float | None = None
    layer_types: list[str] | None = None
    mlp_layer_types: list[str] | None = None
    tie_word_embeddings: bool = False
    # Routed experts stored in the native MXFP4 release layout (reduced checkpoints from make_reduced.py
    # with ERGO_SRC_REPO=Amazon-FMR/Ergo set "ergo_experts_mxfp4": true).
    experts_mxfp4: bool = False

    torch_dtype: torch.dtype = torch.bfloat16
    neuron_config: NeuronConfig | None = None
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.layer_types is None:
            self.layer_types = [
                _SLIDING if (i + 1) % self.global_attention_every_n_layers else _FULL
                for i in range(self.num_hidden_layers)
            ]
        if self.mlp_layer_types is None:
            self.mlp_layer_types = [
                "dense" if i < self.num_dense_blocks else "sparse" for i in range(self.num_hidden_layers)
            ]
        self.layer_types = list(self.layer_types)[: self.num_hidden_layers]
        self.mlp_layer_types = list(self.mlp_layer_types)[: self.num_hidden_layers]
        self.validate()

    # Attributes read by the shared Gemma3 attention module.
    @property
    def query_pre_attn_scalar(self) -> float:
        return float(self.head_dim)

    def is_sliding(self, layer_idx: int) -> bool:
        return self.layer_types[layer_idx] == _SLIDING

    def is_dense(self, layer_idx: int) -> bool:
        return self.mlp_layer_types[layer_idx] == "dense"

    def validate(self) -> None:
        assert self.num_attention_heads % self.num_key_value_heads == 0
        assert self.head_dim % 2 == 0
        assert len(self.layer_types) == self.num_hidden_layers
        assert len(self.mlp_layer_types) == self.num_hidden_layers
        assert set(self.layer_types) <= {_SLIDING, _FULL}, sorted(set(self.layer_types))
        assert set(self.mlp_layer_types) <= {"dense", "sparse"}, sorted(set(self.mlp_layer_types))
        assert self.num_experts_per_tok <= self.num_experts
        if self.moe_routing_method != "sigmoid_topk":
            raise NotImplementedError(f"Ergo moe_routing_method {self.moe_routing_method!r} is not implemented")
        if self.global_attention_scale is not None:
            raise NotImplementedError("Ergo global_attention_scale is not implemented (release checkpoints set null)")
        if self.tie_word_embeddings:
            raise NotImplementedError("Ergo with tied embeddings is not implemented")

    def summary(self) -> str:
        n = self.num_hidden_layers
        return (
            f"layers={n} dense={sum(self.is_dense(i) for i in range(n))} "
            f"sliding={sum(self.is_sliding(i) for i in range(n))} window={self.sliding_window} "
            f"heads={self.num_attention_heads}/{self.num_key_value_heads} d={self.head_dim} "
            f"experts={self.num_experts} top{self.num_experts_per_tok} I={self.moe_intermediate_size} "
            f"shared={self.shared_intermediate_size} dense_I={self.first_dense_intermediate_size} "
            f"scale={self.moe_routed_scaling_factor:.6f} theta={self.rope_theta} eps={self.rms_norm_eps}"
        )

    @classmethod
    def from_configs(cls, hf_config, neuron_config: NeuronConfig | None = None) -> "ErgoConfig":
        if isinstance(hf_config, (str, bytes)):
            with open(hf_config) as f:
                d = json.load(f)
        elif isinstance(hf_config, PretrainedConfig):
            d = hf_config.to_dict()
            dt = getattr(hf_config, "torch_dtype", None) or getattr(hf_config, "dtype", None)
            if dt is not None:
                d["torch_dtype"] = dt
        else:
            d = dict(hf_config)
        d = dict(d)
        qc = d.get("quantization_config") or {}
        if d.get("ergo_experts_mxfp4") or (isinstance(qc, dict) and qc.get("quant_method") == "mxfp4"):
            # the MXFP4 release (``Amazon-FMR/Ergo``): routed experts stay packed E2M1 + UE8M0 scales
            d["experts_mxfp4"] = True
        if "local_attention_window" in d and "sliding_window" not in d:
            d["sliding_window"] = d["local_attention_window"]
        # rope theta: flat (release), nested (transformers >= 5.25), or our patched HF config.
        theta = d.get("ergo_rope_theta") or d.get("rope_theta")
        rp = d.get("rope_parameters")
        if theta is None and isinstance(rp, dict):
            sl = rp.get(_SLIDING) if _SLIDING in rp else rp
            if isinstance(sl, dict):
                theta = sl.get("rope_theta")
        if theta is not None:
            d["rope_theta"] = float(theta)
        if isinstance(d.get("torch_dtype"), str):
            d["torch_dtype"] = getattr(torch, d["torch_dtype"])
        if d.get("torch_dtype") not in (torch.bfloat16,):
            # Weights are served in bf16 (fp32-designated tensors stay fp32 regardless).
            d["torch_dtype"] = torch.bfloat16
        names = {f.name for f in cls.__dataclass_fields__.values()}
        kw = {k: v for k, v in d.items() if k in names and k not in ("extra", "neuron_config")}
        kw["neuron_config"] = neuron_config
        return cls(**kw)
