# SPDX-License-Identifier: Apache-2.0
"""HF config + tokenizer registration for Ergo.

transformers added ``ErgoConfig`` / ``ErgoTokenizer`` in 5.25. vLLM 0.32 pins transformers < 5.20 (the SDK 2.34
DLAMI ships 5.19), so ``AutoConfig`` and ``AutoTokenizer`` do not know
``model_type: ergo`` / ``tokenizer_class: ErgoTokenizer``. This module provides
minimal equivalents and registers them (idempotent; safe in every process).

The checkpoint config is flat (``rope_theta`` at the top, no ``layer_types``);
the global layers use no position embedding. We keep a plain dict-style config
and do not hand vLLM a nested ``rope_parameters`` (its validator rejects a
``None`` sub-dict).
"""

from __future__ import annotations

import logging

from transformers import AutoConfig, PretrainedConfig

logger = logging.getLogger(__name__)


class ErgoHFConfig(PretrainedConfig):
    model_type = "ergo"
    keys_to_ignore_at_inference = ["past_key_values"]
    attribute_map = {"local_attention_window": "sliding_window"}

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 8192,
        num_hidden_layers: int = 64,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        first_dense_intermediate_size: int = 32768,
        num_dense_blocks: int = 1,
        moe_intermediate_size: int = 4096,
        intermediate_size: int = 4096,
        shared_intermediate_size: int = 8192,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        moe_routed_scaling_factor: float = 8**0.5,
        moe_routing_method: str = "sigmoid_topk",
        max_position_embeddings: int = 1048576,
        rms_norm_eps: float = 1e-12,
        rope_theta: float = 1_000_000.0,
        sliding_window: int = 512,
        global_attention_every_n_layers: int = 4,
        global_attention_scale: float | None = None,
        layer_types: list[str] | None = None,
        mlp_layer_types: list[str] | None = None,
        tie_word_embeddings: bool = False,
        pad_token_id: int | None = 0,
        eos_token_id=1,
        bos_token_id: int | None = 2,
        **kwargs,
    ):
        rp = kwargs.pop("rope_parameters", None)
        if isinstance(rp, dict):
            # transformers >= 5.25 nested form: {"sliding_attention": {...}, "full_attention": None}
            sl = rp.get("sliding_attention") if "sliding_attention" in rp else rp
            if isinstance(sl, dict) and "rope_theta" in sl:
                rope_theta = float(sl["rope_theta"])
        kwargs.pop("rope_scaling", None)
        # The MXFP4 release declares quantization_config {"quant_method": "mxfp4"}. This port reads the packed
        # E2M1 experts itself (NKI MX expert kernels), so hide it from vLLM's quantization machinery (which has no
        # Neuron MXFP4 method) and record it as ``ergo_experts_mxfp4`` instead.
        qc = kwargs.pop("quantization_config", None)
        if isinstance(qc, dict) and qc.get("quant_method") == "mxfp4":
            kwargs["ergo_experts_mxfp4"] = True
        elif qc is not None:
            kwargs["quantization_config"] = qc
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.first_dense_intermediate_size = first_dense_intermediate_size
        self.num_dense_blocks = num_dense_blocks
        self.moe_intermediate_size = moe_intermediate_size
        self.intermediate_size = intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_routed_scaling_factor = moe_routed_scaling_factor
        self.moe_routing_method = moe_routing_method
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.ergo_rope_theta = float(rope_theta)
        self.sliding_window = sliding_window
        self.global_attention_every_n_layers = global_attention_every_n_layers
        self.global_attention_scale = global_attention_scale
        if layer_types is None:
            layer_types = [
                "sliding_attention" if (i + 1) % global_attention_every_n_layers else "full_attention"
                for i in range(num_hidden_layers)
            ]
        if mlp_layer_types is None:
            mlp_layer_types = ["dense" if i < num_dense_blocks else "sparse" for i in range(num_hidden_layers)]
        self.layer_types = list(layer_types)[:num_hidden_layers]
        self.mlp_layer_types = list(mlp_layer_types)[:num_hidden_layers]
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            bos_token_id=bos_token_id,
            **kwargs,
        )


def _register_tokenizer() -> None:
    """Map ``tokenizer_class: ErgoTokenizer`` to the generic tokenizers backend.

    The Ergo ``tokenizer.json`` is a complete fast tokenizer (BPE + byte fallback,
    normalizer and decoder included), so ``TokenizersBackend`` loads it as-is.
    """
    try:
        from transformers.models.auto import tokenization_auto as ta
        from transformers.tokenization_utils_tokenizers import TokenizersBackend
    except Exception:  # pragma: no cover
        return
    reg = getattr(ta, "REGISTERED_TOKENIZER_CLASSES", None)
    if isinstance(reg, dict) and "ErgoTokenizer" not in reg:
        reg["ErgoTokenizer"] = TokenizersBackend


def _strip_mxfp4_quantization_in_vllm_get_config() -> None:
    """vLLM's ``get_config`` re-attaches ``quantization_config`` from the raw ``config.json`` after parsing, and
    vLLM has no MXFP4 method for Neuron (it raises "mxfp4 quantization is currently not supported"). For
    ``model_type: ergo`` with ``quant_method: mxfp4`` only, drop it again and set ``ergo_experts_mxfp4``: this
    model reads the packed experts itself. Every other model is untouched."""
    try:
        from vllm.transformers_utils import config as vcfg
    except Exception:  # pragma: no cover - no vLLM (unit tests of the HF config alone)
        return
    if getattr(vcfg.get_config, "_ergo_mxfp4", False):
        return
    original = vcfg.get_config

    def get_config(*args, **kwargs):
        config = original(*args, **kwargs)
        qc = getattr(config, "quantization_config", None)
        if getattr(config, "model_type", None) == "ergo" and isinstance(qc, dict) and \
                str(qc.get("quant_method", "")).lower() == "mxfp4":
            del config.quantization_config
            config.ergo_experts_mxfp4 = True
        return config

    get_config._ergo_mxfp4 = True  # type: ignore[attr-defined]
    vcfg.get_config = get_config
    try:  # ModelConfig imported the name at module load
        from vllm.config import model as vmodel

        if getattr(vmodel, "get_config", None) is original:
            vmodel.get_config = get_config
    except Exception:  # pragma: no cover
        pass


def apply_ergo_config_patch() -> None:
    _strip_mxfp4_quantization_in_vllm_get_config()
    try:
        from transformers import ErgoConfig as _native  # noqa: F401  (transformers >= 5.25)

        return
    except ImportError:
        pass
    try:
        AutoConfig.register("ergo", ErgoHFConfig, exist_ok=True)
    except TypeError:  # older signature
        try:
            AutoConfig.register("ergo", ErgoHFConfig)
        except ValueError:
            pass
    except ValueError:
        pass
    _register_tokenizer()
