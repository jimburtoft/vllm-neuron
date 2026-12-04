# SPDX-License-Identifier: Apache-2.0
import os

from .llama3 import LlamaForCausalLM
from .gpt_oss import GptOssForCausalLM
from .llama3 import Eagle3LlamaForCausalLM, PEagleLlamaForCausalLM
from .qwen3 import DFlashQwen3ForCausalLM, Qwen3ForCausalLM
from .qwen3_vl import Qwen3VLForConditionalGeneration
from .qwen3_asr import Qwen3ASRForConditionalGeneration
from .gemma4 import Gemma4AssistantForCausalLM, Gemma4ForConditionalGeneration
from .sov_transcribe import SovereignAITranscribeForConditionalGeneration


def get_models() -> list[tuple[str, type]]:
    """Return a list of available model classes.

    Returns:
        list[tuple[str, type]]: A list of tuples containing model names and their corresponding classes.
            Each tuple contains (model_name, model_class) where:
            - model_name (str): The string identifier for the model, compatible with Hugging Face transformers architecture
            - model_class (type): The actual model class implementation
    """
    models = [
        ("LlamaForCausalLM", LlamaForCausalLM),
        ("GptOssForCausalLM", GptOssForCausalLM),
        ("Eagle3LlamaForCausalLM", Eagle3LlamaForCausalLM),
        ("PEagleLlamaForCausalLM", PEagleLlamaForCausalLM),
        ("DFlashDraftModel", DFlashQwen3ForCausalLM),
        ("Qwen3ForCausalLM", Qwen3ForCausalLM),
        ("Qwen3VLForConditionalGeneration", Qwen3VLForConditionalGeneration),
        ("Qwen3ASRForConditionalGeneration", Qwen3ASRForConditionalGeneration),
        ("Gemma4ForConditionalGeneration", Gemma4ForConditionalGeneration),
        # A text-only Gemma4 checkpoint declares "Gemma4ForCausalLM".
        ("Gemma4ForCausalLM", Gemma4ForConditionalGeneration),
        ("Gemma4AssistantForCausalLM", Gemma4AssistantForCausalLM),
        # Upstream SpeculativeConfig rewrites the gemma4 assistant draft's
        # architecture to "Gemma4MTPModel". Map that name to the same drafter class.
        ("Gemma4MTPModel", Gemma4AssistantForCausalLM),
        (
            "SovereignAITranscribeForConditionalGeneration",
            SovereignAITranscribeForConditionalGeneration,
        ),
    ]

    # SyntheticNeuronModel is a testing-only model that replaces real neural
    # network computation with deterministic KV cache fill/verify. Useful for
    # validating infrastructure (KV transfer, sharding, block management)
    # without requiring model weights or compilation.
    # Not for production inference — gated to avoid exposing to customers.
    if os.environ.get("VLLM_NEURON_SYNTHETIC_MODEL") == "1":
        from .synthetic import SyntheticNeuronModel
        from .synthetic.hybrid import (
            SyntheticHybridMTPNeuronModel,
            SyntheticHybridNeuronModel,
        )
        from .synthetic.synthetic_stacked import SyntheticStackedNeuronModel

        models.append(("SyntheticNeuronModel", SyntheticNeuronModel))
        # SyntheticStackedNeuronModel — synthetic subclass with the GK stacked-KV
        # layout, for the non-GK-prefill -> GK-decode KV-cache adaptor DI test.
        models.append(("SyntheticStackedNeuronModel", SyntheticStackedNeuronModel))
        # SyntheticHybridNeuronModel is a Kimi-like hybrid (recurrent + attention)
        # test model. Its output is an exact function of the request history, so
        # the tests of the recurrent cache compare each token with a CPU reference.
        # SyntheticHybridMTPNeuronModel is its MTP draft.
        models.append(("SyntheticHybridNeuronModel", SyntheticHybridNeuronModel))
        models.append(("SyntheticHybridMTPNeuronModel", SyntheticHybridMTPNeuronModel))

    return models
