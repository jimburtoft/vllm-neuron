# SPDX-License-Identifier: Apache-2.0
"""
Centralized patch management for vllm-neuron.

All monkey-patches to upstream vLLM are registered here. Startup-critical
patches use vLLM's general-plugin hook so they are applied in spawned engine,
API, and worker processes.
"""

from vllm.logger import init_logger

logger = init_logger(__name__)


def apply_patches():
    """Apply all vllm-neuron patches to upstream vLLM."""
    from vllm_neuron.vllm.patches.dp_load_balancer_patch import (
        apply_dp_load_balancer_patch,
    )

    apply_dp_load_balancer_patch()

    # MultiConnector rebuilds its children's stats in the API server by class name.
    from vllm_neuron.vllm.kv_connector import register_neuron_connectors

    register_neuron_connectors()

    from vllm_neuron.vllm.patches.qwen3_vl_processor_patch import (
        apply_qwen3_vl_processor_patch,
    )

    apply_qwen3_vl_processor_patch()

    from vllm_neuron.vllm.patches.kill_process_tree_patch import (
        apply_kill_process_tree_patch,
    )

    apply_kill_process_tree_patch()

    # SOV-Transcribe: register the HF config class of model_type
    # "sovereignai_transcribe" with AutoConfig. vLLM reads the checkpoint config
    # after the general plugins load, so the model loads without
    # trust_remote_code. The import loads transformers only.
    from vllm_neuron.model.sov_transcribe.configuration import register_config

    register_config()

    # SOV-Transcribe: register the architecture in every process. Upstream vLLM
    # does not know it, and ModelConfig validation (API server) and the encoder
    # budget (EngineCore) read the registry before the Neuron worker registers
    # the Neuron model classes. The class path is a string, so no model module
    # loads here.
    from vllm.model_executor.models.registry import ModelRegistry

    ModelRegistry.register_model(
        "SovereignAITranscribeForConditionalGeneration",
        "vllm_neuron.model.sov_transcribe:SovereignAITranscribeForConditionalGeneration",
    )

    from vllm_neuron.vllm.patches.torchcodec_probe_patch import (
        apply_torchcodec_probe_patch,
    )

    apply_torchcodec_probe_patch()

    # patches/jf_grammar_patch.py wraps a specific
    # StructuredOutputManager and is applied from NeuronScheduler.__init__.

    # patches/xgrammar_special_tokens_patch.py is applied from NeuronScheduler.__init__,
    # because only a server with structured outputs needs it, and apply_patches() gets
    # no config.

    # patches/shm_reader_spin_patch.py is applied from NeuronWorker.init_device and from the
    # Neuron run_engine_core wrapper, not here: it has to take effect before a process builds
    # a MessageQueue reader, and importing shm_broadcast this early can raise. It is
    # idempotent, so both sites are safe.

    # patches/persistent_key_recorder_patch.py is applied from ManifestWriter.arm_ledger, not
    # here: it is needed only when VLLM_NEURON_MANIFEST_DIR turns the compile manifest on.
