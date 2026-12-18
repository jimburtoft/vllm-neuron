# SPDX-License-Identifier: Apache-2.0
"""Amazon Ergo (MXFP4 release) contrib model for vllm-neuron (package ``ergo_mxfp4_neuron``).

Kept import-free: vLLM imports ``ergo_mxfp4_neuron.plugin`` in every process at startup, and that should not pull in
torch or the modeling code. Import ``ergo_mxfp4_neuron.model`` directly instead.
"""
