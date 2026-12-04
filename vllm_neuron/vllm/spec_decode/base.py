# SPDX-License-Identifier: Apache-2.0
"""Common base for speculative-decode proposers on the vLLM-Neuron backend.

A *proposer* owns the draft model and the per-decode-step ``propose`` that turns
the target model's output (sampled tokens + a hidden state) into speculative
draft tokens. EAGLE3 was the first (and long the only) method; ``SpecProposer``
factors out the state and surface shared by every method so a second method
(e.g. Gemma4 MTP) can subclass rather than duplicate the runner-facing contract.

The runner (``neuron_model_runner.py``) drives a proposer through this surface:
``load_model``, ``propose``, ``warmup``, ``graph_extract``,
``validate_same_kv_cache_group``, and the ``attn_layer_names`` / ``model``
attributes. Subclasses implement the method-specific pieces; the shared
construction lives here.
"""

import torch
from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_world_group


class SpecProposer:
    """Base class for speculative-decode proposers.

    Subclasses set ``self.method`` semantics (which speculative method they
    serve) and implement ``load_model`` / ``propose`` / ``warmup`` /
    ``graph_extract`` / ``validate_same_kv_cache_group``.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        on_device_sampling: bool = True,
    ):
        self.vllm_config = vllm_config
        self.speculative_config = vllm_config.speculative_config
        assert self.speculative_config is not None

        self.draft_model_config = self.speculative_config.draft_model_config
        self.method = self.speculative_config.method

        self.device = device
        self.on_device_sampling = on_device_sampling
        self.num_speculative_tokens = self.speculative_config.num_speculative_tokens

        # Attention-layer names owned by the draft model. Populated in
        # ``load_model`` once the draft's layer count / naming is known.
        self.attn_layer_names: list[str] = []
        self.capture_backend_model = None

        # We pass rank as a tensor input to avoid it becoming a constant.
        # TODO: Update dist.get_rank() to avoid becoming a constant during
        # lowering, and remove this.
        world_group = get_world_group()
        world_rank = world_group.rank if world_group else 0
        self.rank_tensor = torch.tensor(
            world_rank, dtype=torch.int32, device=self.device
        )
