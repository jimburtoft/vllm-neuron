# SPDX-License-Identifier: Apache-2.0
"""Gemma4 MTP speculative-decode proposer for the vLLM-Neuron backend.

Mirrors ``EagleProposer`` but for the Gemma4 Multi-Token-Prediction draft head
(``google/gemma-4-31B-it-assistant``). Key differences from EAGLE3:

- The draft is **KV-shared**: it has no k/v projections and reads the *target*
  model's KV cache. Each draft layer aliases the last non-KV-shared target layer
  of the same attention type (sliding vs full) — see ``_setup_kv_sharing``.
- The target emits a **single final backbone hidden state** (not 3 aux layers).
- ``n_predict == 1`` (``num_speculative_tokens == 1``): exactly one draft
  forward per step at the single last target position, so there is no recurrent
  draft loop.
- The draft spans **two** KV-cache groups (sliding + full), unlike EAGLE3's
  single group, so ``validate_same_kv_cache_group`` is relaxed to a per-layer
  type-match.
- The drafter's input embedding is the **target's** backbone-dim embedding
  (shared post-load), matching upstream vLLM ``Gemma4MTP.embed_input_ids``.
"""

import contextlib
import logging
import time

import torch
import torch.nn as nn
from vllm.config import VllmConfig
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.kv_cache_interface import KVCacheConfig

from libtorch_neuronx_lite.compile.capture_backend import CaptureComplete
from libtorch_neuronx_lite import envs as libtorch_envs

from vllm_neuron import envs
from vllm_neuron.utils.neuron_utils import model_forward_context
from vllm_neuron.metrics import (
    MODEL_LOAD_SIZE,
    MODEL_LOAD_TIME,
    NEFF_EXECUTION_COUNT,
)
from vllm_neuron.model.neuron_config import NeuronConfig, OnDeviceSamplingConfig
from vllm_neuron.model.registry import get_models
from vllm_neuron.vllm.spec_decode.base import SpecProposer

logger = logging.getLogger(__name__)


class Gemma4Proposer(SpecProposer):
    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        on_device_sampling: bool = True,
    ):
        super().__init__(vllm_config, device, on_device_sampling)
        # method collapses to "mtp" upstream; the draft hf_config.model_type is
        # "gemma4_mtp" (see SpeculativeConfig.use_gemma4_mtp()).
        assert self.method == "mtp", (
            f"Gemma4Proposer requires method='mtp', got {self.method!r}"
        )
        # num_speculative_tokens (K) is a compile-time constant; the drafter's
        # forward unrolls a K-step recurrent loop (constant draft position +
        # backbone-hidden carry) into a single NEFF. K==1 runs the loop 0 times.
        assert self.num_speculative_tokens >= 1, (
            f"num_speculative_tokens must be >= 1, got {self.num_speculative_tokens}"
        )
        # draft layer idx -> target layer name it shares KV with. Filled in
        # load_model once the target's layer_types are known.
        self._kv_share_map: dict[int, str] = {}
        # A pure kv_producer only fills the KV cache for the transfer; the
        # consumer never sees its drafts.
        kv_cfg = vllm_config.kv_transfer_config
        self.kv_fill_only = bool(
            kv_cfg is not None and kv_cfg.is_kv_producer and not kv_cfg.is_kv_consumer
        )
        self._weight_load_intervals: list[tuple[float, float]] = []

    # -- Model load ----------------------------------------------------------

    @staticmethod
    def _num_hidden_layers(hf_config) -> int:
        """Gemma4 nests text params under ``text_config`` (the top-level config
        is multimodal), so ``num_hidden_layers`` is not at the top level."""
        text_config = getattr(hf_config, "text_config", hf_config)
        return text_config.num_hidden_layers

    def load_model(
        self,
        target_hidden_size: int,
        target_hidden_pad_groups: int = 1,
        compile_options: dict | None = None,
    ) -> None:
        # target_hidden_pad_groups is an EAGLE3 layout field. The Gemma4 drafter
        # reads the unpadded final hidden state, so it accepts the argument of
        # the runner and does not use it.
        del target_hidden_pad_groups
        target_num_layers = self._num_hidden_layers(
            self.vllm_config.model_config.hf_config
        )
        self.model = self.compile_and_load_draft_model(
            start_layer_idx=target_num_layers,
            target_hidden_size=target_hidden_size,
            compile_options=compile_options,
        )
        logger.info("Completed compilation for Gemma4 MTP draft model.")

        draft_num_layers = self._num_hidden_layers(self.draft_model_config.hf_config)
        self.attn_layer_names = [
            f"layers.{i}.self_attn"
            for i in range(target_num_layers, target_num_layers + draft_num_layers)
        ]

    def _setup_kv_sharing(self) -> None:
        """Map each draft layer to the last non-KV-shared TARGET layer of the
        same attention type (mirrors upstream vLLM ``_setup_gemma4_kv_sharing``).

        Populates ``self._kv_share_map`` and the drafter's ``_kv_share_map`` so
        ``bind_kv_cache`` can alias the target's cache tensors.
        """
        target_hf = self.vllm_config.model_config.hf_config
        target_text = getattr(target_hf, "text_config", target_hf)
        layer_types = list(getattr(target_text, "layer_types", []))
        num_kv_shared = getattr(target_text, "num_kv_shared_layers", 0)
        num_non_shared = len(layer_types) - num_kv_shared

        # Last non-shared target layer index of each attention type.
        last_of_type: dict[str, int] = {}
        for idx, lt in enumerate(layer_types[:num_non_shared]):
            last_of_type[lt] = idx

        share_map: dict[int, str] = {}
        for i, layer in enumerate(self.model.model.layers):
            lt = layer.self_attn.layer_type
            if lt not in last_of_type:
                raise RuntimeError(
                    f"Draft layer {i} type {lt!r} has no matching target layer"
                )
            share_map[i] = f"layers.{last_of_type[lt]}.self_attn"

        self._kv_share_map = share_map
        self.model._kv_share_map = share_map
        logger.info("Gemma4 MTP KV-share map (draft->target): %s", share_map)

    def _share_target_embedding(self, target_model: nn.Module) -> None:
        """Wire the TARGET's backbone-dim embedding into the drafter as the
        input embedding, plus the sqrt(backbone_hidden) normalizer. Mirrors the
        upstream vLLM base proposer's _maybe_share_embeddings + Gemma4MTP.embed_input_ids.
        """
        inner = getattr(target_model, "model", target_model)
        target_embed = getattr(inner, "embed_tokens", None)
        if target_embed is None:
            raise RuntimeError("Target model has no embed_tokens to share")
        self.model.input_embed = target_embed
        self.model._embed_normalizer = float(self.model.backbone_hidden_size) ** 0.5

    def setup_kv_sharing_and_bind(
        self, target_model: nn.Module, kv_caches: dict
    ) -> None:
        """Called by the runner after target+draft KV caches exist. Sets up the
        share map, shares the target embedding, and binds (aliases) the target
        cache into the drafter's layers."""
        self._setup_kv_sharing()
        self._share_target_embedding(target_model)
        # fp8 scales, if the target attention exposes them.
        scales: dict[str, tuple] = {}
        inner = getattr(target_model, "model", target_model)
        for i, layer in enumerate(inner.layers):
            name = f"layers.{i}.self_attn"
            ksf = getattr(layer.self_attn, "k_scale_float", None)
            vsf = getattr(layer.self_attn, "v_scale_float", None)
            if ksf is not None and vsf is not None:
                scales[name] = (ksf, vsf)
        self.model._kv_share_scales = scales
        # The canonical KV layout of a pooled buffer (native route): each draft
        # layer reshapes the bound cache with the block size of its target layer.
        self.model._kv_share_block_sizes = dict(
            getattr(target_model, "kv_cache_block_sizes", {}) or {}
        )
        self.model.bind_kv_cache(kv_caches)

    # -- Warmup / graph capture ----------------------------------------------

    def _build_synthetic_inputs(
        self, num_tokens: int, num_reqs: int, device: torch.device | None = None
    ) -> dict:
        assert self.model is not None
        if device is None:
            device = self.device
        backbone_hidden = self.model.backbone_hidden_size

        target_token_ids = torch.ones(num_tokens, dtype=torch.int32).to(device)
        target_positions = torch.zeros(num_tokens, dtype=torch.long).to(device)
        target_hidden_states = torch.ones(
            num_tokens, backbone_hidden, dtype=torch.bfloat16
        ).to(device)
        tokens_per_req = num_tokens // num_reqs
        last_token_indices = torch.tensor(
            [(i + 1) * tokens_per_req - 1 for i in range(num_reqs)], dtype=torch.long
        ).to(device)
        # n_predict=1: raw_sampled cols = num_spec+1 for decode, else 1.
        if num_tokens == num_reqs * (1 + self.num_speculative_tokens):
            cols = self.num_speculative_tokens + 1
        else:
            cols = 1
        raw_sampled_token_ids = torch.ones(num_reqs, cols, dtype=torch.int32).to(device)
        return dict(
            target_token_ids=target_token_ids,
            target_positions=target_positions,
            target_hidden_states=target_hidden_states,
            last_token_indices=last_token_indices,
            raw_sampled_token_ids=raw_sampled_token_ids,
        )

    def warmup(
        self, num_tokens: int, num_reqs: int, attn_metadata: AttentionMetadata
    ) -> None:
        assert self.model is not None
        logger.info(
            "Gemma4 MTP warmup: num_tokens=%d num_reqs=%d", num_tokens, num_reqs
        )
        kwargs = self._build_synthetic_inputs(num_tokens, num_reqs)
        _ = self.propose(attn_metadata=attn_metadata, is_warmup=True, **kwargs)

    def dummy_draft_dispatch(
        self,
        num_tokens: int,
        num_reqs: int,
        attn_metadata: AttentionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dispatch the draft NEFF with synthetic inputs, without a readback.

        A DP rank that would not run the draft calls this to keep the draft
        collectives in step with the busy ranks (see EagleProposer).
        """
        assert self.model is not None
        kwargs = self._build_synthetic_inputs(num_tokens, num_reqs)
        return self.propose(attn_metadata=attn_metadata, is_warmup=False, **kwargs)

    def graph_extract(
        self,
        num_tokens: int,
        num_reqs: int,
        attn_metadata: AttentionMetadata,
        device: torch.device | None = None,
    ) -> None:
        if self.capture_backend_model is None:
            logger.debug("Gemma4 MTP graph extraction skipped (no capture model)")
            return
        logger.info(
            "Gemma4 MTP graph capture: num_tokens=%d num_reqs=%d", num_tokens, num_reqs
        )
        kwargs = self._build_synthetic_inputs(num_tokens, num_reqs, device=device)
        try:
            _ = self.propose(
                attn_metadata=attn_metadata,
                is_warmup=True,
                model_override=self.capture_backend_model,
                **kwargs,
            )
        except CaptureComplete:
            logger.debug("Gemma4 MTP draft graph capture completed")

    def validate_same_kv_cache_group(self, kv_cache_config: KVCacheConfig) -> None:
        """Relaxed vs EAGLE3: the MTP drafter intentionally spans TWO KV-cache
        groups (sliding + full). Validate instead that every KV-share TARGET
        layer the drafter aliases exists in some group (each draft layer thus
        uses that target group's AttentionMetadata)."""
        known: set[str] = set()
        for group in kv_cache_config.kv_cache_groups:
            known.update(group.layer_names)
        for target_name in self._kv_share_map.values():
            assert target_name in known, (
                f"KV-share target layer {target_name!r} not in any KV cache group"
            )

    # -- Draft model construction --------------------------------------------

    def compile_and_load_draft_model(
        self,
        start_layer_idx: int,
        target_hidden_size: int,
        compile_options: dict | None = None,
    ) -> nn.Module:
        # No "Eagle3" prefix: resolve the rewritten arch (Gemma4MTPModel, aliased
        # to Gemma4AssistantForCausalLM in the registry) directly.
        draft_model_arch = self.draft_model_config.architecture
        vllm_neuron_models = dict(get_models())
        if draft_model_arch not in vllm_neuron_models:
            raise ValueError(
                f"Draft model architecture '{draft_model_arch}' not found in "
                f"vLLM Neuron registry. Supported: {list(vllm_neuron_models.keys())}"
            )
        model_cls = vllm_neuron_models[draft_model_arch]
        draft_hf_config = self.draft_model_config.hf_config

        on_device_sampling_config = None
        if self.on_device_sampling:
            on_device_sampling_config = OnDeviceSamplingConfig(all_greedy=True)
        neuron_config = NeuronConfig(
            on_device_sampling_config=on_device_sampling_config,
        )

        cpu_compile = envs.VLLM_NEURON_CPU_COMPILE
        with torch.device("meta"):
            self.model = model_cls.from_configs(
                config=draft_hf_config,
                start_layer_idx=start_layer_idx,
                neuron_config=neuron_config,
            )
        self.model.num_speculative_tokens = self.num_speculative_tokens
        self.model.kv_fill_only = self.kv_fill_only

        load_start = time.perf_counter()
        if not cpu_compile:
            self.model.load_weights(
                self.speculative_config.model,
                self.device,
                self.vllm_config.load_config.download_dir,
            )
            logger.info("Moving Gemma4 MTP draft model to device: %s", self.device)
            self.model = self.model.to(self.device)
            draft_model_name = self.speculative_config.model
            MODEL_LOAD_TIME.labels(model_name=draft_model_name).set(
                time.perf_counter() - load_start
            )
            MODEL_LOAD_SIZE.labels(model_name=draft_model_name).set(
                sum(p.nbytes for p in self.model.parameters())
            )
        else:
            if hasattr(self.model, "load_weights_lite"):
                self.model.load_weights_lite(
                    self.speculative_config.model,
                    torch.device("cpu"),
                    self.vllm_config.load_config.download_dir,
                )
            logger.info("CPU compilation: skipping full draft weight loading")
            self.model = self.model.to("meta")
        self._weight_load_intervals = [(load_start, time.perf_counter())]

        debug_mode = envs.VLLM_NEURON_DEBUG_MODE
        fullgraph_enabled = not debug_mode
        compile_backend = envs.get_compile_backend_name()

        cpu_mode = envs.VLLM_NEURON_CPU_MODE
        eager_mode = self.vllm_config.model_config.enforce_eager
        # 64k extracted the graph-capture-backend toggle out of vllm_neuron.envs
        # into the libtorch_neuronx_lite package (renamed
        # VLLM_NEURON_DISABLE_GRAPH_CAPTURE_BACKEND ->
        # NEURON_LIBTORCH_DISABLE_GRAPH_CAPTURE_BACKEND), matching eagle.py.
        skip_capture = libtorch_envs.NEURON_LIBTORCH_DISABLE_GRAPH_CAPTURE_BACKEND
        tensor_capture_enabled = bool(
            self.vllm_config.additional_config.get("neuron_config", {}).get(
                "tensor_capture"
            )
        )
        compile_kwargs: dict = {"fullgraph": fullgraph_enabled}
        if compile_options is not None:
            compile_kwargs["options"] = compile_options
        if (
            eager_mode
            or cpu_mode
            or debug_mode
            or skip_capture
            or tensor_capture_enabled
        ):
            self.capture_backend_model = None
        else:
            self.capture_backend_model = torch.compile(
                self.model,
                backend="neuron_libtorch_graph_capture",
                **compile_kwargs,
            )

        # Kept so the runner can wrap the draft model again after the package flush.
        self.compile_kwargs = {"backend": compile_backend, **compile_kwargs}
        return torch.compile(self.model, **self.compile_kwargs)

    # -- Propose -------------------------------------------------------------

    def propose(
        self,
        target_token_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        last_token_indices: torch.Tensor,
        attn_metadata: AttentionMetadata,
        raw_sampled_token_ids: torch.Tensor,
        prev_sampled_token_ids: torch.Tensor | None = None,
        prev_num_draft_tokens: torch.Tensor | None = None,
        req_indices_per_token: torch.Tensor | None = None,
        is_warmup: bool = False,
        model_override: nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.model is not None
        model = model_override if model_override is not None else self.model

        target_device = (
            torch.device("meta")
            if target_token_ids.device.type == "meta"
            else self.device
        )

        batch_size = last_token_indices.shape[0]
        num_tokens = target_token_ids.shape[0]
        if num_tokens == 0:
            return (
                torch.empty(
                    (batch_size, 1 + self.num_speculative_tokens),
                    device=target_token_ids.device,
                    dtype=torch.int32,
                ),
                torch.empty(
                    (batch_size, self.num_speculative_tokens),
                    device=target_token_ids.device,
                    dtype=torch.int32,
                ),
            )

        # Shift input ids by one; next-token patch is on-device in the drafter.
        if num_tokens > 1:
            shifted = target_token_ids.narrow(0, 1, num_tokens - 1)
            last_token = target_token_ids.narrow(0, num_tokens - 1, 1)
            input_ids = torch.cat([shifted, last_token])
        else:
            input_ids = target_token_ids.clone()

        input_ids = input_ids.to(target_device)
        target_positions = target_positions.to(target_device)
        last_token_indices = last_token_indices.to(target_device)
        raw_sampled_token_ids = raw_sampled_token_ids.to(target_device)
        target_hidden_states = target_hidden_states.to(target_device)

        # Two-group attn_metadata: each draft layer keyed to the TARGET layer it
        # shares KV with, so forward_paged reads the correct group's metadata.
        draft_meta = {}
        for i, draft_name in enumerate(self.attn_layer_names):
            target_name = self._kv_share_map[i]
            draft_meta[draft_name] = attn_metadata[target_name]

        draft_model_name = self.speculative_config.model
        model_forward_start = time.perf_counter()
        with (
            contextlib.nullcontext()
            if is_warmup
            else model_forward_context(self.vllm_config)
        ):
            rank_tensor = self.rank_tensor.to(target_device)
            stacked_tokens, drafts_only, _ = model(
                input_ids=input_ids,
                positions=target_positions,
                initial_target_hidden_states=target_hidden_states,
                attn_metadata=draft_meta,
                sampling_positions=last_token_indices,
                rank=rank_tensor,
                raw_sampled_token_ids=raw_sampled_token_ids,
            )
        elapsed = time.perf_counter() - model_forward_start
        bucket_name = f"draft_fused_s{num_tokens}"
        if not is_warmup:
            NEFF_EXECUTION_COUNT.labels(
                model_name=draft_model_name, bucket_name=bucket_name
            ).inc()

        return stacked_tokens, drafts_only
