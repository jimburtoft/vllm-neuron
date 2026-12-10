# SPDX-License-Identifier: Apache-2.0
"""DFlash block-parallel speculative draft proposer."""

from __future__ import annotations

import contextlib
import logging
import time
from typing import Any

import torch

from vllm_neuron.utils.stable_h2d import stable_to
import torch.nn as nn
from libtorch_neuronx_lite import envs as libtorch_envs
from libtorch_neuronx_lite.compile.capture_backend import CaptureComplete
from vllm.config import VllmConfig
from vllm.v1.attention.backend import AttentionMetadata
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_neuron import envs
from vllm_neuron.metrics import (
    MODEL_LOAD_SIZE,
    MODEL_LOAD_TIME,
    NEFF_EXECUTION_COUNT,
)
from vllm_neuron.model.neuron_config import (
    NeuronConfig,
    OnDeviceSamplingConfig,
)
from vllm_neuron.model.registry import get_models
from vllm_neuron.utils.neuron_utils import model_forward_context

logger = logging.getLogger(__name__)


def dflash_checkpoint_block_size(draft_hf_config: Any) -> int:
    """Return the query-block length of a DFlash draft checkpoint.

    The block holds the bonus token and one mask token per draft, so the
    checkpoint proposes ``block_size - 1`` drafts. The value is read from
    ``dflash_config`` when present, else from the top-level config.

    Args:
        draft_hf_config: Draft model Hugging Face configuration.

    Returns:
        The block size.

    Raises:
        ValueError: If neither place defines ``block_size``.

    Example:
        >>> from types import SimpleNamespace
        >>> dflash_checkpoint_block_size(
        ...     SimpleNamespace(dflash_config={"block_size": 10})
        ... )
        10
    """
    nested = getattr(draft_hf_config, "dflash_config", {}) or {}
    if "block_size" in nested:
        return nested["block_size"]
    if hasattr(draft_hf_config, "block_size"):
        return draft_hf_config.block_size
    raise ValueError(
        "DFlash draft config must define block_size either directly or in dflash_config"
    )


def validate_dflash_config(
    num_speculative_tokens: int,
    max_num_seqs: int,
    draft_hf_config: Any,
    allow_partial_verify: bool = False,
) -> None:
    """Check that a speculative configuration fits a DFlash draft checkpoint.

    There is no limit on the verification tokens of one step
    (``max_num_seqs * (K + 1)``). The distributed argmax uses ``torch.max``
    when the rows exceed the NKI kernel limit (``argmax._can_use_nki_max``).

    With ``allow_partial_verify``, ``K`` can be less than the checkpoint
    width. The draft still runs its full trained block and the target
    verifies only the first ``K`` drafts. Greedy verification of a prefix of
    the proposal is exact, so the output does not change.

    Args:
        num_speculative_tokens: Configured drafts per step ``K``.
        max_num_seqs: Largest number of decode rows per step. Kept for the
            callers; no limit applies.
        draft_hf_config: Draft model Hugging Face configuration.
        allow_partial_verify: Accept ``1 <= K <= block_size - 1``. When
            ``False``, ``K`` must equal ``block_size - 1``.

    Raises:
        ValueError: If ``K`` does not fit the checkpoint's ``block_size - 1``.
    """
    del max_num_seqs  # no verify-token limit; see the docstring
    checkpoint_block_size = dflash_checkpoint_block_size(draft_hf_config)
    checkpoint_draft_width = checkpoint_block_size - 1
    if allow_partial_verify:
        if not 1 <= num_speculative_tokens <= checkpoint_draft_width:
            raise ValueError(
                "DFlash num_speculative_tokens must be between 1 and the draft "
                f"checkpoint width (block_size - 1 = {checkpoint_draft_width}); "
                f"got {num_speculative_tokens} for block_size={checkpoint_block_size}"
            )
        return
    if num_speculative_tokens != checkpoint_draft_width:
        raise ValueError(
            "DFlash num_speculative_tokens must equal the draft checkpoint width "
            f"(block_size - 1 = {checkpoint_draft_width}); got "
            f"{num_speculative_tokens} for block_size={checkpoint_block_size}"
        )


def dflash_target_layer_ids(draft_hf_config: Any) -> list[int]:
    """Return the checkpoint's target layer ids.

    The ids follow the Hugging Face ``output_hidden_states`` convention: id
    ``i`` is the output of target layer ``i``.

    Args:
        draft_hf_config: Draft model Hugging Face configuration.

    Returns:
        The target layer ids, from ``dflash_config`` when present.

    Raises:
        ValueError: If neither place defines ``target_layer_ids``.
    """
    dflash_cfg = getattr(draft_hf_config, "dflash_config", None)
    if isinstance(dflash_cfg, dict) and "target_layer_ids" in dflash_cfg:
        return list(dflash_cfg["target_layer_ids"])
    if hasattr(draft_hf_config, "target_layer_ids"):
        return list(draft_hf_config.target_layer_ids)
    raise ValueError(
        "DFlash draft config must provide target_layer_ids either directly "
        "or under dflash_config"
    )


def dflash_aux_hidden_state_layers(
    draft_hf_config: Any, target_num_layers: int
) -> tuple[int, ...]:
    """Return the target layers whose input hidden states feed a DFlash draft.

    The checkpoint stores output-hidden-state layer ids, and the Neuron target
    captures the input of each layer, so each id maps to ``id + 1``. A reduced
    target used only for profiling has too few layers for the trained ids, and
    gets evenly spaced capture layers instead.

    Args:
        draft_hf_config: Draft model Hugging Face configuration.
        target_num_layers: Number of target decoder layers.

    Returns:
        The capture layer indices, one per checkpoint target layer.

    Raises:
        AssertionError: If the target has fewer layers than the checkpoint
            reads.
        ValueError: If the checkpoint defines no target layer ids.

    Example:
        >>> from types import SimpleNamespace
        >>> cfg = SimpleNamespace(dflash_config={"target_layer_ids": [1, 8, 15]})
        >>> dflash_aux_hidden_state_layers(cfg, 32)
        (2, 9, 16)
    """
    target_layer_ids = dflash_target_layer_ids(draft_hf_config)
    num_aux_layers = len(target_layer_ids)
    assert target_num_layers >= num_aux_layers, (
        f"DFlash needs >= {num_aux_layers} target layers to source "
        f"{num_aux_layers} aux hidden states, got {target_num_layers}"
    )

    configured_capture_layers = tuple(t + 1 for t in target_layer_ids)
    if all(0 <= layer < target_num_layers for layer in configured_capture_layers):
        return configured_capture_layers

    step = target_num_layers / num_aux_layers
    fallback_capture_layers = tuple(
        int(step * (layer_idx + 0.5)) for layer_idx in range(num_aux_layers)
    )
    logger.warning(
        "DFlash checkpoint target layers %s map to capture layers %s, but "
        "the target has only %d layers. Using evenly spaced capture layers "
        "%s for profiling only; generation quality is not expected to be "
        "valid. This may indicate that the wrong DFlash checkpoint was "
        "selected for the target model.",
        target_layer_ids,
        configured_capture_layers,
        target_num_layers,
        fallback_capture_layers,
    )
    return fallback_capture_layers


class DFlashProposer:
    """DFlash proposer backed by a non-causal block drafter.

    DFlash precomputes draft KV from target auxiliary hidden states, then runs
    one block-parallel query pass to produce all speculative tokens.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        on_device_sampling: bool = True,
    ) -> None:
        self.vllm_config = vllm_config
        self.speculative_config = vllm_config.speculative_config
        assert self.speculative_config is not None

        self.draft_model_config = self.speculative_config.draft_model_config
        self.method = self.speculative_config.method
        if self.method != "dflash":
            raise ValueError(
                f"DFlashProposer requires method='dflash'; got {self.method!r}"
            )

        self.device = device
        self.on_device_sampling = on_device_sampling
        self.num_speculative_tokens = self.speculative_config.num_speculative_tokens

        # K below the checkpoint width verifies a prefix of the full draft
        # block. The draft graph keeps its trained block of block_size query
        # tokens, so its first K drafts are the same tokens as at full width.
        validate_dflash_config(
            self.num_speculative_tokens,
            self.vllm_config.scheduler_config.max_num_seqs,
            self.draft_model_config.hf_config,
            allow_partial_verify=True,
        )
        self.block_size = dflash_checkpoint_block_size(
            self.draft_model_config.hf_config
        )
        if self.num_speculative_tokens < self.block_size - 1:
            logger.info(
                "DFlash verifies %d of the %d drafts of each block "
                "(draft block_size=%d is unchanged)",
                self.num_speculative_tokens,
                self.block_size - 1,
                self.block_size,
            )

        self.model: nn.Module | None = None
        self.attn_layer_names: list[str] = []
        self.capture_backend_model: nn.Module | None = None

    def _build_noop_async_spec_correction_kwargs(
        self,
        num_tokens: int,
        num_reqs: int,
        device: torch.device | None = None,
        num_verify_tokens: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Build no-op correction tensors for warmup and graph capture.

        ``num_verify_tokens`` is the verify width of the step (default
        ``num_speculative_tokens``).
        """
        if device is None:
            device = self.device
        width = (
            self.num_speculative_tokens
            if num_verify_tokens is None
            else num_verify_tokens
        )

        prev_sampled_token_ids = torch.zeros(
            num_reqs,
            width + 1,
            dtype=torch.int32,
            device=device,
        )
        prev_num_draft_tokens = torch.full(
            (num_reqs,),
            width,
            dtype=torch.int32,
            device=device,
        )

        assert num_reqs > 0
        assert num_tokens % num_reqs == 0
        tokens_per_req = num_tokens // num_reqs
        req_indices_per_token = (
            torch.arange(num_reqs, dtype=torch.int64)
            .repeat_interleave(tokens_per_req)
            .to(device)
        )

        return {
            "prev_sampled_token_ids": prev_sampled_token_ids,
            "prev_num_draft_tokens": prev_num_draft_tokens,
            "req_indices_per_token": req_indices_per_token,
        }

    def load_model(
        self,
        target_hidden_size: int | None = None,
        target_hidden_pad_groups: int = 1,
        compile_options: dict | None = None,
    ) -> None:
        """Load and compile the DFlash draft model.

        Args:
            target_hidden_size: Hidden size emitted by the compiled target model.
            target_hidden_pad_groups: Layout of the target's padded hidden dim.
                DFlash supports only the tail-padded layout (1).
            compile_options: Target model's torch.compile options, so the draft
                NEFF is built with the same compiler args.

        Example:
            >>> proposer.load_model(target_hidden_size=4096)
        """
        if target_hidden_size is None:
            raise ValueError(
                "DFlashProposer requires target_hidden_size because it consumes "
                "target hidden states."
            )
        self._weight_load_intervals = []
        if target_hidden_pad_groups != 1:
            # A deinterleaved target hidden layout needs the same fc treatment as
            # the Eagle3 draft. Raise rather than warn: the draft would read
            # scrambled hidden states and propose useless tokens, which costs
            # decode time and produces no speedup. Every DFlash target today
            # pads its hidden dim at the tail, so this path is unreachable until
            # somebody adds a target that does not.
            raise NotImplementedError(
                f"The target deinterleaves its padded hidden dim into "
                f"{target_hidden_pad_groups} groups, which the DFlash draft does "
                f"not follow. Add the layout to the draft's fc weight loader, or "
                f"serve this target without DFlash speculation."
            )

        target_text_config = self.vllm_config.model_config.hf_text_config
        target_num_layers = target_text_config.num_hidden_layers
        self.model = self.compile_and_load_draft_model(
            start_layer_idx=target_num_layers,
            target_hidden_size=target_hidden_size,
            compile_options=compile_options,
        )
        logger.info("Completed compilation for DFlash draft model.")

        draft_num_layers = self.draft_model_config.hf_config.num_hidden_layers
        self.attn_layer_names = [
            f"layers.{i}.self_attn"
            for i in range(target_num_layers, target_num_layers + draft_num_layers)
        ]

    def _build_synthetic_inputs(
        self,
        num_tokens: int,
        num_reqs: int,
        device: torch.device | None = None,
        num_verify_tokens: int | None = None,
        context_width: int | None = None,
    ) -> dict[str, Any]:
        """Build synthetic inputs for DFlash warmup and graph capture.

        ``num_verify_tokens`` selects the verify width of the warmed graph
        (default ``num_speculative_tokens``).

        ``context_width`` (adaptive verify width) is the verify width ``w`` of
        the step before the draft. The context has ``1 + w`` rows per request,
        the target's rejection output keeps ``K + 1`` columns, and the draft
        returns all K drafts, so it is the default call with fewer context rows.
        """
        assert self.model is not None
        if device is None:
            device = self.device
        width = (
            self.num_speculative_tokens
            if num_verify_tokens is None
            else num_verify_tokens
        )

        hidden_size = self.model.config.hidden_size
        num_aux = self._num_aux_hidden_state_layers()
        target_token_ids = torch.ones(num_tokens, dtype=torch.int32, device=device)
        target_positions = torch.zeros(num_tokens, dtype=torch.long, device=device)
        target_hidden_states = torch.ones(
            num_tokens,
            hidden_size * num_aux,
            dtype=torch.bfloat16,
            device=device,
        )

        tokens_per_req = num_tokens // num_reqs
        last_token_indices = torch.tensor(
            [(i + 1) * tokens_per_req - 1 for i in range(num_reqs)],
            dtype=torch.long,
            device=device,
        )

        if context_width is not None:
            raw_sampled_cols = self.num_speculative_tokens + 1
        elif num_tokens == num_reqs * (1 + width):
            raw_sampled_cols = width + 1
        else:
            raw_sampled_cols = 1
        raw_sampled_token_ids = torch.ones(
            num_reqs,
            raw_sampled_cols,
            dtype=torch.int32,
            device=device,
        )
        cur_num_draft_tokens = torch.full(
            (num_reqs,),
            width if context_width is None else context_width,
            dtype=torch.int32,
            device=device,
        )

        inputs = {
            "target_token_ids": target_token_ids,
            "target_positions": target_positions,
            "target_hidden_states": target_hidden_states,
            "last_token_indices": last_token_indices,
            "raw_sampled_token_ids": raw_sampled_token_ids,
            "cur_num_draft_tokens": cur_num_draft_tokens,
            **self._build_noop_async_spec_correction_kwargs(
                num_tokens, num_reqs, device=device, num_verify_tokens=num_verify_tokens
            ),
        }
        if num_verify_tokens is not None:
            inputs["num_verify_tokens"] = num_verify_tokens
        return inputs

    def warmup(
        self,
        num_tokens: int,
        num_reqs: int,
        attn_metadata: AttentionMetadata,
        num_verify_tokens: int | None = None,
        context_width: int | None = None,
    ) -> None:
        """Warm up the compiled DFlash proposal path.

        Args:
            num_tokens: Total synthetic token count.
            num_reqs: Number of synthetic requests.
            attn_metadata: Attention metadata for the warmup bucket.
            num_verify_tokens: Verify width of the warmed graph. None warms
                ``num_speculative_tokens`` (the graph of the default call).
            context_width: Verify width of the step before the draft, for the
                adaptive width (see :meth:`_build_synthetic_inputs`).

        Example:
            >>> proposer.warmup(10, 1, attn_metadata)
        """
        assert self.model is not None
        logger.info(
            "DFlash warmup: num_tokens=%d, num_reqs=%d, verify width=%s",
            num_tokens,
            num_reqs,
            self.num_speculative_tokens
            if num_verify_tokens is None
            else num_verify_tokens,
        )

        draft_output = self.propose(
            attn_metadata=attn_metadata,
            is_warmup=True,
            **self._build_synthetic_inputs(
                num_tokens,
                num_reqs,
                num_verify_tokens=num_verify_tokens,
                context_width=context_width,
            ),
        )

        if self.vllm_config.scheduler_config.async_scheduling:
            for out in draft_output:
                if torch.is_tensor(out):
                    out.cpu()

    def graph_extract(
        self,
        num_tokens: int,
        num_reqs: int,
        attn_metadata: AttentionMetadata,
        device: torch.device | None = None,
        num_verify_tokens: int | None = None,
        context_width: int | None = None,
    ) -> None:
        """Extract the DFlash HLO graph with the capture backend.

        Args:
            num_tokens: Total number of tokens.
            num_reqs: Number of requests in the batch.
            attn_metadata: Full attention metadata.
            device: Optional device for synthetic inputs.
            num_verify_tokens: Verify width of the graph (see :meth:`warmup`).
            context_width: See :meth:`warmup`.

        Example:
            >>> proposer.graph_extract(10, 1, attn_metadata)
        """
        if self.capture_backend_model is None:
            logger.debug(
                "DFlash graph extraction skipped (capture_backend_model is None)"
            )
            return

        logger.info(
            "DFlash graph capture: num_tokens=%d, num_reqs=%d",
            num_tokens,
            num_reqs,
        )
        try:
            self.propose(
                attn_metadata=attn_metadata,
                is_warmup=True,
                model_override=self.capture_backend_model,
                **self._build_synthetic_inputs(
                    num_tokens,
                    num_reqs,
                    device=device,
                    num_verify_tokens=num_verify_tokens,
                    context_width=context_width,
                ),
            )
        except CaptureComplete:
            logger.debug(
                "DFlash graph capture completed: num_tokens=%d, num_reqs=%d",
                num_tokens,
                num_reqs,
            )

    def _verify_width_marker(self, width: int, device: torch.device) -> torch.Tensor:
        """Return a cached ``[width]`` int32 tensor whose length is the width."""
        cache = self.__dict__.setdefault("_verify_width_markers", {})
        key = (width, str(device))
        if key not in cache:
            cache[key] = torch.zeros(width, dtype=torch.int32, device=device)
        return cache[key]

    def validate_same_kv_cache_group(self, kv_cache_config: KVCacheConfig) -> None:
        """Validate that all DFlash layers share one KV-cache group."""
        kv_cache_groups: dict[str, int] = {}
        for group_id, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups):
            for layer_name in kv_cache_group.layer_names:
                kv_cache_groups[layer_name] = group_id
        assert (
            len({kv_cache_groups[layer_name] for layer_name in self.attn_layer_names})
            == 1
        ), "All DFlash layers should belong to the same KV-cache group"

    def compile_and_load_draft_model(
        self,
        start_layer_idx: int,
        target_hidden_size: int | None = None,
        compile_options: dict | None = None,
    ) -> nn.Module:
        """Compile and load the DFlash model implementation."""
        draft_model_arch = self.draft_model_config.architecture
        vllm_neuron_models = dict(get_models())
        if draft_model_arch not in vllm_neuron_models:
            raise ValueError(
                f"Draft model architecture '{draft_model_arch}' not found in "
                "vLLM Neuron model registry. Supported architectures: "
                f"{list(vllm_neuron_models.keys())}"
            )
        model_cls = vllm_neuron_models[draft_model_arch]

        draft_hf_config = self.draft_model_config.hf_config
        draft_hf_config.unpadded_hidden_size = draft_hf_config.hidden_size
        if (
            target_hidden_size is not None
            and target_hidden_size != draft_hf_config.hidden_size
        ):
            draft_hf_config.hidden_size = target_hidden_size

        on_device_sampling_config = None
        if self.on_device_sampling:
            on_device_sampling_config = OnDeviceSamplingConfig(all_greedy=True)
        neuron_config = NeuronConfig(
            on_device_sampling_config=on_device_sampling_config,
        )

        with torch.device("meta"):
            self.model = model_cls.from_configs(
                config=draft_hf_config,
                start_layer_idx=start_layer_idx,
                neuron_config=neuron_config,
            )
        self.model.num_speculative_tokens = self.num_speculative_tokens

        load_start = time.perf_counter()
        if not envs.VLLM_NEURON_CPU_COMPILE:
            self.model.load_weights(
                self.speculative_config.model,
                self.device,
                self.vllm_config.load_config.download_dir,
            )
            logger.info("Moving DFlash draft model to device: %s", self.device)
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
                logger.info("Light weight loading complete for DFlash CPU compilation.")
            logger.info(
                "CPU compilation is enabled. Skipping full DFlash weight loading."
            )
            self.model = self.model.to("meta")

        self._weight_load_intervals = [(load_start, time.perf_counter())]
        debug_mode = envs.VLLM_NEURON_DEBUG_MODE
        fullgraph_enabled = not debug_mode
        compile_backend = envs.get_compile_backend_name()

        cpu_mode = envs.VLLM_NEURON_CPU_MODE
        eager_mode = self.vllm_config.model_config.enforce_eager
        skip_graph_capture_backend = (
            libtorch_envs.NEURON_LIBTORCH_DISABLE_GRAPH_CAPTURE_BACKEND
        )
        compile_kwargs: dict = {"fullgraph": fullgraph_enabled}
        if compile_options is not None:
            compile_kwargs["options"] = compile_options

        if eager_mode or cpu_mode or debug_mode or skip_graph_capture_backend:
            logger.debug(
                "DFlash graph capture backend disabled "
                "(eager/cpu/debug/skip_graph_capture_backend)."
            )
            self.capture_backend_model = None
        else:
            self.capture_backend_model = torch.compile(
                self.model,
                backend="neuron_libtorch_graph_capture",
                **compile_kwargs,
            )

        logger.info("Compiling DFlash draft model with %s", compile_backend)
        # Kept so the runner can wrap the draft model again after the package flush.
        self.compile_kwargs = {"backend": compile_backend, **compile_kwargs}
        return torch.compile(self.model, **self.compile_kwargs)

    def get_target_aux_hidden_state_layers(self) -> tuple[int, ...]:
        """Return target layers that the DFlash drafter consumes.

        See :func:`dflash_aux_hidden_state_layers`.
        """
        target_text_config = self.vllm_config.model_config.hf_text_config
        return dflash_aux_hidden_state_layers(
            self.draft_model_config.hf_config, target_text_config.num_hidden_layers
        )

    def _num_aux_hidden_state_layers(self) -> int:
        return len(dflash_target_layer_ids(self.draft_model_config.hf_config))

    def alias_target_weights(self, target_model: nn.Module) -> None:
        """Alias target weights after both models have been loaded."""
        if getattr(self, "_target_weights_aliased", False):
            return
        assert self.model is not None

        base = getattr(self.model, "_orig_mod", self.model)
        assert target_model is not None, (
            "DFlash requires the loaded target model to alias embed_tokens and "
            "lm_head because the draft checkpoint does not ship them."
        )
        base.alias_target_head(target_model)
        self._target_weights_aliased = True
        logger.info("Prepared fused DFlash model forward with target head")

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
        cur_num_draft_tokens: torch.Tensor | None = None,
        is_warmup: bool = False,
        model_override: nn.Module | None = None,
        num_verify_tokens: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Propose DFlash draft tokens for the current target step.

        Args:
            target_token_ids: Unused target ids, kept for proposer interface
                compatibility.
            target_positions: Absolute token positions for this step.
            target_hidden_states: Concatenated DFlash target aux hidden states.
            last_token_indices: Per-request sampled-token indices.
            attn_metadata: Draft attention metadata containing the block table.
            raw_sampled_token_ids: Rejection sampler output or sampled target ids.
            prev_sampled_token_ids: Previous-step rejection sampler output.
            prev_num_draft_tokens: Previous-step proposed draft counts.
            req_indices_per_token: Request index for each target token row.
            cur_num_draft_tokens: Current-step proposed draft counts.
            is_warmup: Whether this call is a compile/warmup invocation.
            model_override: Optional capture-backend model.
            num_verify_tokens: Drafts to return for the next verify step, from
                1 to ``num_speculative_tokens``. None returns
                ``num_speculative_tokens`` drafts and calls the model with the
                same arguments as before. Each value is its own draft graph.

        Returns:
            Tuple of ``(draft_token_ids, drafts_only)``. ``draft_token_ids`` has
            shape ``[num_reqs, 1 + num_speculative_tokens]`` and includes the
            bonus token followed by drafts. ``drafts_only`` has shape
            ``[num_reqs, num_speculative_tokens]`` and is used by rejection
            sampling. When ``num_speculative_tokens < block_size - 1``, the
            drafts are the first ``num_speculative_tokens`` of the block.
        """
        assert self.model is not None
        assert attn_metadata, "DFlash requires draft attention metadata"
        _ = target_token_ids
        model = model_override if model_override is not None else self.model

        batch_size = last_token_indices.shape[0]
        device = target_hidden_states.device
        target_positions = stable_to(target_positions, device)
        last_token_indices = stable_to(last_token_indices, device)
        raw_sampled_token_ids = stable_to(raw_sampled_token_ids, device)

        if num_verify_tokens is not None and not (
            1 <= num_verify_tokens <= self.num_speculative_tokens
        ):
            raise ValueError(
                f"DFlash num_verify_tokens ({num_verify_tokens}) must be between 1 "
                f"and num_speculative_tokens ({self.num_speculative_tokens})"
            )
        width = (
            self.num_speculative_tokens
            if num_verify_tokens is None
            else num_verify_tokens
        )

        if prev_sampled_token_ids is None:
            # A packed prefill step has uneven rows; the runner then passes the
            # real per-token request index. Otherwise use the even split.
            packed_rows = req_indices_per_token
            correction_kwargs = self._build_noop_async_spec_correction_kwargs(
                target_hidden_states.shape[0]
                if packed_rows is None
                else batch_size,
                batch_size,
                device=device,
                num_verify_tokens=num_verify_tokens,
            )
            prev_sampled_token_ids = correction_kwargs["prev_sampled_token_ids"]
            prev_num_draft_tokens = correction_kwargs["prev_num_draft_tokens"]
            req_indices_per_token = (
                correction_kwargs["req_indices_per_token"]
                if packed_rows is None
                else stable_to(packed_rows, device)
            )
        else:
            assert prev_num_draft_tokens is not None
            assert req_indices_per_token is not None
            prev_sampled_token_ids = stable_to(prev_sampled_token_ids, device)
            prev_num_draft_tokens = stable_to(prev_num_draft_tokens, device)
            req_indices_per_token = stable_to(req_indices_per_token, device)

        if cur_num_draft_tokens is None:
            cur_num_draft_tokens = torch.full(
                (batch_size,),
                width,
                dtype=torch.int32,
                device=device,
            )
        else:
            cur_num_draft_tokens = stable_to(cur_num_draft_tokens, device)

        base_model = getattr(self.model, "_orig_mod", self.model)
        backbone = base_model.model
        block_len = backbone.config.block_size
        # The verify width goes to the model as the length of a marker tensor,
        # so each width is a separate graph by shape. The default call does not
        # pass it, and its graph is the same as before.
        width_kwargs = {}
        if num_verify_tokens is not None:
            width_kwargs["verify_width"] = self._verify_width_marker(
                num_verify_tokens, device
            )
        with (
            contextlib.nullcontext()
            if is_warmup
            else model_forward_context(self.vllm_config)
        ):
            model_output = model(
                target_positions=target_positions,
                target_hidden_states=target_hidden_states,
                last_token_indices=last_token_indices,
                attn_metadata=attn_metadata,
                raw_sampled_token_ids=raw_sampled_token_ids,
                prev_sampled_token_ids=prev_sampled_token_ids,
                prev_num_draft_tokens=prev_num_draft_tokens,
                req_indices_per_token=req_indices_per_token,
                cur_num_draft_tokens=cur_num_draft_tokens,
                **width_kwargs,
            )
            draft_token_ids, drafts_only = model_output[:2]

        if not is_warmup:
            NEFF_EXECUTION_COUNT.labels(
                model_name=self.speculative_config.model,
                bucket_name=f"dflash_block{block_len}",
            ).inc()
        return draft_token_ids, drafts_only
