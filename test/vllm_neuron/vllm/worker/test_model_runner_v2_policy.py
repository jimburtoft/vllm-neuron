# SPDX-License-Identifier: Apache-2.0
"""Test the Neuron Model Runner V2 policy."""

import logging
from copy import deepcopy
from functools import partial
from pickle import dumps, loads
from types import SimpleNamespace
from unittest.mock import Mock


def _return(value):
    """Return a captured value from a picklable module-level callback.

    Args:
        value (Any): Value returned by the callback.

    Returns:
        Any: The captured value.
    """
    return value


import pytest

import vllm_neuron.vllm.model_runner_v2_policy as policy_module
from vllm_neuron.vllm.model_runner_v2_policy import (
    UNSUPPORTED_V2_NEURON_RUNNER_ARCHITECTURES,
    cache_neuron_model_runner_decision,
    get_neuron_model_runner_v2_policy,
    patch_vllm_config_for_neuron,
    resolve_neuron_model_runner,
    validate_neuron_model_runner,
)


def _kv(
    *,
    kv_connector="NeuronNixlConnector",
    kv_role="kv_consumer",
):
    """Build a KV-transfer config stand-in with the accessors the policy reads.

    ``is_kv_consumer`` is True for ``kv_consumer`` and ``kv_both`` (mirrors
    ``KVTransferConfig.is_kv_consumer``).
    """
    return SimpleNamespace(
        kv_connector=kv_connector,
        kv_role=kv_role,
        is_kv_consumer=kv_role in ("kv_consumer", "kv_both"),
        is_kv_producer=kv_role in ("kv_producer", "kv_both"),
    )


def _cfg(
    *,
    async_sched=True,
    architectures=("AnyDenseArchitecture",),
    runner_type="generate",
    moe=False,
    hybrid=False,
    attention_free=False,
    encoder_decoder=False,
    multimodal=False,
    prompt_embeds=False,
    spec=None,
    kv=None,
    max_model_len=1024,
    max_num_batched_tokens=512,
    dp=1,
    ep=False,
    dcp=1,
    pcp=1,
    pp=1,
    tp=1,
    dbo=False,
    elastic_ep=False,
    prefix_caching=False,
    quantization=None,
    kv_segment_size_buckets=None,
    num_batched_tokens_buckets=None,
    chunked_prefill=False,
    scheduler_cls=None,
    lora=None,
    decode_context_length_buckets=None,
    on_device_sampling=True,  # True=enabled default; "explicit_none"=explicitly disabled
    max_logprobs=0,
    set_neuron_max_logprobs=True,  # False -> omit from neuron_config (tests the model-default fallback)
    model_max_logprobs=0,
    logprobs_mode="raw_logprobs",
    enforce_eager=False,
    tensor_capture=None,
    tensor_replacement=None,
    debug_logits_dir=None,
    attention_dp_size=1,
    embedding_dp_size=1,
    mlp_dp_size=1,
    draft_mlp_dp_size=1,
    lm_head_dp_size=1,
    fp8_packed_kv=False,
    gk_decode=False,
    sliding_window=None,
    attention_chunk_size=None,
    reasoning_config=None,
    kv_offloading_size=None,
    kv_offloading_backend="native",
):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=list(architectures) if architectures else architectures,
            runner_type=runner_type,
            is_moe=moe,
            is_hybrid=hybrid,
            is_attention_free=attention_free,
            is_encoder_decoder=encoder_decoder,
            multimodal_config=object() if multimodal else None,
            enable_prompt_embeds=prompt_embeds,
            logits_processors=[],
            quantization=quantization,
            max_model_len=max_model_len,
            max_logprobs=model_max_logprobs,
            logprobs_mode=logprobs_mode,
            enforce_eager=enforce_eager,
            get_sliding_window=partial(_return, sliding_window),
            attention_chunk_size=attention_chunk_size,
            model_impl="auto",
        ),
        scheduler_config=SimpleNamespace(
            async_scheduling=async_sched,
            enable_chunked_prefill=chunked_prefill,
            max_num_batched_tokens=max_num_batched_tokens,
            scheduler_cls=scheduler_cls,
        ),
        parallel_config=SimpleNamespace(
            data_parallel_size=dp,
            enable_expert_parallel=ep,
            decode_context_parallel_size=dcp,
            prefill_context_parallel_size=pcp,
            pipeline_parallel_size=pp,
            tensor_parallel_size=tp,
            enable_dbo=dbo,
            enable_elastic_ep=elastic_ep,
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=prefix_caching,
            kv_offloading_size=kv_offloading_size,
            kv_offloading_backend=kv_offloading_backend,
            kv_sharing_fast_prefill=False,
        ),
        additional_config={
            "neuron_config": {
                # Presence, not value, is what the runner/selector key on: omit when unset (None) so
                # segmented prefill auto-resolves, matching a real config where the key is absent.
                **(
                    {"kv_segment_size_buckets": kv_segment_size_buckets}
                    if kv_segment_size_buckets is not None
                    else {}
                ),
                **(
                    {"num_batched_tokens_buckets": num_batched_tokens_buckets}
                    if num_batched_tokens_buckets is not None
                    else {}
                ),
                "decode_context_length_buckets": decode_context_length_buckets,
                **(
                    {}
                    if on_device_sampling is True
                    else {"on_device_sampling_config": None}
                ),
                **({"max_logprobs": max_logprobs} if set_neuron_max_logprobs else {}),
                "tensor_capture": tensor_capture,
                "tensor_replacement": tensor_replacement,
                "debug_logits_dir": debug_logits_dir,
                "attention_dp_size": attention_dp_size,
                "embedding_dp_size": embedding_dp_size,
                "mlp_dp_size": mlp_dp_size,
                "draft_mlp_dp_size": draft_mlp_dp_size,
                "lm_head_dp_size": lm_head_dp_size,
                "fp8_packed_kv": fp8_packed_kv,
                **({"gk_decode": True} if gk_decode else {}),
            }
        },
        speculative_config=spec,
        kv_transfer_config=kv,
        ec_transfer_config=None,
        weight_transfer_config=None,
        lora_config=lora,
        reasoning_config=reasoning_config,
        diffusion_config=None,
    )


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)


@pytest.mark.parametrize("async_sched", [False, True])
def test_dense_generate_defaults_to_standalone_runner(async_sched):
    config = _cfg(async_sched=async_sched)

    assert get_neuron_model_runner_v2_policy(config).default_enabled
    assert resolve_neuron_model_runner(config)


@pytest.mark.parametrize(
    "cfg_kwargs",
    [
        {},
        {"kv_segment_size_buckets": [8192], "prefix_caching": True},
        {"kv": object()},
        {"dp": 2},
    ],
    ids=["packed", "segmented-prefill", "kv-transfer", "replica-dp"],
)
def test_dense_packed_fp8_kv_defaults_to_v2(cfg_kwargs):
    config = _cfg(fp8_packed_kv=True, **cfg_kwargs)
    policy = get_neuron_model_runner_v2_policy(config)

    assert policy.default_enabled
    assert not policy.unsupported_features
    assert resolve_neuron_model_runner(config)


def test_dense_packed_fp8_kv_honors_explicit_v1(monkeypatch):
    monkeypatch.setattr(policy_module.vllm_envs, "VLLM_USE_V2_MODEL_RUNNER", False)

    assert not resolve_neuron_model_runner(_cfg(fp8_packed_kv=True))


@pytest.mark.parametrize(
    ("config", "feature"),
    [
        (_cfg(runner_type="draft"), "runner type 'draft'"),
        (_cfg(attention_free=True), "attention-free model"),
        (_cfg(encoder_decoder=True), "encoder-decoder model"),
        (_cfg(multimodal=True), "multimodal model"),
    ],
)
def test_non_dense_generate_models_default_to_v1(config, feature):
    policy = get_neuron_model_runner_v2_policy(config)

    assert not policy.default_enabled
    assert feature in policy.unsupported_features
    assert not resolve_neuron_model_runner(config)


@pytest.mark.parametrize("mode", ["none", "align"])
def test_text_only_multimodal_checkpoint_selects_v2(mode):
    # vLLM resolves Qwen3_5ForConditionalGeneration with the upstream
    # multimodal class, so the config has a multimodal_config. V2 serves the
    # language model only.
    config = _cfg(
        architectures=("Qwen3_5ForConditionalGeneration",),
        hybrid=True,
        multimodal=True,
    )
    config.cache_config.mamba_cache_mode = mode
    policy = get_neuron_model_runner_v2_policy(config)

    assert policy.default_enabled
    assert policy.unsupported_features == ()
    assert resolve_neuron_model_runner(config)


def _hybrid_cfg(*, mode=None, **kwargs):
    config = _cfg(hybrid=True, **kwargs)
    config.cache_config.mamba_cache_mode = mode
    return config


@pytest.mark.parametrize(
    ("config", "feature"),
    [
        (_hybrid_cfg(mode="all"), "recurrent cache mode 'all'"),
        (
            _hybrid_cfg(spec=SimpleNamespace(method="eagle3")),
            "eagle3 speculative decoding on a hybrid model",
        ),
        (
            _hybrid_cfg(spec=SimpleNamespace(method="dflash")),
            "dflash speculative decoding on a hybrid model",
        ),
        (
            _hybrid_cfg(spec=SimpleNamespace(method="mtp"), prefix_caching=True),
            "prefix caching with speculative decoding on a hybrid model",
        ),
        (
            _hybrid_cfg(mode="align", spec=SimpleNamespace(method="mtp")),
            "prefix caching with speculative decoding on a hybrid model",
        ),
    ],
)
def test_hybrid_models_record_the_unsupported_v2_features(config, feature):
    policy = get_neuron_model_runner_v2_policy(config)

    assert feature in policy.unsupported_features
    with pytest.raises(ValueError, match="does not yet support"):
        validate_neuron_model_runner(config)


@pytest.mark.parametrize("mode", [None, "none", "align"])
def test_hybrid_models_keep_v2_in_the_supported_cache_modes(mode):
    policy = get_neuron_model_runner_v2_policy(_hybrid_cfg(mode=mode))

    assert policy.unsupported_features == ()


def test_hybrid_models_default_to_v2():
    config = _cfg(hybrid=True)
    policy = get_neuron_model_runner_v2_policy(config)

    assert policy.default_enabled
    assert policy.unsupported_features == ()
    assert resolve_neuron_model_runner(config)


@pytest.mark.parametrize(
    "cfg_kwargs",
    [
        {"moe": True},
        {"sliding_window": 256},
        {"ep": True},
    ],
    ids=[
        "moe",
        "sliding-window",
        "expert-parallel",
    ],
)
def test_moe_and_swa_default_v1_but_honor_explicit_request(cfg_kwargs, monkeypatch):
    # Bring-up posture: routing defaults to V1 (default_enabled False) but the
    # feature is NOT recorded unsupported, so validate() passes and an explicit
    # VLLM_USE_V2_MODEL_RUNNER=1 request selects V2. Fresh configs per call:
    # the resolve decision is cached per server config.
    policy = get_neuron_model_runner_v2_policy(_cfg(**cfg_kwargs))
    assert not policy.default_enabled
    assert not policy.unsupported_features
    assert not resolve_neuron_model_runner(_cfg(**cfg_kwargs))

    monkeypatch.setattr(policy_module.vllm_envs, "VLLM_USE_V2_MODEL_RUNNER", True)
    assert resolve_neuron_model_runner(_cfg(**cfg_kwargs))
    validate_neuron_model_runner(_cfg(**cfg_kwargs))


@pytest.mark.parametrize(
    "cfg_kwargs",
    [{"moe": True, "dp": 2}, {"ep": True, "dp": 2}, {"moe": True, "ep": True, "dp": 2}],
    ids=["moe-dp", "ep-dp", "moe-ep-dp"],
)
def test_moe_or_ep_with_data_parallelism_is_gated(cfg_kwargs, monkeypatch):
    # MoE/EP x DP is hard-blocked by default: the V2 cross-DP shape sync
    # assumes phase-homogeneous traffic, and mixed prefill/decode phases
    # across ranks raise at runtime. Established policy semantics: an
    # explicit VLLM_USE_V2_MODEL_RUNNER=1 override RESOLVES to V2 with a
    # warning, and VALIDATION raises on the unsupported feature. The
    # experimental VLLM_NEURON_ALLOW_V2_WIDE_EP gate clears the unsupported
    # entry, so validation passes (single-phase deployments and the wide-EP
    # e2e).
    policy = get_neuron_model_runner_v2_policy(_cfg(**cfg_kwargs))
    assert not policy.default_enabled
    assert policy.unsupported_features
    assert not resolve_neuron_model_runner(_cfg(**cfg_kwargs))

    monkeypatch.setattr(policy_module.vllm_envs, "VLLM_USE_V2_MODEL_RUNNER", True)
    # The explicit override resolves (warn-and-honor), but validation raises
    # on the hard block.
    assert resolve_neuron_model_runner(_cfg(**cfg_kwargs))
    with pytest.raises(ValueError):
        validate_neuron_model_runner(_cfg(**cfg_kwargs))

    monkeypatch.setenv("VLLM_NEURON_ALLOW_V2_WIDE_EP", "1")
    policy = get_neuron_model_runner_v2_policy(_cfg(**cfg_kwargs))
    assert not policy.default_enabled
    assert not policy.unsupported_features
    assert resolve_neuron_model_runner(_cfg(**cfg_kwargs))
    validate_neuron_model_runner(_cfg(**cfg_kwargs))


def test_denylisted_architecture_defaults_to_v1():
    # Every architecture on the denylist should fall back to V1. Reading the real
    # list keeps this in sync as the list changes.
    for arch in UNSUPPORTED_V2_NEURON_RUNNER_ARCHITECTURES:
        config = _cfg(architectures=[arch])

        policy = get_neuron_model_runner_v2_policy(config)
        assert not policy.default_enabled, arch
        assert f"model architecture {arch}" in policy.unsupported_features
        assert not resolve_neuron_model_runner(config)


@pytest.mark.parametrize(
    "arch", ["SyntheticNeuronModel", "SyntheticStackedNeuronModel"]
)
def test_synthetic_eager_models_route_to_v1(arch):
    # The synthetic DI test models run eagerly on device and do not set
    # enforce_eager, so they must be denylisted by architecture (the
    # Synthetic DI Sharding GK KV-adaptor test crashed on V2 otherwise).
    config = _cfg(architectures=[arch], kv=_kv(kv_role="kv_producer"))

    policy = get_neuron_model_runner_v2_policy(config)
    assert f"model architecture {arch}" in policy.unsupported_features
    assert not resolve_neuron_model_runner(config)


def test_denylist_reads_hf_config_architectures_fallback():
    # Same check, but through the hf_config.architectures fallback that is used
    # when model_config.architectures is not set.
    for arch in UNSUPPORTED_V2_NEURON_RUNNER_ARCHITECTURES:
        config = _cfg(architectures=None)
        config.model_config.hf_config = SimpleNamespace(architectures=[arch])

        policy = get_neuron_model_runner_v2_policy(config)
        assert not policy.default_enabled, arch
        assert f"model architecture {arch}" in policy.unsupported_features


@pytest.mark.parametrize(
    ("config", "feature"),
    [
        (_cfg(pcp=2), "prefill context parallelism"),
        (_cfg(pp=2), "pipeline parallelism"),
        (_cfg(dbo=True), "dual batch overlap"),
        (_cfg(elastic_ep=True), "elastic expert parallelism"),
        (_cfg(scheduler_cls="example.CustomScheduler"), "custom scheduler"),
    ],
)
def test_unvalidated_features_default_to_v1(config, feature):
    policy = get_neuron_model_runner_v2_policy(config)

    assert policy.default_enabled
    assert feature in policy.unsupported_features
    assert not resolve_neuron_model_runner(config)


@pytest.mark.parametrize("async_sched", [False, True])
def test_lora_runs_on_v2_by_default(async_sched):
    config = _cfg(async_sched=async_sched, lora=object())

    policy = get_neuron_model_runner_v2_policy(config)
    assert policy.default_enabled
    assert not any("LoRA" in f for f in policy.unsupported_features)
    assert resolve_neuron_model_runner(config)


def test_lora_honors_explicit_v1(monkeypatch):
    monkeypatch.setattr(policy_module.vllm_envs, "VLLM_USE_V2_MODEL_RUNNER", False)

    assert not resolve_neuron_model_runner(_cfg(lora=object()))


def _so_cfg(max_jump_forward_tokens=0, **kwargs):
    config = _cfg(**kwargs)
    config.additional_config["neuron_config"].update(
        enable_structured_outputs=True,
        max_jump_forward_tokens=max_jump_forward_tokens,
    )
    return config


@pytest.mark.parametrize(
    "cfg_kwargs",
    [
        {"async_sched": False},
        {"async_sched": True},
        # Split sampling gives each rank the logits of its own rows, so V2 also
        # serves LM-head DP with async scheduling. LM-head DP runs on V2 by default
        # (see test_embedding_and_lm_head_dp_run_on_v2_by_default).
        {"async_sched": True, "lm_head_dp_size": 2, "dp": 2, "kv": object()},
    ],
    ids=["sync", "async", "async-lm-head-dp"],
)
def test_structured_outputs_run_on_v2_by_default(cfg_kwargs):
    # Synchronous scheduling applies the grammar mask in the target graph. Async
    # scheduling samples in a separate sampler graph (split sampling).
    config = _so_cfg(**cfg_kwargs)

    policy = get_neuron_model_runner_v2_policy(config)
    assert policy.default_enabled
    assert not policy.unsupported_features
    assert resolve_neuron_model_runner(config)


def test_jump_forward_decoding_runs_on_v2_by_default():
    # V2 runs the jump-forward decode graph of vllm_neuron/vllm/worker/v2/jump_forward.py.
    config = _so_cfg(max_jump_forward_tokens=4, async_sched=False)

    policy = get_neuron_model_runner_v2_policy(config)
    assert policy.default_enabled
    assert not policy.unsupported_features
    assert resolve_neuron_model_runner(config)


@pytest.mark.parametrize(
    ("config", "feature"),
    [
        (
            _so_cfg(spec=SimpleNamespace(method="eagle3")),
            "structured outputs with speculative decoding",
        ),
        (
            _so_cfg(lm_head_dp_size=2, async_sched=False),
            "structured outputs with LM-head data parallelism",
        ),
    ],
)
def test_structured_outputs_with_v1_only_features_route_to_v1(config, feature):
    policy = get_neuron_model_runner_v2_policy(config)

    assert feature in policy.unsupported_features
    assert not resolve_neuron_model_runner(config)


def test_gk_decode_structured_outputs_with_lm_head_dp_run_on_v2():
    # The stateless decode graph of GK decode exchanges the mask across the
    # LM-head DP group, so GK decode takes structured outputs with LM-head DP on V2.
    config = _so_cfg(
        architectures=["GptOssForCausalLM"],
        moe=True,
        gk_decode=True,
        fp8_packed_kv=True,
        lm_head_dp_size=2,
    )

    policy = get_neuron_model_runner_v2_policy(config)
    assert policy.default_enabled
    assert not policy.unsupported_features
    assert resolve_neuron_model_runner(config)


def test_gk_decode_debug_logits_route_to_v1():
    config = _cfg(
        architectures=["GptOssForCausalLM"],
        moe=True,
        gk_decode=True,
        fp8_packed_kv=True,
        debug_logits_dir="/tmp/logits",
    )

    policy = get_neuron_model_runner_v2_policy(config)
    assert "debug logits with giga-kernel decode" in policy.unsupported_features
    assert not resolve_neuron_model_runner(config)


def _reasoning_config():
    # --reasoning-parser makes vLLM build a ReasoningConfig with the parser name.
    return SimpleNamespace(reasoning_parser="openai_gptoss")


@pytest.mark.parametrize(
    "make_config",
    [
        partial(_cfg),
        partial(_cfg, architectures=["GptOssForCausalLM"], moe=True),
        partial(_so_cfg, async_sched=False),
    ],
    ids=["dense", "gptoss", "structured-outputs"],
)
def test_reasoning_parser_runs_on_v2_by_default(make_config):
    config = make_config(reasoning_config=_reasoning_config())
    policy = get_neuron_model_runner_v2_policy(config)

    assert policy.default_enabled
    assert not policy.unsupported_features
    assert resolve_neuron_model_runner(config)


def test_reasoning_parser_runs_jump_forward_on_v2():
    config = _so_cfg(
        max_jump_forward_tokens=4,
        async_sched=False,
        reasoning_config=_reasoning_config(),
    )
    policy = get_neuron_model_runner_v2_policy(config)

    assert policy.default_enabled
    assert not policy.unsupported_features
    assert resolve_neuron_model_runner(config)


@pytest.mark.parametrize(
    "cfg_kwargs",
    [
        {"runner_type": "pooling", "async_sched": False},
        # A pooling model samples nothing, so disabled on-device sampling
        # does not matter.
        {
            "runner_type": "pooling",
            "async_sched": False,
            "on_device_sampling": "explicit_none",
        },
        {"prompt_embeds": True},
        {"prompt_embeds": True, "async_sched": False},
        {"runner_type": "pooling", "async_sched": False, "prompt_embeds": True},
    ],
    ids=[
        "pooling",
        "pooling-no-ods",
        "prompt-embeds",
        "prompt-embeds-sync",
        "pooling-prompt-embeds",
    ],
)
def test_pooling_and_prompt_embeds_run_on_v2_by_default(cfg_kwargs):
    config = _cfg(**cfg_kwargs)
    policy = get_neuron_model_runner_v2_policy(config)

    assert policy.default_enabled
    assert policy.unsupported_features == ()
    assert resolve_neuron_model_runner(config)


def test_dense_dcp_runs_on_v2_by_default():
    config = _cfg(dcp=2)
    policy = get_neuron_model_runner_v2_policy(config)

    assert policy.default_enabled
    assert policy.unsupported_features == ()
    assert resolve_neuron_model_runner(config)


def test_dcp_does_not_lift_the_moe_default():
    # MoE keeps its own V1 default with DCP on; DCP adds no gate of its own.
    policy = get_neuron_model_runner_v2_policy(_cfg(moe=True, dcp=2))
    assert not policy.default_enabled
    assert not policy.unsupported_features
    assert not resolve_neuron_model_runner(_cfg(moe=True, dcp=2))


@pytest.mark.parametrize(
    ("config", "feature"),
    [
        (_cfg(runner_type="pooling"), "pooling with async scheduling"),
        (
            _cfg(runner_type="pooling", async_sched=False, kv=_kv(kv_role="kv_both")),
            "pooling with KV transfer",
        ),
        (
            _cfg(prompt_embeds=True, kv=_kv(kv_role="kv_consumer")),
            "prompt embeddings with KV transfer",
        ),
        (
            _cfg(prompt_embeds=True, kv=_kv(kv_role="kv_producer")),
            "prompt embeddings with KV transfer",
        ),
        (
            _cfg(prompt_embeds=True, spec=SimpleNamespace(method="eagle3")),
            "prompt embeddings with speculative decoding",
        ),
    ],
)
def test_pooling_and_prompt_embeds_combinations_route_to_v1(config, feature):
    # Pooling reads its output back in the step that ran it. Prompt
    # embeddings reach prefill graphs only, so a decode or verify row that
    # consumes the last prompt position (after a KV transfer, or a
    # speculative bootstrap row) cannot read one.
    policy = get_neuron_model_runner_v2_policy(config)

    assert feature in policy.unsupported_features
    assert not resolve_neuron_model_runner(config)


def _spec(method="eagle3"):
    return SimpleNamespace(method=method, num_speculative_tokens=3)


@pytest.mark.parametrize("prefix_caching", [False, True])
@pytest.mark.parametrize("moe", [False, True])
def test_eagle3_runs_on_v2_by_default(moe, prefix_caching):
    config = _cfg(spec=_spec(), moe=moe, prefix_caching=prefix_caching)
    policy = get_neuron_model_runner_v2_policy(config)

    assert policy.default_enabled
    assert policy.unsupported_features == ()
    assert resolve_neuron_model_runner(config)
    validate_neuron_model_runner(config)


def test_other_speculative_methods_run_on_v1_by_default():
    config = _cfg(spec=_spec("ngram"))
    policy = get_neuron_model_runner_v2_policy(config)

    assert not policy.default_enabled
    assert "speculative decoding" in policy.unsupported_features
    assert not resolve_neuron_model_runner(config)


def _dflash_spec(architecture="DFlashDraftModel"):
    spec = _spec("dflash")
    spec.draft_model_config = SimpleNamespace(architecture=architecture)
    return spec


@pytest.mark.parametrize("prefix_caching", [False, True])
def test_dflash_runs_on_v2_by_default(prefix_caching):
    config = _cfg(spec=_dflash_spec(), prefix_caching=prefix_caching)
    assert get_neuron_model_runner_v2_policy(config) == (True, ())
    assert resolve_neuron_model_runner(config)
    validate_neuron_model_runner(config)


@pytest.mark.parametrize(
    ("cfg_kwargs", "feature"),
    [
        ({"dp": 2}, "DFlash with data parallelism"),
        ({"dcp": 2}, "DFlash with decode context parallelism"),
        ({"moe": True}, "DFlash with a Mixture-of-Experts target"),
        ({"ep": True}, "DFlash with a Mixture-of-Experts target"),
        ({"sliding_window": 128}, "DFlash with a sliding-window target"),
        ({"kv": _kv(kv_role="kv_both")}, "DFlash with KV transfer"),
        ({"fp8_packed_kv": True}, "DFlash with packed FP8 KV"),
    ],
    ids=["dp", "dcp", "moe", "ep", "swa", "kv-transfer", "packed-fp8"],
)
def test_dflash_records_unvalidated_combinations(cfg_kwargs, feature):
    config = _cfg(spec=_dflash_spec(), **cfg_kwargs)
    policy = get_neuron_model_runner_v2_policy(config)

    assert feature in policy.unsupported_features
    assert not resolve_neuron_model_runner(config)
    with pytest.raises(ValueError, match=feature):
        validate_neuron_model_runner(config)


def test_dflash_candidate_head_draft_stays_on_v1():
    config = _cfg(spec=_dflash_spec("DFlash2DraftModel"))
    policy = get_neuron_model_runner_v2_policy(config)

    assert "DFlash draft architecture DFlash2DraftModel" in policy.unsupported_features


def test_peagle_draft_routing(monkeypatch):
    spec = _spec()
    spec.draft_model_config = SimpleNamespace(
        hf_config=SimpleNamespace(ptd_token_id=128002)
    )
    dense = _cfg(spec=spec)
    assert get_neuron_model_runner_v2_policy(dense) == (True, ())
    assert resolve_neuron_model_runner(dense)

    # A MoE sliding-window target defaults to V1 and honors an explicit request.
    moe_swa = _cfg(spec=spec, moe=True, sliding_window=128)
    assert get_neuron_model_runner_v2_policy(moe_swa) == (False, ())
    assert not resolve_neuron_model_runner(moe_swa)
    monkeypatch.setattr(policy_module.vllm_envs, "VLLM_USE_V2_MODEL_RUNNER", True)
    assert resolve_neuron_model_runner(moe_swa)
    validate_neuron_model_runner(moe_swa)


def test_eagle3_with_dense_data_parallelism_runs_on_v2():
    config = _cfg(spec=_spec(), dp=2)
    policy = get_neuron_model_runner_v2_policy(config)

    assert policy.default_enabled
    assert policy.unsupported_features == ()
    assert resolve_neuron_model_runner(config)
    validate_neuron_model_runner(config)


def test_eagle3_with_decode_context_parallelism_runs_on_v1():
    config = _cfg(spec=_spec(), dcp=2)

    assert "speculative decoding with decode-context parallelism" in (
        get_neuron_model_runner_v2_policy(config).unsupported_features
    )
    assert not resolve_neuron_model_runner(config)


@pytest.mark.parametrize(
    "cfg_kwargs", [{"moe": True}, {"ep": True}], ids=["moe", "expert_parallel"]
)
def test_eagle3_with_moe_data_parallelism_follows_the_wide_ep_gate(
    monkeypatch, cfg_kwargs
):
    # Without the gate V2 must not serve it, and with the gate it must still
    # need an explicit request, as for plain V2.
    config = _cfg(spec=_spec(), dp=2, **cfg_kwargs)
    assert get_neuron_model_runner_v2_policy(config).unsupported_features
    assert not resolve_neuron_model_runner(config)

    monkeypatch.setenv("VLLM_NEURON_ALLOW_V2_WIDE_EP", "1")
    policy = get_neuron_model_runner_v2_policy(_cfg(spec=_spec(), dp=2, **cfg_kwargs))
    assert not policy.default_enabled
    assert policy.unsupported_features == ()
    assert not resolve_neuron_model_runner(_cfg(spec=_spec(), dp=2, **cfg_kwargs))

    monkeypatch.setattr(policy_module.vllm_envs, "VLLM_USE_V2_MODEL_RUNNER", True)
    config = _cfg(spec=_spec(), dp=2, **cfg_kwargs)
    assert resolve_neuron_model_runner(config)
    validate_neuron_model_runner(config)


def test_native_cpu_kv_offloading_stays_on_v2():
    # platform.py redirects native offloading to NeuronOffloadingConnector,
    # whose worker handles the V2 cache layout, so it must not fall back to V1.
    config = _cfg(kv_offloading_size=2, prefix_caching=True)
    policy = get_neuron_model_runner_v2_policy(config)

    assert policy.default_enabled
    assert not policy.unsupported_features
    assert resolve_neuron_model_runner(config)


def test_non_native_kv_offloading_backend_routes_to_v1():
    config = _cfg(kv_offloading_size=2, kv_offloading_backend="lmcache")
    policy = get_neuron_model_runner_v2_policy(config)

    assert "KV offloading backend 'lmcache'" in policy.unsupported_features
    assert not resolve_neuron_model_runner(config)


def test_simple_kv_offload_connector_routes_to_v1(monkeypatch):
    # VLLM_USE_SIMPLE_KV_OFFLOAD swaps in SimpleCPUOffloadConnector, which has
    # no Neuron adapter.
    monkeypatch.setattr(
        policy_module.vllm_envs, "VLLM_USE_SIMPLE_KV_OFFLOAD", True, raising=False
    )
    config = _cfg(kv_offloading_size=2)
    policy = get_neuron_model_runner_v2_policy(config)

    assert "KV offloading backend 'native'" in policy.unsupported_features
    assert not resolve_neuron_model_runner(config)


@pytest.mark.parametrize(
    "component_dp",
    [
        {"embedding_dp_size": 2},
        {"lm_head_dp_size": 2},
        {"draft_mlp_dp_size": 2},
    ],
    ids=["embedding-dp", "lm-head-dp", "draft-mlp-dp"],
)
def test_eagle3_with_dense_component_dp_runs_on_v2_by_default(component_dp):
    # The idle-rank dummy also dispatches the draft graph, so EAGLE3 with
    # embedding/LM-head/draft-MLP DP across DP ranks runs on V2.
    config = _cfg(spec=_spec(), dp=2, kv=object(), **component_dp)

    policy = get_neuron_model_runner_v2_policy(config)
    assert policy.default_enabled
    assert policy.unsupported_features == ()
    assert resolve_neuron_model_runner(config)
    validate_neuron_model_runner(config)


@pytest.mark.parametrize(
    "component_dp",
    [{"embedding_dp_size": 2, "lm_head_dp_size": 2}, {"draft_mlp_dp_size": 2}],
    ids=["embedding-lm-head-dp", "draft-mlp-dp"],
)
def test_eagle3_with_component_dp_platform_marker_runs_on_v2(component_dp):
    # The platform gives a dense component-DP model one expert, so it reports
    # is_moe. The EAGLE3 rule must still serve it as dense.
    from vllm_neuron.vllm.platform import NeuronPlatform

    config = _cfg(spec=_spec(), dp=2, kv=object(), **component_dp)
    fields = {k: v for k, v in vars(config.model_config).items() if k != "is_moe"}
    config.model_config = _ExpertCountModelConfig(
        **fields, model_arch_config=SimpleNamespace(num_experts=0)
    )
    NeuronPlatform._maybe_enable_moe_for_component_dp(config)
    assert config.model_config.is_moe

    assert resolve_neuron_model_runner(config)
    validate_neuron_model_runner(config)


def test_eagle3_with_component_dp_and_ep_dp_defaults_v1_but_honors_explicit_request(
    monkeypatch,
):
    # Expert parallelism across DP ranks keeps the plain V2 wide-EP posture
    # with EAGLE3, also with component DP: V1 by default outside
    # _V2_DEFAULT_MOE_ARCHITECTURES (GPT-OSS: test_gptoss_defaults_to_v2).
    monkeypatch.setenv("VLLM_NEURON_ALLOW_V2_WIDE_EP", "1")

    def config():
        return _cfg(spec=_spec(), dp=2, moe=True, ep=True, lm_head_dp_size=2)

    policy = get_neuron_model_runner_v2_policy(config())
    assert not policy.default_enabled
    assert policy.unsupported_features == ()
    assert not resolve_neuron_model_runner(config())

    monkeypatch.setattr(policy_module.vllm_envs, "VLLM_USE_V2_MODEL_RUNNER", True)
    assert resolve_neuron_model_runner(config())
    validate_neuron_model_runner(config())


def test_eagle3_with_packed_fp8_kv_defaults_to_v2():
    config = _cfg(spec=_spec(), fp8_packed_kv=True)
    policy = get_neuron_model_runner_v2_policy(config)

    assert policy.default_enabled
    assert not policy.unsupported_features
    assert resolve_neuron_model_runner(config)
    validate_neuron_model_runner(config)


def test_gptoss_gk_eagle3_decode_runs_on_v2_with_greedy_or_synthetic(
    monkeypatch,
):
    # The GPT-OSS GK decode server with EAGLE3 over DI. GPT-OSS EAGLE3 with
    # expert parallelism across DP ranks defaults to V2. The V2 verify graph
    # accepts greedily or synthetically, and refuses the other rejection
    # sampling methods, by default and on an explicit request.
    def config(method="standard"):
        spec = _spec()
        spec.rejection_sample_method = method
        return _cfg(
            architectures=["GptOssForCausalLM"],
            moe=True,
            spec=spec,
            gk_decode=True,
            ep=True,
            dp=2,
            kv=_kv(),
            fp8_packed_kv=True,
            sliding_window=128,
            lm_head_dp_size=2,
        )

    assert get_neuron_model_runner_v2_policy(config()) == (True, ())
    assert get_neuron_model_runner_v2_policy(config("synthetic")) == (True, ())
    assert get_neuron_model_runner_v2_policy(config("block")) == (
        True,
        ("rejection sampling method 'block'",),
    )
    assert resolve_neuron_model_runner(config())
    assert not resolve_neuron_model_runner(config("block"))
    monkeypatch.setattr(policy_module.vllm_envs, "VLLM_USE_V2_MODEL_RUNNER", True)
    assert resolve_neuron_model_runner(config())
    validate_neuron_model_runner(config())
    validate_neuron_model_runner(config("synthetic"))
    with pytest.raises(ValueError, match="rejection sampling method 'block'"):
        validate_neuron_model_runner(config("block"))


def test_replica_data_parallel_is_supported():
    """``data_parallel_size > 1`` selects V2 and passes explicit validation.

    Replica DP needs no new runner machinery. For a dense model upstream gives every DP
    rank an independent ``EngineCoreProc`` with ``data_parallel_size`` rewritten to 1 and
    routes only MoE models through ``DPEngineCoreProc`` (vllm/v1/engine/core.py), and
    ``_dp_collectives_active`` is False without expert or component DP, so no cross-DP
    collective fires. Each rank is therefore an ordinary single-rank V2 deployment.

    The validation path is asserted as well as the selection path: while DP was gated an
    explicit ``VLLM_USE_V2_MODEL_RUNNER=1`` request did not fall back quietly, it raised
    from ``validate_neuron_model_runner``.
    """
    for dp in (2, 4, 8):
        config = _cfg(dp=dp)
        policy = get_neuron_model_runner_v2_policy(config)

        assert policy.default_enabled
        assert policy.unsupported_features == ()
        assert resolve_neuron_model_runner(config)
        validate_neuron_model_runner(config)


@pytest.mark.parametrize(
    "component_dp",
    [
        {"attention_dp_size": 2},
        {"mlp_dp_size": 2},
        {"attention_dp_size": 2, "lm_head_dp_size": 2},
    ],
    ids=["attention-dp", "mlp-dp", "mixed"],
)
@pytest.mark.parametrize(
    "architectures", [("AnyDenseArchitecture",), ("GptOssForCausalLM",)]
)
def test_component_dp_still_routes_to_v1(component_dp, architectures):
    """Supporting replica DP and DI must not let attention/MLP DP reach V2.

    Component DP is a different feature from replica DP. It shards individual submodules
    across DP ranks and adds all-gather/all-reduce on TP supergroups that span DP. The
    policy reads the component-DP degrees from ``neuron_config``. Attention/MLP DP shard
    host-visible state, so they are rejected as "component data parallelism", alone or
    mixed with the in-graph embedding/LM-head forms, for every architecture. This gate
    is independent of the ``data_parallel_size`` gate and of disaggregated inference.

    This test uses a valid DI config (``kv_transfer_config`` is set). It pins that
    enabling replica DP or DI on V2 does not quietly admit attention/MLP DP.
    """
    config = _cfg(
        dp=2, kv=object(), moe=True, architectures=architectures, **component_dp
    )
    policy = get_neuron_model_runner_v2_policy(config)

    assert "component data parallelism" in policy.unsupported_features
    assert not resolve_neuron_model_runner(config)


@pytest.mark.parametrize(
    "scheduler_cls",
    [
        None,
        "vllm.v1.core.sched.scheduler.Scheduler",
        "vllm.v1.core.sched.async_scheduler.AsyncScheduler",
        "vllm_neuron.vllm.core.scheduler.NeuronScheduler",
        "vllm_neuron.vllm.core.scheduler.NeuronAsyncScheduler",
    ],
)
def test_supported_scheduler_classes_remain_standalone_eligible(scheduler_cls):
    config = _cfg(scheduler_cls=scheduler_cls)
    policy = get_neuron_model_runner_v2_policy(config)

    assert not policy.unsupported_features
    assert resolve_neuron_model_runner(config)


def test_validated_orthogonal_features_remain_standalone_eligible():
    config = _cfg(
        tp=8,
        prefix_caching=True,
        quantization="modelopt",
        kv_segment_size_buckets=[2048],
        chunked_prefill=True,
    )

    policy = get_neuron_model_runner_v2_policy(config)
    assert policy.default_enabled
    assert not policy.unsupported_features
    assert resolve_neuron_model_runner(config)


# ---------------------------------------------------------------------------
# disaggregated inference (DI) selection.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    (
        "kv_role",
        "connector",
        "max_model_len",
        "max_num_batched_tokens",
        "kv_segment_size_buckets",
    ),
    [
        ("kv_producer", "NeuronNixlConnector", 512, 512, None),
        ("kv_consumer", "NixlConnector", 512, 512, None),
        ("kv_both", "SomeOtherConnector", 1024, 512, [2048]),
    ],
)
def test_dense_non_spec_di_is_standalone_eligible(
    kv_role,
    connector,
    max_model_len,
    max_num_batched_tokens,
    kv_segment_size_buckets,
):
    # DI selection is role-, connector-, and segmented-prefill-agnostic. Runtime
    # initialization validates the connector; partial-prefix prefill is guarded
    # by the runner.
    config = _cfg(
        kv=_kv(kv_connector=connector, kv_role=kv_role),
        max_model_len=max_model_len,
        max_num_batched_tokens=max_num_batched_tokens,
        kv_segment_size_buckets=kv_segment_size_buckets,
        tp=8,
    )
    policy = get_neuron_model_runner_v2_policy(config)

    assert policy.default_enabled
    assert not policy.unsupported_features
    assert resolve_neuron_model_runner(config)


@pytest.mark.parametrize("field", ["attention_dp_size", "mlp_dp_size"])
def test_component_dp_routes_to_v1(field):
    config = _cfg(**{field: 2})
    policy = get_neuron_model_runner_v2_policy(config)

    assert any("component data parallelism" in f for f in policy.unsupported_features)
    assert not resolve_neuron_model_runner(config)


@pytest.mark.parametrize(
    "cfg_kwargs",
    [
        {"embedding_dp_size": 2},
        {"lm_head_dp_size": 2},
        {"embedding_dp_size": 2, "lm_head_dp_size": 2},
    ],
    ids=["embedding-dp", "lm-head-dp", "both"],
)
def test_embedding_and_lm_head_dp_run_on_v2_by_default(cfg_kwargs):
    # The in-graph component-DP forms run on V2 by default; only attention/MLP
    # DP is recorded unsupported.
    config = _cfg(dp=2, kv=object(), **cfg_kwargs)

    policy = get_neuron_model_runner_v2_policy(config)
    assert policy.default_enabled
    assert not policy.unsupported_features
    assert resolve_neuron_model_runner(config)
    validate_neuron_model_runner(config)


class _ExpertCountModelConfig(SimpleNamespace):
    """Model config whose ``is_moe`` follows the expert count, as in vLLM."""

    @property
    def is_moe(self):
        return self.get_num_experts() > 0

    def get_num_experts(self):
        return self.model_arch_config.num_experts


@pytest.mark.parametrize(
    ("num_experts", "validates"),
    [(0, True), (8, False)],
    ids=["dense-with-platform-marker", "real-moe"],
)
def test_component_dp_expert_marker_is_not_moe(num_experts, validates, monkeypatch):
    # The platform hook sets num_experts=1 on a dense component-DP model before
    # vLLM validates the runner, so the policy must not read the marker as MoE.
    from vllm_neuron.vllm.platform import NeuronPlatform

    config = _cfg(dp=2, kv=object(), embedding_dp_size=2, lm_head_dp_size=2)
    fields = {k: v for k, v in vars(config.model_config).items() if k != "is_moe"}
    config.model_config = _ExpertCountModelConfig(
        **fields, model_arch_config=SimpleNamespace(num_experts=num_experts)
    )
    NeuronPlatform._maybe_enable_moe_for_component_dp(config)
    assert config.model_config.is_moe
    # The default route follows the same rule: V2 for the dense model, V1 for
    # a real MoE model with data parallelism.
    assert resolve_neuron_model_runner(config) == validates

    monkeypatch.setattr(policy_module.vllm_envs, "VLLM_USE_V2_MODEL_RUNNER", True)
    if validates:
        validate_neuron_model_runner(config)
    else:
        with pytest.raises(
            ValueError, match="Mixture-of-Experts with data parallelism"
        ):
            validate_neuron_model_runner(config)


@pytest.mark.parametrize(
    "cfg_kwargs",
    [
        {},
        {"sliding_window": 128},
        {"ep": True},
        {"ep": True, "dp": 2, "kv": object()},
        {"fp8_packed_kv": True},
        {
            "ep": True,
            "dp": 2,
            "kv": object(),
            "fp8_packed_kv": True,
            "embedding_dp_size": 2,
            "lm_head_dp_size": 2,
        },
        {"spec": _spec(), "sliding_window": 128},
        {
            "spec": _spec(),
            "sliding_window": 128,
            "ep": True,
            "dp": 2,
            "kv": object(),
            "fp8_packed_kv": True,
            "embedding_dp_size": 2,
            "lm_head_dp_size": 2,
            "draft_mlp_dp_size": 2,
        },
        {"gk_decode": True, "fp8_packed_kv": True},
        {
            "gk_decode": True,
            "ep": True,
            "dp": 2,
            "kv": object(),
            "fp8_packed_kv": True,
            "lm_head_dp_size": 2,
        },
    ],
    ids=[
        "moe",
        "sliding-window",
        "expert-parallel",
        "wide-ep",
        "packed-fp8-kv",
        "di-decode-target",
        "eagle3",
        "eagle3-di-decode-target",
        "gk-decode",
        "gk-decode-wide-ep",
    ],
)
def test_gptoss_defaults_to_v2(cfg_kwargs):
    # GPT-OSS is a V2-default MoE architecture: every feature of its serving
    # configurations that is validated on V2 routes there by default, without
    # VLLM_USE_V2_MODEL_RUNNER or VLLM_NEURON_ALLOW_V2_WIDE_EP.
    config = _cfg(architectures=["GptOssForCausalLM"], moe=True, **cfg_kwargs)
    policy = get_neuron_model_runner_v2_policy(config)

    assert policy.default_enabled
    assert not policy.unsupported_features
    assert resolve_neuron_model_runner(config)


@pytest.mark.parametrize(
    ("cfg_kwargs", "feature"),
    [
        ({"spec": object()}, "speculative decoding"),
        ({"on_device_sampling": "explicit_none"}, "CPU sampling"),
    ],
    ids=["spec-decode", "cpu-sampling"],
)
def test_gptoss_unsupported_features_route_to_v1(cfg_kwargs, feature):
    # The V2 default does not reach features the V2 runner cannot serve.
    config = _cfg(architectures=["GptOssForCausalLM"], moe=True, **cfg_kwargs)
    policy = get_neuron_model_runner_v2_policy(config)

    assert any(feature in f for f in policy.unsupported_features)
    assert not resolve_neuron_model_runner(config)


def test_upstream_override_zero_forces_v1(monkeypatch):
    monkeypatch.setattr(policy_module.vllm_envs, "VLLM_USE_V2_MODEL_RUNNER", False)

    assert not resolve_neuron_model_runner(_cfg())


def test_upstream_override_one_is_validated(monkeypatch):
    monkeypatch.setattr(policy_module.vllm_envs, "VLLM_USE_V2_MODEL_RUNNER", True)
    config = _cfg(spec=object())
    warning_once = Mock()
    monkeypatch.setattr(policy_module.logger, "warning_once", warning_once)

    assert resolve_neuron_model_runner(config)
    warning_once.assert_called_once()
    assert "speculative decoding" in warning_once.call_args.args[1]
    with pytest.raises(ValueError, match="speculative decoding"):
        validate_neuron_model_runner(config)


def test_runner_decision_is_cached_per_server_config():
    """The decision is resolved once on the server config and reused everywhere.

    Upstream rewrites parallel_config inside the engine-core process: for a dense model it
    sets data_parallel_size to 1 because replica ranks are independent
    (vllm/v1/engine/core.py). Caching the decision on the server config makes the
    server-level answer authoritative, so a per-process re-resolve can never disagree with
    it -- including after deepcopy and pickle, which is how the config reaches the engine.

    Two invariants are asserted:

    * a genuinely unsupported config stays pinned to V1 even when the engine-side copy
      would resolve differently on its own. Speculative decoding is the vehicle here
      because it still routes to V1;
    * replica DP, now a supported feature, resolves to V2 on *both* sides, so upstream's
      ``data_parallel_size -> 1`` rewrite no longer changes the answer at all.
    """
    from vllm.config import VllmConfig

    patch_vllm_config_for_neuron()
    getter = VllmConfig.__dict__["use_v2_model_runner"].fget

    unsupported_server_config = _cfg(spec=object())
    assert not cache_neuron_model_runner_decision(unsupported_server_config)

    # Simulate a process that would resolve differently if it recomputed the policy.
    engine_config = deepcopy(unsupported_server_config)
    engine_config.speculative_config = None
    assert resolve_neuron_model_runner(engine_config)
    assert not cache_neuron_model_runner_decision(engine_config)
    assert not getter(engine_config)

    pickled_engine_config = loads(dumps(unsupported_server_config))
    pickled_engine_config.speculative_config = None
    assert not getter(pickled_engine_config)

    # Replica DP: supported, and stable across upstream's rewrite of data_parallel_size.
    dp_server_config = _cfg(dp=2)
    assert cache_neuron_model_runner_decision(dp_server_config)
    dp_engine_config = deepcopy(dp_server_config)
    dp_engine_config.parallel_config.data_parallel_size = 1
    assert resolve_neuron_model_runner(dp_engine_config)
    assert getter(dp_engine_config)

    dense_server_config = _cfg()
    assert cache_neuron_model_runner_decision(dense_server_config)
    assert getter(dense_server_config)
    assert not getter(unsupported_server_config)


# ---------------------------------------------------------------------------
# 5b interim selector rejections (route to V1 until the feature lands in V2)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("config", "feature_substr"),
    [
        (_cfg(on_device_sampling="explicit_none"), "on-device sampling"),
        (
            _cfg(logprobs_mode="processed_logits"),
            "logprobs mode 'processed_logits'",
        ),
        (_cfg(enforce_eager=True), "eager"),
        (_cfg(tensor_capture={"x": 1}), "tensor capture"),
        (_cfg(tensor_replacement={"x": 1}), "tensor replacement"),
    ],
)
def test_5b_interim_rejections_route_to_v1(config, feature_substr):
    # These are feature rejections: default_enabled stays True, but the feature
    # lands in unsupported_features so resolve() routes to V1.
    policy = get_neuron_model_runner_v2_policy(config)
    assert any(feature_substr in f.lower() for f in policy.unsupported_features), (
        f"expected a {feature_substr!r} rejection; got {policy.unsupported_features}"
    )
    assert not resolve_neuron_model_runner(config)


@pytest.mark.parametrize(
    "model_kwargs",
    [
        {},
        {"fp8_packed_kv": True},
        {"architectures": ["GptOssForCausalLM"], "moe": True},
    ],
    ids=["dense", "dense-packed-fp8-kv", "gptoss"],
)
def test_decode_context_length_buckets_run_on_v2_by_default(model_kwargs):
    config = _cfg(decode_context_length_buckets=[256, 512], **model_kwargs)

    policy = get_neuron_model_runner_v2_policy(config)
    assert policy.default_enabled
    assert not policy.unsupported_features
    assert resolve_neuron_model_runner(config)
    validate_neuron_model_runner(config)


@pytest.mark.parametrize(
    "cfg_kwargs",
    [
        {"moe": True},
        {"sliding_window": 256},
    ],
)
def test_decode_context_length_buckets_keep_other_v1_defaults(cfg_kwargs):
    config = _cfg(decode_context_length_buckets=[256, 512], **cfg_kwargs)

    assert not get_neuron_model_runner_v2_policy(config).default_enabled
    assert not resolve_neuron_model_runner(config)


@pytest.mark.parametrize("spec", [_spec(), _dflash_spec()], ids=["eagle3", "dflash"])
def test_decode_context_length_buckets_keep_speculative_runner(spec):
    bucketed = _cfg(spec=spec, decode_context_length_buckets=[256, 512])

    assert get_neuron_model_runner_v2_policy(
        bucketed
    ) == get_neuron_model_runner_v2_policy(_cfg(spec=spec))


@pytest.mark.parametrize(
    ("cfg_kwargs", "feature_substr"),
    [
        ({"dp": 2, "ep": True}, "bucketing with expert parallelism"),
        ({"dp": 2, "embedding_dp_size": 2}, "bucketing with component data"),
    ],
)
def test_decode_context_length_buckets_unsupported_combinations(
    cfg_kwargs, feature_substr
):
    config = _cfg(decode_context_length_buckets=[256, 512], **cfg_kwargs)

    policy = get_neuron_model_runner_v2_policy(config)

    assert any(feature_substr in f for f in policy.unsupported_features), (
        policy.unsupported_features
    )
    assert not resolve_neuron_model_runner(config)


def test_5b_plain_dense_ods_config_not_rejected():
    config = _cfg(set_neuron_max_logprobs=False, model_max_logprobs=20)
    policy = get_neuron_model_runner_v2_policy(config)
    assert policy.default_enabled
    assert not policy.unsupported_features, (
        f"a normal no-logprobs Llama must not be rejected; got {policy.unsupported_features}"
    )
    assert resolve_neuron_model_runner(config)


def test_raw_logprobs_with_explicit_neuron_gather_is_eligible():
    config = _cfg(max_logprobs=5, logprobs_mode="raw_logprobs")

    policy = get_neuron_model_runner_v2_policy(config)

    assert not policy.unsupported_features
    assert resolve_neuron_model_runner(config)


def test_model_max_logprobs_fallback_is_di_eligible():
    config = _cfg(
        kv=_kv(kv_role="kv_both"),
        set_neuron_max_logprobs=False,
        model_max_logprobs=-1,
        logprobs_mode="raw_logits",
    )

    policy = get_neuron_model_runner_v2_policy(config)

    assert not policy.unsupported_features
    assert resolve_neuron_model_runner(config)


def test_processed_logprobs_falls_back_to_v1():
    # processed_logprobs is unsupported on MRv2 (raw modes only) -> route to V1.
    config = _cfg(max_logprobs=5, logprobs_mode="processed_logprobs")

    policy = get_neuron_model_runner_v2_policy(config)

    assert any(
        "logprobs mode 'processed_logprobs'" in f for f in policy.unsupported_features
    ), policy.unsupported_features
    assert not resolve_neuron_model_runner(config)


@pytest.mark.parametrize(
    ("architecture", "multimodal"),
    [
        ("LlamaForCausalLM", False),
        ("Qwen3ForCausalLM", False),
        ("Qwen3VLForConditionalGeneration", True),
        ("Qwen3ASRForConditionalGeneration", True),
    ],
)
def test_dense_debug_logits_stays_standalone_eligible(architecture, multimodal):
    config = _cfg(
        architectures=[architecture],
        multimodal=multimodal,
        debug_logits_dir="/tmp/debug-logits",
    )

    policy = get_neuron_model_runner_v2_policy(config)
    assert policy.default_enabled
    assert not policy.unsupported_features
    assert resolve_neuron_model_runner(config)


def test_gptoss_debug_logits_not_recorded_unsupported(monkeypatch):
    # GPT-OSS routes to V2 by default, and an explicit request with debug
    # logits enabled must validate cleanly.
    config = _cfg(
        architectures=["GptOssForCausalLM"],
        moe=True,
        debug_logits_dir="/tmp/debug-logits",
    )

    policy = get_neuron_model_runner_v2_policy(config)
    assert policy.default_enabled
    assert not policy.unsupported_features

    monkeypatch.setattr(policy_module.vllm_envs, "VLLM_USE_V2_MODEL_RUNNER", True)
    validate_neuron_model_runner(
        _cfg(
            architectures=["GptOssForCausalLM"],
            moe=True,
            debug_logits_dir="/tmp/debug-logits",
        )
    )


@pytest.mark.parametrize(
    "component_dp",
    [
        {"embedding_dp_size": 2},
        {"lm_head_dp_size": 2},
        {"embedding_dp_size": 2, "lm_head_dp_size": 2},
    ],
    ids=["embedding-dp", "lm-head-dp", "both"],
)
def test_debug_logits_with_embedding_and_lm_head_dp_validates(
    component_dp, monkeypatch
):
    def config():
        return _cfg(
            dp=2,
            kv=object(),
            architectures=["LlamaForCausalLM"],
            debug_logits_dir="/tmp/debug-logits",
            **component_dp,
        )

    assert not get_neuron_model_runner_v2_policy(config()).unsupported_features

    monkeypatch.setattr(policy_module.vllm_envs, "VLLM_USE_V2_MODEL_RUNNER", True)
    validate_neuron_model_runner(config())


class TestMaxConcurrentBatches:
    """The async batch queue may be deeper than upstream's 2, but only when asked.

    ``EngineCore`` reads ``max_concurrent_batches`` one time as ``batch_queue_size``. Upstream
    pins it to 2 for async scheduling at ``pipeline_parallel_size <= 1``, which leaves the host
    exactly one device step of slack. A deeper queue buys the decode step milliseconds and
    costs correctness on a configuration that was not measured, so the variable decides.
    """

    @staticmethod
    def _set_depth(monkeypatch, value):
        """Ask for a depth the way an operator does."""
        monkeypatch.setattr(
            policy_module.neuron_envs,
            "VLLM_NEURON_BATCH_QUEUE_DEPTH",
            value,
            raising=False,
        )

    @staticmethod
    def _config_cls(upstream_value=2):
        """Build a stand-in class shaped like ``VllmConfig`` for this one property."""

        class Config:
            def __init__(self, async_scheduling=True, pipeline_parallel_size=1):
                self.scheduler_config = SimpleNamespace(
                    async_scheduling=async_scheduling
                )
                self.parallel_config = SimpleNamespace(
                    pipeline_parallel_size=pipeline_parallel_size
                )

            @property
            def max_concurrent_batches(self) -> int:
                """Upstream docstring."""
                return upstream_value

        return Config

    def test_off_by_default_upstream_owns_the_depth(self, monkeypatch):
        """A run that asks for nothing must get upstream's depth.

        This is the whole safety property. The model runner keeps one step of sampled tokens,
        so upstream's 2 is the only depth every configuration can serve. When this override
        applied unconditionally, two GPT-OSS 20B logit tests read corrupted logits at
        scattered token offsets while the rest of the sequence looked healthy.
        """
        self._set_depth(monkeypatch, 0)
        config_cls = self._config_cls(upstream_value=2)
        policy_module._apply_max_concurrent_batches(config_cls)
        assert (
            config_cls(
                async_scheduling=True, pipeline_parallel_size=1
            ).max_concurrent_batches
            == 2
        )

    def test_the_shipped_default_is_off(self, monkeypatch):
        """Reading it must not raise, and the shipped default must be off.

        Clear the variable first. A performance host exports it, so reading the ambient shell
        would assert a property of the machine rather than of the shipped default.
        """
        monkeypatch.delenv("VLLM_NEURON_BATCH_QUEUE_DEPTH", raising=False)
        from vllm_neuron import envs

        assert envs.VLLM_NEURON_BATCH_QUEUE_DEPTH == 0

    @pytest.mark.parametrize("depth", [2, 3, 4])
    def test_the_requested_depth_is_served_not_the_cap(self, monkeypatch, depth):
        """Serve the number that was asked for, across the whole accepted range.

        Asking for exactly the cap cannot show this: returning the cap constant and returning
        the request are the same answer at 4. A depth below the cap separates them, so this is
        what catches a regression back to a hardcoded depth, which is the bug that broke two
        GPT-OSS 20B logit tests.
        """
        self._set_depth(monkeypatch, depth)
        config_cls = self._config_cls(upstream_value=2)
        policy_module._apply_max_concurrent_batches(config_cls)
        assert (
            config_cls(
                async_scheduling=True, pipeline_parallel_size=1
            ).max_concurrent_batches
            == depth
        )

    def test_a_requested_depth_is_honoured(self, monkeypatch):
        """The host needs more than one device step of slack on the decode configuration.

        With the override never applying, the step period is host-bound whenever the host
        critical path is longer than one device step.
        """
        self._set_depth(monkeypatch, 4)
        config_cls = self._config_cls()
        policy_module._apply_max_concurrent_batches(config_cls)
        assert (
            config_cls(
                async_scheduling=True, pipeline_parallel_size=1
            ).max_concurrent_batches
            == 4
        )

    def test_a_depth_below_the_minimum_is_refused(self, monkeypatch):
        """Depth 1 removes the batch queue entirely, so it is slower than doing nothing.

        EngineCore builds the queue only above 1, so serving 1 would leave async scheduling on
        with every step serialised. Serve upstream instead.
        """
        self._set_depth(monkeypatch, 1)
        config_cls = self._config_cls(upstream_value=2)
        policy_module._apply_max_concurrent_batches(config_cls)
        assert (
            config_cls(
                async_scheduling=True, pipeline_parallel_size=1
            ).max_concurrent_batches
            == 2
        )

    def test_the_unset_default_is_silent(self, monkeypatch, caplog):
        """Every service starts with this unset, so the off path must stay quiet.

        Removing or narrowing the off test routes the ordinary unset case into the
        out-of-range branch, putting an ERROR in every server log.
        """
        self._set_depth(monkeypatch, 0)
        config_cls = self._config_cls(upstream_value=2)
        with caplog.at_level(logging.ERROR):
            policy_module._apply_max_concurrent_batches(config_cls)
        assert "VLLM_NEURON_BATCH_QUEUE_DEPTH" not in caplog.text

    def test_a_depth_outside_the_range_says_so(self, monkeypatch, caplog):
        """A refused depth must be visible, or an operator believes it applied."""
        self._set_depth(monkeypatch, 6)
        config_cls = self._config_cls(upstream_value=2)
        with caplog.at_level(logging.ERROR):
            policy_module._apply_max_concurrent_batches(config_cls)
        assert "VLLM_NEURON_BATCH_QUEUE_DEPTH" in caplog.text

    def test_the_accepted_range_keeps_a_batch_queue(self):
        """Below the minimum EngineCore builds no queue; above the maximum corrupts input_ids."""
        assert policy_module.NEURON_MIN_BATCH_QUEUE_DEPTH == 2
        assert (
            policy_module.NEURON_MIN_BATCH_QUEUE_DEPTH
            < policy_module.NEURON_MAX_BATCH_QUEUE_DEPTH
        )

    def test_a_depth_above_the_cap_is_refused(self, monkeypatch):
        """Depth 6 corrupts input_ids, so serve upstream rather than a known-bad depth."""
        self._set_depth(monkeypatch, 6)
        config_cls = self._config_cls(upstream_value=2)
        policy_module._apply_max_concurrent_batches(config_cls)
        assert (
            config_cls(
                async_scheduling=True, pipeline_parallel_size=1
            ).max_concurrent_batches
            == 2
        )

    def test_the_cap_stays_below_the_value_that_corrupts_input_ids(self):
        """Depth 6 corrupts input_ids, so the cap must stay under it."""
        assert 2 < policy_module.NEURON_MAX_BATCH_QUEUE_DEPTH < 6

    def test_pipeline_parallel_keeps_the_upstream_value(self, monkeypatch):
        """With pipeline parallel the number must equal the pipeline depth."""
        self._set_depth(monkeypatch, 4)
        config_cls = self._config_cls(upstream_value=7)
        policy_module._apply_max_concurrent_batches(config_cls)
        assert (
            config_cls(
                async_scheduling=True, pipeline_parallel_size=7
            ).max_concurrent_batches
            == 7
        )

    def test_synchronous_scheduling_keeps_the_upstream_value(self, monkeypatch):
        """Without async scheduling there is no batch queue to deepen."""
        self._set_depth(monkeypatch, 4)
        config_cls = self._config_cls(upstream_value=1)
        policy_module._apply_max_concurrent_batches(config_cls)
        assert (
            config_cls(
                async_scheduling=False, pipeline_parallel_size=1
            ).max_concurrent_batches
            == 1
        )

    def test_the_upstream_getter_is_not_called_on_the_neuron_path(self, monkeypatch):
        """Reading the upstream getter resolves the runner policy, so do not call it.

        Calling upstream first and overriding the answer afterwards would still resolve it.
        """
        self._set_depth(monkeypatch, 4)
        calls = []

        class Config:
            def __init__(self):
                self.scheduler_config = SimpleNamespace(async_scheduling=True)
                self.parallel_config = SimpleNamespace(pipeline_parallel_size=1)

            @property
            def max_concurrent_batches(self) -> int:
                calls.append(1)
                return 2

        policy_module._apply_max_concurrent_batches(Config)
        assert Config().max_concurrent_batches == 4
        assert calls == []

    def test_applying_twice_does_not_stack(self, monkeypatch):
        """The policy patch runs from more than one entry point."""
        self._set_depth(monkeypatch, 4)
        config_cls = self._config_cls()
        policy_module._apply_max_concurrent_batches(config_cls)
        first = config_cls.max_concurrent_batches
        policy_module._apply_max_concurrent_batches(config_cls)
        assert config_cls.max_concurrent_batches is first

    def test_a_class_without_the_property_is_left_alone(self, monkeypatch):
        """A vLLM that has no such property must not gain one.

        Ask for a depth first, or the env gate returns before the class is ever inspected and
        the assertion holds for the wrong reason.
        """
        self._set_depth(monkeypatch, 4)

        class Config:
            pass

        policy_module._apply_max_concurrent_batches(Config)
        assert not hasattr(Config, "max_concurrent_batches")


class TestMaxConcurrentBatchesStaysWired:
    """The override must run from the policy patch, or a requested depth is silently ignored.

    Nothing raises and no answer changes if the call is dropped: the host just loses the extra
    device steps of slack and the step period becomes host-bound again. Assert the wiring
    through the real entry point, not the helper in isolation.
    """

    # Below NEURON_MAX_BATCH_QUEUE_DEPTH on purpose: at the cap, serving the constant and
    # serving the request give the same answer, so the assertion could not tell them apart.
    WIRED_DEPTH = 3

    @staticmethod
    def _set_depth(monkeypatch, value=WIRED_DEPTH):
        monkeypatch.setattr(
            policy_module.neuron_envs,
            "VLLM_NEURON_BATCH_QUEUE_DEPTH",
            value,
            raising=False,
        )

    @staticmethod
    def _config_cls():
        class Config:
            def __init__(self):
                self.scheduler_config = SimpleNamespace(async_scheduling=True)
                self.parallel_config = SimpleNamespace(pipeline_parallel_size=1)

            @property
            def use_v2_model_runner(self) -> bool:
                """Upstream docstring."""
                return False

            @property
            def max_concurrent_batches(self) -> int:
                """Upstream docstring."""
                return 2

        return Config

    def test_the_policy_patch_installs_the_depth_override(self, monkeypatch):
        """_apply_neuron_policy_patch is the single entry point both apply paths use."""
        self._set_depth(monkeypatch)
        config_cls = self._config_cls()
        policy_module._apply_neuron_policy_patch(config_cls)
        assert config_cls().max_concurrent_batches == self.WIRED_DEPTH

    def test_the_depth_override_runs_before_the_policy_early_return(self, monkeypatch):
        """The policy patch returns early once installed, so order is load-bearing.

        Placed after that return, a second invocation would skip it, and a spawned engine is
        exactly a second invocation.
        """
        self._set_depth(monkeypatch)
        config_cls = self._config_cls()
        # Mark the policy as already installed, which triggers the early return.
        policy_module._apply_neuron_policy_patch(config_cls)
        second = self._config_cls()
        second.use_v2_model_runner = config_cls.__dict__["use_v2_model_runner"]
        policy_module._apply_neuron_policy_patch(second)
        assert second().max_concurrent_batches == self.WIRED_DEPTH


def test_packed_prefill_routes_to_v1(monkeypatch):
    """VLLM_NEURON_MAX_PREFILLS_PER_BATCH > 1 is a V1-only feature."""
    monkeypatch.setattr(policy_module.vllm_envs, "VLLM_USE_V2_MODEL_RUNNER", None)
    monkeypatch.setenv("VLLM_NEURON_MAX_PREFILLS_PER_BATCH", "8")
    config = _cfg()
    assert "packed multi-request prefill" in (
        get_neuron_model_runner_v2_policy(config).unsupported_features
    )
    assert not resolve_neuron_model_runner(config)
    monkeypatch.setenv("VLLM_NEURON_MAX_PREFILLS_PER_BATCH", "1")
    assert "packed multi-request prefill" not in (
        get_neuron_model_runner_v2_policy(_cfg()).unsupported_features
    )
