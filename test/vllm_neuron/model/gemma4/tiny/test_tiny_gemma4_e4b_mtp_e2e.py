# SPDX-License-Identifier: Apache-2.0
"""Tiny CPU E2E check of Gemma4 MTP speculative decoding for an E-variant target.

Runs the tiny E-variant target of test_tiny_gemma4_e4b_e2e.py through the full
vLLM-Neuron pipeline twice, without and with the MTP drafter (method "mtp"),
and requires the same greedy tokens. Spec decode changes how many positions the
target verifies per step, never which token it picks.

A random drafter has its drafts rejected almost always, which tests only the
rejection path. The drafter here is a "copy" drafter instead: its attention and
MLP outputs are zero, and its pre-projection maps the target embedding of a
token onto the drafter embedding of the same token, so it proposes its input
token again. The tiny target repeats tokens, so many drafts are accepted, and
the accepted-draft path (KV positions, bonus token, recurrent draft steps) runs
too. The test asserts that some drafts are accepted.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest \
        test/vllm_neuron/model/gemma4/tiny/test_tiny_gemma4_e4b_mtp_e2e.py -v
"""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import pytest
import torch
from transformers import (
    Gemma4AssistantConfig,
    Gemma4AssistantForCausalLM,
    Gemma4ForCausalLM,
    Gemma4TextConfig,
)
from vllm import LLM, SamplingParams

from .test_tiny_gemma4_e4b_e2e import PROMPT_LEN, TINY_GEMMA4_E4B_CONFIG

pytestmark = [pytest.mark.fast, pytest.mark.forked]

MAX_TOKENS = 24
NUM_SPEC = 2


@pytest.fixture(scope="module")
def tiny_dirs(tmp_path_factory):
    target_dir = str(tmp_path_factory.mktemp("tiny_gemma4_e4b_target"))
    draft_dir = str(tmp_path_factory.mktemp("tiny_gemma4_e4b_assistant"))
    torch.manual_seed(0)
    target = Gemma4ForCausalLM(TINY_GEMMA4_E4B_CONFIG)
    with torch.no_grad():
        for name, p in target.named_parameters():
            if p.dim() == 2:
                p.normal_(0.0, 0.035)
            elif "norm" in name or "layer_scalar" in name:
                p.uniform_(0.5, 1.5)
    target.to(torch.bfloat16).save_pretrained(target_dir)

    tc = TINY_GEMMA4_E4B_CONFIG
    text = Gemma4TextConfig(
        vocab_size=tc.vocab_size,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=tc.num_attention_heads,
        num_key_value_heads=tc.num_key_value_heads,
        head_dim=128,
        global_head_dim=256,
        max_position_embeddings=tc.max_position_embeddings,
        sliding_window=tc.sliding_window,
        layer_types=["sliding_attention", "full_attention"],
        num_kv_shared_layers=2,
        hidden_size_per_layer_input=0,
        vocab_size_per_layer_input=0,
        attention_k_eq_v=False,
        final_logit_softcapping=None,
        tie_word_embeddings=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    cfg = Gemma4AssistantConfig(
        text_config=text,
        backbone_hidden_size=tc.hidden_size,
        use_ordered_embeddings=True,
        num_centroids=16,
        centroid_intermediate_top_k=4,
    )
    draft = Gemma4AssistantForCausalLM(cfg)
    with torch.no_grad():
        e_d = draft.model.embed_tokens.weight
        e_d.normal_(0.0, 1.0)
        for layer in draft.model.layers:
            layer.self_attn.o_proj.weight.zero_()
            layer.mlp.down_proj.weight.zero_()
        # pre_projection([E_t * sqrt(H), hidden]) ~= E_d, least squares on E_t.
        e_t = target.model.embed_tokens.weight.float() * tc.hidden_size**0.5
        proj = torch.linalg.lstsq(e_t, e_d.float()).solution  # [H_t, H_d]
        pre = torch.zeros_like(draft.pre_projection.weight)
        pre[:, : tc.hidden_size] = proj.T
        draft.pre_projection.weight.copy_(pre)
        draft.masked_embedding.token_ordering.copy_(torch.arange(tc.vocab_size))
    draft.to(torch.bfloat16).save_pretrained(draft_dir)
    g = torch.Generator().manual_seed(1)
    prompt = torch.randint(3, tc.vocab_size, (PROMPT_LEN,), generator=g).tolist()
    return target_dir, draft_dir, prompt


def _generate(target_dir, prompt, tp_size, draft_dir=None):
    kwargs = {}
    if draft_dir is not None:
        kwargs["speculative_config"] = {
            "method": "mtp",
            "model": draft_dir,
            "num_speculative_tokens": NUM_SPEC,
        }
    llm = LLM(
        model=target_dir,
        max_num_seqs=1,
        max_model_len=256,
        block_size=16,
        tensor_parallel_size=tp_size,
        enforce_eager=True,
        enable_prefix_caching=False,
        skip_tokenizer_init=True,
        num_gpu_blocks_override=128,
        async_scheduling=False,
        disable_log_stats=False,
        additional_config={"neuron_config": {"num_batched_tokens_buckets": [128, 256]}},
        **kwargs,
    )
    out = llm.generate(
        [{"prompt_token_ids": prompt}],
        SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True),
    )[0].outputs[0]
    accepted = drafts = 0
    if draft_dir is not None:
        for metric in llm.get_metrics():
            if metric.name == "vllm:spec_decode_num_accepted_tokens":
                accepted = metric.value
            if metric.name == "vllm:spec_decode_num_draft_tokens":
                drafts = metric.value
    return list(out.token_ids), accepted, drafts


@pytest.mark.parametrize("tp_size", [1, 2])
def test_mtp_matches_non_spec(tiny_dirs, tp_size):
    target_dir, draft_dir, prompt = tiny_dirs
    # One process per engine: a second LLM in the same process reuses the
    # destroyed process groups of the first one.
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
        base, _, _ = pool.submit(_generate, target_dir, prompt, tp_size).result()
    with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
        spec, accepted, drafts = pool.submit(
            _generate, target_dir, prompt, tp_size, draft_dir
        ).result()
    print(f"tp={tp_size} base={base}\n     spec={spec} accepted={accepted}/{drafts}")
    first_diff = next((i for i, (a, b) in enumerate(zip(base, spec)) if a != b), None)
    if first_diff is not None:
        # The verify graph has another shape than the decode graph, so a bf16
        # near-tie can flip one token and everything after it. Accept the flip
        # only when HF fp32 puts the two tokens within twice the HF bf16 error.
        ids = torch.tensor([prompt + base[:first_diff]])
        rows = {}
        for dtype in (torch.float32, torch.bfloat16):
            model = Gemma4ForCausalLM.from_pretrained(target_dir, dtype=dtype).eval()
            with torch.no_grad():
                rows[dtype] = model(ids).logits[0, -1].float()
        gap = abs(
            float(
                rows[torch.float32][base[first_diff]]
                - rows[torch.float32][spec[first_diff]]
            )
        )
        noise = float((rows[torch.bfloat16] - rows[torch.float32]).abs().max())
        print(
            f"first difference at {first_diff}: fp32 gap {gap:.4f}, bf16 noise {noise:.4f}"
        )
        assert gap <= 2 * noise, (
            f"spec differs from non-spec at {first_diff}, not a near-tie"
        )
    assert drafts > 0
    assert accepted > 0, "no draft accepted; the accepted-draft path did not run"
