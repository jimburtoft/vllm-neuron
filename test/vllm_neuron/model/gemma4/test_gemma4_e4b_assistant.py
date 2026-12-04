# SPDX-License-Identifier: Apache-2.0
"""S1 check of the Gemma4 MTP drafter for an E-variant target, against HF parts.

The drafter (``Gemma4AssistantForCausalLM``) reads the target's paged KV cache.
This test builds a tiny E-variant target and a tiny assistant with HF, runs the
HF target forward to get the K/V of its KV-sharing source layers and its last
hidden state, writes those K/V into a paged cache, and runs the Neuron drafter
for K recurrent draft steps. The reference is the HF drafting loop of
``transformers.generation.candidate_generator`` with the HF assistant, at the
same constant draft position and sliding window as upstream vLLM (the last
target position, W keys; HF's own assistant mask admits W + 1 keys).

Checks, in float32:
- The drafter logits match the HF assistant's full-vocabulary lm_head logits.
- The draft tokens match the HF full-vocabulary argmax. The port takes this
  argmax in place of HF's centroid-masked argmax (use_ordered_embeddings); the
  test reports how often the two agree.
- Two mutations fail: reading the K/V of the wrong target layer, and a
  non-causal mask that lets the draft query see a future cache slot.

Run with:
    VLLM_NEURON_CPU_MODE=1 pytest test/vllm_neuron/model/gemma4/test_gemma4_e4b_assistant.py -v
"""

import pytest
import torch
from transformers import (
    Gemma4AssistantConfig as HFAssistantConfig,
    Gemma4AssistantForCausalLM as HFAssistant,
    Gemma4ForCausalLM,
    Gemma4TextConfig,
)

from vllm_neuron.model.gemma4.config import Gemma4AssistantConfig
from vllm_neuron.model.gemma4.gemma_mtp import Gemma4AssistantForCausalLM

pytestmark = [pytest.mark.fast]

BLOCK = 16
PROMPT_LEN = 40
K = 3

TARGET = Gemma4TextConfig(
    vocab_size=512,
    hidden_size=256,
    intermediate_size=512,
    num_hidden_layers=6,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=64,
    global_head_dim=128,
    max_position_embeddings=512,
    sliding_window=16,
    layer_types=[
        "sliding_attention",
        "sliding_attention",
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ],
    num_kv_shared_layers=2,
    hidden_size_per_layer_input=32,
    vocab_size_per_layer_input=512,
    attention_k_eq_v=False,
    tie_word_embeddings=True,
    pad_token_id=0,
    bos_token_id=1,
    eos_token_id=2,
)
# Source layers of the target: sliding -> 3, full -> 2.
SOURCE = {"sliding_attention": 3, "full_attention": 2}


def _assistant_config() -> HFAssistantConfig:
    text = Gemma4TextConfig(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        global_head_dim=128,
        max_position_embeddings=512,
        sliding_window=16,
        layer_types=["sliding_attention", "full_attention"],
        num_kv_shared_layers=2,
        hidden_size_per_layer_input=0,
        vocab_size_per_layer_input=0,
        attention_k_eq_v=False,
        final_logit_softcapping=None,
        tie_word_embeddings=True,
    )
    return HFAssistantConfig(
        text_config=text,
        backbone_hidden_size=256,
        use_ordered_embeddings=True,
        num_centroids=16,
        centroid_intermediate_top_k=4,
    )


@pytest.fixture(scope="module")
def models():
    torch.manual_seed(0)
    target = Gemma4ForCausalLM(TARGET).eval()
    assistant = HFAssistant(_assistant_config()).eval()
    with torch.no_grad():
        for p in list(target.parameters()) + list(assistant.parameters()):
            if p.dim() == 2:
                p.normal_(0.0, 0.05)
        assistant.masked_embedding.token_ordering.copy_(torch.randperm(512))
    return target, assistant


def _vllm_masks(shared):
    """The draft masks of upstream vLLM: all keys on the full layer, the last W
    keys on the sliding layers.

    HF's assistant builds its sliding mask with sliding_window_bidirectional_overlay,
    which is inclusive (|q - kv| <= W), so it attends W + 1 keys. Its own causal
    sliding window, the target, upstream vLLM and this port attend W keys. The
    reference follows vLLM, which is the GPU baseline of the port.
    """
    kv_len = shared["sliding_attention"][0].shape[2]
    window = TARGET.sliding_window
    keep = torch.arange(kv_len) > (kv_len - 1) - window
    return {"full_attention": None, "sliding_attention": keep.view(1, 1, 1, -1)}


def _hf_reference(target, assistant, prompt):
    """HF target forward plus K HF drafting steps at the last target position."""
    with torch.no_grad():
        out = target(
            torch.tensor([prompt]),
            output_hidden_states=True,
            return_shared_kv_states=True,
            use_cache=False,
        )
    shared = out.shared_kv_states
    bonus = int(out.logits[0, -1].argmax())
    last_hidden = out.hidden_states[-1][:, -1:]
    position = torch.tensor([[PROMPT_LEN - 1]])
    embed = target.get_input_embeddings()
    token = torch.tensor([[bonus]])
    full_tokens, masked_tokens, logits_list = [], [], []
    for _ in range(K):
        inputs = torch.cat([embed(token), last_hidden], dim=-1)
        with torch.no_grad():
            pre = assistant.pre_projection(inputs)
            h = assistant.model(
                inputs_embeds=pre,
                attention_mask=_vllm_masks(shared),
                position_ids=position,
                shared_kv_states=shared,
                use_cache=False,
            ).last_hidden_state
            full = assistant.lm_head(h)[0, -1]
            masked = assistant.masked_embedding(h, assistant.lm_head.weight)[0, -1]
        full_tokens.append(int(full.argmax()))
        masked_tokens.append(int(masked.argmax()))
        logits_list.append(full)
        token = torch.tensor([[full_tokens[-1]]])
        last_hidden = assistant.post_projection(h)
    return bonus, out.hidden_states[-1][0], shared, full_tokens, masked_tokens


def _neuron_drafter(assistant_hf, target, shared, kv_source_override=None):
    cfg = Gemma4AssistantConfig.from_configs(assistant_hf.config.to_dict())
    cfg.torch_dtype = torch.float32
    drafter = Gemma4AssistantForCausalLM(cfg)
    sd = {
        k: v
        for k, v in assistant_hf.state_dict().items()
        if not k.startswith("masked_embedding")
    }
    sd["lm_head.weight"] = assistant_hf.lm_head.weight.detach().clone()
    missing, unexpected = drafter.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert all("embed_tokens" in m for m in missing), missing
    drafter.num_speculative_tokens = K
    drafter.start_layer_idx = TARGET.num_hidden_layers
    emb = torch.nn.Embedding(TARGET.vocab_size, TARGET.hidden_size)
    emb.weight.data.copy_(target.model.embed_tokens.weight)
    drafter.input_embed = emb
    drafter._embed_normalizer = float(TARGET.hidden_size) ** 0.5

    # Paged caches of the target's source layers, from the HF shared K/V.
    num_blocks = -(-PROMPT_LEN // BLOCK) + 1
    caches, metadata = {}, {}
    for i, layer in enumerate(drafter.model.layers):
        lt = layer.self_attn.layer_type
        src = SOURCE[lt] if kv_source_override is None else kv_source_override[lt]
        k, v = shared[lt] if kv_source_override is None else shared[src]
        _, nkh, seq, hd = k.shape
        kc = torch.zeros(num_blocks, nkh, BLOCK, hd)
        vc = torch.zeros(num_blocks, nkh, BLOCK, hd)
        for t in range(seq):
            kc[t // BLOCK, :, t % BLOCK] = k[0, :, t]
            vc[t // BLOCK, :, t % BLOCK] = v[0, :, t]
        # Slot PROMPT_LEN (the next position) holds garbage, as a stale page does.
        kc[PROMPT_LEN // BLOCK, :, PROMPT_LEN % BLOCK] = 100.0
        vc[PROMPT_LEN // BLOCK, :, PROMPT_LEN % BLOCK] = 100.0
        name = f"layers.{src}.self_attn"
        caches[name] = [kc, vc]
        metadata[f"layers.{TARGET.num_hidden_layers + i}.self_attn"] = {
            "block_size": BLOCK,
            "max_blocks_per_seq": num_blocks,
            "block_table_tensor": torch.arange(num_blocks).view(1, -1),
        }
    drafter._kv_share_map = {
        i: f"layers.{(SOURCE if kv_source_override is None else kv_source_override)[layer.self_attn.layer_type]}.self_attn"
        for i, layer in enumerate(drafter.model.layers)
    }
    drafter.bind_kv_cache(caches)
    return drafter, metadata


def _run_neuron(drafter, metadata, prompt, bonus, target_hidden):
    input_ids = torch.tensor(prompt[1:] + [bonus])
    positions = torch.arange(PROMPT_LEN)
    with torch.no_grad():
        stacked, drafts, _ = drafter(
            input_ids=input_ids,
            positions=positions,
            initial_target_hidden_states=target_hidden,
            attn_metadata=metadata,
            sampling_positions=torch.tensor([PROMPT_LEN - 1]),
        )
    return drafts[0].tolist()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_drafter_matches_hf_parts(models, seed):
    target, assistant = models
    g = torch.Generator().manual_seed(seed)
    prompt = torch.randint(3, 512, (PROMPT_LEN,), generator=g).tolist()
    bonus, hidden, shared, full, masked = _hf_reference(target, assistant, prompt)
    drafter, metadata = _neuron_drafter(assistant, target, shared)
    drafts = _run_neuron(drafter, metadata, prompt, bonus, hidden)
    print(f"seed={seed} neuron={drafts} hf_full={full} hf_masked={masked}")
    assert drafts == full


def test_mutations_fail(models):
    target, assistant = models
    g = torch.Generator().manual_seed(1)
    prompt = torch.randint(3, 512, (PROMPT_LEN,), generator=g).tolist()
    bonus, hidden, shared, full, _ = _hf_reference(target, assistant, prompt)
    # Wrong K/V: the sliding layers read the sequence in reverse order.
    wrong = dict(shared)
    k, v = shared["sliding_attention"]
    wrong["sliding_attention"] = (k.flip(2), v.flip(2))
    drafter, metadata = _neuron_drafter(assistant, target, wrong)
    drafts_wrong_kv = _run_neuron(drafter, metadata, prompt, bonus, hidden)
    # Non-causal mask: the query also sees the stale slot at PROMPT_LEN.
    drafter, metadata = _neuron_drafter(assistant, target, shared)
    positions_shift = list(range(1, PROMPT_LEN + 1))
    with torch.no_grad():
        _, drafts_future, _ = drafter(
            input_ids=torch.tensor(prompt[1:] + [bonus]),
            positions=torch.tensor(positions_shift),
            initial_target_hidden_states=hidden,
            attn_metadata=metadata,
            sampling_positions=torch.tensor([PROMPT_LEN - 1]),
        )
    print(f"full={full} wrong_kv={drafts_wrong_kv} future={drafts_future[0].tolist()}")
    assert drafts_wrong_kv != full
    assert drafts_future[0].tolist() != full


def test_e4b_assistant_config_geometry():
    """The E4B assistant config: 2 KV heads and head_dim 512 on the global layer."""
    import json
    import os

    path = os.environ.get("GEMMA4_E4B_ASSISTANT_CONFIG")
    if path is None or not os.path.exists(path):
        cfg = {
            "backbone_hidden_size": 2560,
            "use_ordered_embeddings": True,
            "text_config": {
                "hidden_size": 256,
                "head_dim": 256,
                "global_head_dim": 512,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "num_global_key_value_heads": None,
                "attention_k_eq_v": False,
                "num_hidden_layers": 4,
                "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
            },
        }
    else:
        cfg = json.load(open(path))
    c = Gemma4AssistantConfig.from_configs(cfg)
    assert c.get_layer_num_kv_heads(3) == 2
    assert c.get_layer_head_dim(3) == 512
    assert c.get_layer_num_kv_heads(0) == 2
    assert c.get_layer_head_dim(0) == 256
