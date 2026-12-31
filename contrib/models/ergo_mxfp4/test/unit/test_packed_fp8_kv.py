"""Packed FP8 K cache writes (prefill pairs, decode single lanes) == the unpacked FP8 cache, swizzled."""
import torch

from ergo_mxfp4_neuron.gemma3_base.model import _put_k, _put_k_rows
from vllm_neuron.functional.attention.attention_decode import _swizzle_packed_k, _unswizzle_packed_k


def _idx(slots, block):
    return (slots // block, torch.zeros_like(slots), slots % block)


def test_packed_writes_match_unpacked():
    torch.manual_seed(0)
    nb, block, d = 8, 32, 128
    ref = torch.zeros(nb, 1, block, d, dtype=torch.float8_e4m3fn)
    pk = _swizzle_packed_k(ref.clone())
    # prefill: 70 tokens of a sequence in blocks 3, 5, 6 (block-aligned start, even count after padding to pairs)
    blocks = torch.tensor([3, 5, 6])
    slots = (blocks.repeat_interleave(block) * block + torch.arange(block).repeat(3))[:70]
    k = (torch.randn(70, d) * 3).to(torch.float8_e4m3fn)
    ref.index_put_(_idx(slots, block), k)
    _put_k_rows(pk, _idx(slots, block), k)
    assert torch.equal(_unswizzle_packed_k(pk).view(torch.uint8), ref.view(torch.uint8))
    # decode: one new token per sequence at odd and even positions, two sequences (disjoint pairs)
    for pos in (70, 71, 72):
        s = torch.tensor([6 * block + pos - 64, 1 * block + pos - 64])
        kn = (torch.randn(2, d) * 3).to(torch.float8_e4m3fn)
        ref.index_put_(_idx(s, block), kn)
        _put_k(pk, _idx(s, block), kn)
        assert torch.equal(_unswizzle_packed_k(pk).view(torch.uint8), ref.view(torch.uint8)), pos


def test_put_k_both_lanes_one_call():
    """Both tokens of a pair in one _put_k call (prefill context write, draft query block) and an odd start."""
    torch.manual_seed(1)
    nb, block, d = 6, 32, 128
    ref = torch.zeros(nb, 1, block, d, dtype=torch.float8_e4m3fn)
    pk = _swizzle_packed_k(ref.clone())
    slots = torch.arange(2 * block + 5, 2 * block + 13)  # 8 tokens from an odd position: 3 pairs split + full pairs
    k = (torch.randn(slots.numel(), d) * 3).to(torch.float8_e4m3fn)
    ref.index_put_(_idx(slots, block), k)
    _put_k(pk, _idx(slots, block), k)
    assert torch.equal(_unswizzle_packed_k(pk).view(torch.uint8), ref.view(torch.uint8))
