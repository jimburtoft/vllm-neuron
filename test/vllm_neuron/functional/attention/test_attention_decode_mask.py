# SPDX-License-Identifier: Apache-2.0
import pytest

import torch
from nkilib.core.attention.attention_tkg_utils import (
    resize_cache_block_len_for_attention_tkg_kernel,
)
from nkilib.core.attention.gen_mask_tkg_torch import build_full_attention_mask

import vllm_neuron.functional.attention.attention_decode_mask as mask_mod
from vllm_neuron.functional.attention.attention_decode import (
    packed_fp8_viable_for_bucket,
)
from vllm_neuron.functional.attention.attention_decode_mask import (
    P_MAX,
    gen_attention_decode_mask,
    _torch_gen_attention_decode_mask_impl,
    _seq_pos_to_linear_idx,
    _resize_block_len,
    _build_seq_to_linear_map,
)
from vllm_neuron.envs import get_compile_backend_name
from vllm_neuron.accuracy.testing import assert_close

DTYPE = torch.float32

RTOL = 1e-2
BLOCK_LEN = 16

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dcp_local_filled_and_owner(
    cached_seq_len, block_size, dcp_size, dcp_rank, interleave
):
    n = cached_seq_len.to(torch.float32)
    virtual_block_size = block_size * dcp_size
    stride = interleave * dcp_size
    full_virtual_blocks = torch.div(n, virtual_block_size, rounding_mode="trunc")
    remaining = n - full_virtual_blocks * virtual_block_size
    full_strides = torch.div(remaining, stride, rounding_mode="trunc")
    leftover = remaining - full_strides * stride
    local_filled = (
        full_virtual_blocks * block_size
        + full_strides * interleave
        + torch.clamp(leftover - dcp_rank * interleave, min=0, max=interleave)
    )
    owner = torch.div(remaining, interleave, rounding_mode="trunc") % dcp_size
    return local_filled, (owner == dcp_rank).float()


def _build_active_mask(s_active, bs, q_head, device="cpu"):
    """Build the same causal active_mask that gen_attention_decode_mask
    constructs internally, so _torch_gen_attention_decode_mask_impl tests stay in sync."""
    causal = torch.triu(
        torch.ones(s_active, s_active, dtype=torch.float32, device=device)
    )
    return causal[:, None, None, :].expand(s_active, bs, q_head, s_active).contiguous()


def _get_resized_block_len(bs, q_head, s_active, s_prior, block_len=BLOCK_LEN):
    """Get the resized block_len matching the device's LNC."""
    return _resize_block_len(block_len, bs, q_head, s_active, s_prior)


def test_resize_block_len_tracks_runtime_lnc(monkeypatch):
    """The decode-mask resize must follow the process LNC setting."""
    kwargs = dict(block_len=32, bs=1, q_head=64, s_active=1, s_prior=256)

    monkeypatch.setattr(mask_mod, "get_logical_nc_config", lambda: 2)
    assert _resize_block_len(**kwargs) == 1

    monkeypatch.setattr(mask_mod, "get_logical_nc_config", lambda: 1)
    assert _resize_block_len(**kwargs) == 2


# Geometry grid of the nkilib cross-checks. The s_prior values cover the
# buckets below and above the 8192-token flash-attention tile, a partial last
# tile (10240, 24576), and long contexts up to 128k. Each value is a multiple of
# 256, so both LNC degrees divide it into whole 128-token partitions.
_GRID_BLOCK_LENS = (16, 32, 64, 128)
_GRID_LNCS = (1, 2)
_GRID_BATCHES = (1, 2, 8, 16, 64)
_GRID_Q_HEADS = (1, 8, 16)
_GRID_S_PRIORS = (
    256,
    2048,
    8192,
    10240,
    16384,
    20480,
    24576,
    32768,
    65536,
    131072,
)


def _grid():
    for block_len in _GRID_BLOCK_LENS:
        for lnc in _GRID_LNCS:
            for bs in _GRID_BATCHES:
                for q_head in _GRID_Q_HEADS:
                    for s_prior in _GRID_S_PRIORS:
                        yield block_len, lnc, bs, q_head, s_prior


def _kernel_block_len(block_len, lnc, bs, q_head, s_prior):
    """Return the block_len that nkilib attention_tkg uses for this geometry."""
    kernel_block_len, _ = resize_cache_block_len_for_attention_tkg_kernel(
        num_blocks_per_batch=s_prior // block_len,
        block_len=block_len,
        lnc=lnc,
        p_max=P_MAX,
        bs=bs,
        q_head=q_head,
        s_active=1,
    )
    return kernel_block_len


def test_resize_block_len_matches_attention_kernel(monkeypatch):
    """The decode-mask resize gives the nkilib block_len for every geometry."""
    mismatches = []
    for block_len, lnc, bs, q_head, s_prior in _grid():
        monkeypatch.setattr(mask_mod, "get_logical_nc_config", lambda lnc=lnc: lnc)
        actual = _resize_block_len(
            block_len=block_len, bs=bs, q_head=q_head, s_active=1, s_prior=s_prior
        )
        expected = _kernel_block_len(block_len, lnc, bs, q_head, s_prior)
        if actual != expected:
            mismatches.append((block_len, lnc, bs, q_head, s_prior, actual, expected))
    assert not mismatches, (
        f"{len(mismatches)} geometries give a block_len that differs from nkilib "
        f"(block_len, lnc, bs, q_head, s_prior, actual, expected): {mismatches[:10]}"
    )


def test_packed_fp8_gate_matches_attention_kernel(monkeypatch):
    """The packed FP8 gate admits a bucket only if the kernel block_len is >= 2."""
    mismatches = []
    for block_len, lnc, bs, q_head, s_prior in _grid():
        monkeypatch.setattr(mask_mod, "get_logical_nc_config", lambda lnc=lnc: lnc)
        actual = packed_fp8_viable_for_bucket(block_len, bs, q_head, 1, s_prior)
        expected = _kernel_block_len(block_len, lnc, bs, q_head, s_prior) >= 2
        if actual != expected:
            mismatches.append((block_len, lnc, bs, q_head, s_prior, actual))
    assert not mismatches, (
        f"{len(mismatches)} geometries get a packed FP8 gate result that differs "
        f"from the kernel (block_len, lnc, bs, q_head, s_prior, gate): "
        f"{mismatches[:10]}"
    )


@pytest.mark.parametrize(
    "lnc,bs,q_head,s_prior",
    [
        (1, 64, 8, 10240),
        (1, 64, 8, 16384),
        (1, 64, 8, 32768),
        (2, 64, 8, 32768),
        (2, 8, 8, 32768),
        (1, 4, 8, 65536),
    ],
)
def test_torch_mask_matches_nkilib_reference_mask(
    monkeypatch, lnc, bs, q_head, s_prior
):
    """The torch decode mask is the nkilib reference mask for every element."""
    torch.manual_seed(42)
    monkeypatch.setattr(mask_mod, "get_logical_nc_config", lambda: lnc)
    pos = torch.randint(1, s_prior - 1, (bs,)).to(DTYPE)
    expected = build_full_attention_mask(
        pos,
        bs,
        q_head,
        1,
        s_prior,
        lnc=lnc,
        block_len=128,
        include_active_mask=True,
        transposed=True,
    )
    actual = _torch_gen_attention_decode_mask_impl(
        pos.view(1, bs),
        bs=bs,
        q_head=q_head,
        s_active=1,
        s_prior=s_prior,
        block_len=128,
        active_mask=_build_active_mask(1, bs, q_head),
    )
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected.to(actual.dtype))


def test_32k_mask_hides_future_kv_slot(monkeypatch):
    """The 32k mask must hide a future KV slot after position 16,384."""
    monkeypatch.setattr(mask_mod, "get_logical_nc_config", lambda: 1)
    pos_ids = torch.tensor([[16610.0]], dtype=DTYPE)
    mask = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=1,
        q_head=1,
        s_active=1,
        s_prior=32768,
        block_len=128,
        active_mask=_build_active_mask(1, 1, 1),
    )
    # The kernel's 64-token block map puts tokens 24,576 and 16,512 here.
    assert mask[24576, 0, 0, 0] == 0
    assert mask[16386, 0, 0, 0] == 1


def _active_linear_indices(s_active, s_prior, bs, q_head, block_len=BLOCK_LEN):
    """Return the set of linear output indices where active_mask is placed."""
    bl = _get_resized_block_len(bs, q_head, s_active, s_prior, block_len)
    return {_seq_pos_to_linear_idx(s_prior - s_active + k, bl) for k in range(s_active)}


def _extract_sequential_mask(
    mask, bs_idx, qh_idx, sa_idx, bs, q_head, s_active, s_prior, block_len=BLOCK_LEN
):
    """Extract a 1-D mask in sequential position order from the shuffled layout.

    Returns a [s_prior] tensor where result[seq_pos] = mask value at seq_pos.
    """
    bl = _get_resized_block_len(bs, q_head, s_active, s_prior, block_len)
    lin_map = _build_seq_to_linear_map(s_prior, bl)  # [s_prior]
    col = mask[:, bs_idx, qh_idx, sa_idx]  # [s_prior]
    return col[lin_map.long()]


def _compiled_gen_attention_decode_mask(compiler_args: str = None):
    compile_options = {}
    compile_options["compiler_args"] = compiler_args
    return torch.compile(
        gen_attention_decode_mask,
        backend=get_compile_backend_name(),
        fullgraph=True,
        options=compile_options,
    )


@pytest.fixture
def compiled_gen_attention_decode_mask():
    return _compiled_gen_attention_decode_mask()


def test_dcp_path_rejects_misaligned_s_prior():
    with pytest.raises(ValueError, match="must be divisible by 128"):
        gen_attention_decode_mask(
            pos_ids=torch.tensor([[64.0]], dtype=DTYPE),
            bs=1,
            q_head=8,
            s_active=1,
            s_prior=192,
            block_len=BLOCK_LEN,
            local_filled_slots=torch.tensor([64]),
            dcp_active_mask=torch.tensor([1]),
        )


# ---------------------------------------------------------------------------
# _torch_gen_attention_decode_mask_impl output shape / dtype
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bs,q_head,s_active,s_prior",
    [
        (1, 1, 1, 128),
        (1, 8, 1, 256),
        (2, 4, 4, 512),
        (4, 16, 8, 1024),
    ],
)
def test_torch_impl_output_shape(bs, q_head, s_active, s_prior):
    pos_ids = torch.zeros(1, bs * s_active, dtype=DTYPE)
    active_mask = _build_active_mask(s_active, bs, q_head)
    result = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        active_mask=active_mask,
    )
    assert result.shape == (s_prior, bs, q_head, s_active)


# ---------------------------------------------------------------------------
# Torch basic causal mask (verified in sequential position order)
# ---------------------------------------------------------------------------


def test_torch_impl_causal_simple():
    """pos_id=100, s_prior=128 → first 100 prior positions unmasked,
    active position set by active_mask."""
    bs, q_head, s_active, s_prior = 1, 1, 1, 128
    pos_ids = torch.tensor([[100.0]], dtype=DTYPE)
    active_mask = _build_active_mask(s_active, bs, q_head)
    mask = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        active_mask=active_mask,
    )
    seq_col = _extract_sequential_mask(mask, 0, 0, 0, bs, q_head, s_active, s_prior)
    # Positions 0..99 unmasked, 100..126 masked, 127 (active) = 1
    assert torch.all(seq_col[:100] == 1), "first 100 positions should be 1"
    assert torch.all(seq_col[100 : s_prior - s_active] == 0), (
        "positions 100..126 should be 0"
    )
    assert seq_col[s_prior - 1] == 1, "active position should be 1"


def test_torch_impl_causal_all_visible():
    """pos_id >= s_prior → entire column unmasked (active_mask all 1 too)."""
    bs, q_head, s_active, s_prior = 1, 1, 1, 128
    pos_ids = torch.tensor([[200.0]], dtype=DTYPE)
    active_mask = _build_active_mask(s_active, bs, q_head)
    mask = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        active_mask=active_mask,
    )
    assert torch.all(mask == 1)


def test_torch_impl_causal_none_visible():
    """pos_id=0 → prior all masked; only active position is 1."""
    bs, q_head, s_active, s_prior = 1, 1, 1, 128
    pos_ids = torch.tensor([[0.0]], dtype=DTYPE)
    active_mask = _build_active_mask(s_active, bs, q_head)
    mask = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        active_mask=active_mask,
    )
    seq_col = _extract_sequential_mask(mask, 0, 0, 0, bs, q_head, s_active, s_prior)
    assert torch.all(seq_col[: s_prior - s_active] == 0), "prior positions should be 0"
    assert seq_col[s_prior - 1] == 1, "active position should be 1"


def test_torch_impl_causal_multi_batch():
    """Different pos_ids per batch element."""
    bs, q_head, s_active, s_prior = 2, 1, 1, 256
    pos_ids = torch.tensor([[64.0, 200.0]], dtype=DTYPE)
    active_mask = _build_active_mask(s_active, bs, q_head)
    mask = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        active_mask=active_mask,
    )
    # batch 0: first 64 unmasked + active position
    seq0 = _extract_sequential_mask(mask, 0, 0, 0, bs, q_head, s_active, s_prior)
    assert torch.all(seq0[:64] == 1), "batch 0: first 64 should be 1"
    assert torch.all(seq0[64 : s_prior - s_active] == 0), "batch 0: 64..254 should be 0"
    assert seq0[s_prior - 1] == 1, "batch 0: active position should be 1"
    # batch 1: first 200 unmasked + active position
    seq1 = _extract_sequential_mask(mask, 1, 0, 0, bs, q_head, s_active, s_prior)
    assert torch.all(seq1[:200] == 1), "batch 1: first 200 should be 1"
    assert torch.all(seq1[200 : s_prior - s_active] == 0), (
        "batch 1: 200..254 should be 0"
    )
    assert seq1[s_prior - 1] == 1, "batch 1: active position should be 1"


def test_torch_impl_causal_multi_active():
    """Multiple active tokens — prior mask uses min pos_id; staircase in active_mask."""
    bs, q_head, s_active, s_prior = 1, 1, 4, 256
    pos_ids = torch.tensor([[100.0, 101.0, 102.0, 103.0]], dtype=DTYPE)
    active_mask = _build_active_mask(s_active, bs, q_head)

    mask = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        active_mask=active_mask,
    )

    # Prior region: uniform using min(pos_ids)=100
    for col in range(s_active):
        seq_col = _extract_sequential_mask(
            mask, 0, 0, col, bs, q_head, s_active, s_prior
        )
        assert torch.all(seq_col[:100] == 1), f"col {col}: first 100 should be 1"
        assert torch.all(seq_col[100 : s_prior - s_active] == 0), (
            f"col {col}: 100..251 should be 0"
        )

    # Active region: verify overlay at shuffled positions matches active_mask
    bl = _get_resized_block_len(bs, q_head, s_active, s_prior)
    for k in range(s_active):
        lin_idx = _seq_pos_to_linear_idx(s_prior - s_active + k, bl)
        assert torch.equal(mask[lin_idx, :, :, :], active_mask[k, :, :, :])


# ---------------------------------------------------------------------------
# gen_attention_decode_mask non-causal active mask
# ---------------------------------------------------------------------------


def test_non_causal_active_tokens_attend_bidirectionally():
    """Non-causal active tokens should all attend to one another."""
    bs, q_head, s_active, s_prior = 1, 2, 3, 128
    min_pos = 64
    pos_ids = torch.arange(min_pos, min_pos + s_active, dtype=DTYPE).unsqueeze(0)

    mask = gen_attention_decode_mask(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        is_causal=False,
    )

    for qh_idx in range(q_head):
        for active_idx in range(s_active):
            seq_col = _extract_sequential_mask(
                mask,
                bs_idx=0,
                qh_idx=qh_idx,
                sa_idx=active_idx,
                bs=bs,
                q_head=q_head,
                s_active=s_active,
                s_prior=s_prior,
            )
            assert torch.all(seq_col[:min_pos] == 1)
            assert torch.all(seq_col[min_pos : s_prior - s_active] == 0)
            assert torch.all(seq_col[s_prior - s_active :] == 1)


# ---------------------------------------------------------------------------
# Torch SWA banded mask
# ---------------------------------------------------------------------------


def test_torch_impl_swa_basic():
    """start_pos=32, pos_id=96, s_prior=128 → window [32, 96) + active."""
    bs, q_head, s_active, s_prior = 1, 1, 1, 128
    pos_ids = torch.tensor([[96.0]], dtype=DTYPE)
    start_pos = torch.tensor([[32.0]], dtype=DTYPE)
    active_mask = _build_active_mask(s_active, bs, q_head)
    mask = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        start_pos=start_pos,
        active_mask=active_mask,
    )
    seq_col = _extract_sequential_mask(mask, 0, 0, 0, bs, q_head, s_active, s_prior)
    assert torch.all(seq_col[:32] == 0), "before window should be 0"
    assert torch.all(seq_col[32:96] == 1), "window should be 1"
    assert torch.all(seq_col[96 : s_prior - s_active] == 0), "after window should be 0"
    assert seq_col[s_prior - 1] == 1, "active position should be 1"


def test_torch_impl_swa_full_window():
    """Window covers entire prior → all unmasked."""
    bs, q_head, s_active, s_prior = 1, 1, 1, 128
    pos_ids = torch.tensor([[128.0]], dtype=DTYPE)
    start_pos = torch.tensor([[0.0]], dtype=DTYPE)
    active_mask = _build_active_mask(s_active, bs, q_head)
    mask = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        start_pos=start_pos,
        active_mask=active_mask,
    )
    assert torch.all(mask == 1)


def test_torch_impl_swa_empty_window():
    """start == end → nothing visible except active position."""
    bs, q_head, s_active, s_prior = 1, 1, 1, 128
    pos_ids = torch.tensor([[50.0]], dtype=DTYPE)
    start_pos = torch.tensor([[50.0]], dtype=DTYPE)
    active_mask = _build_active_mask(s_active, bs, q_head)
    mask = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        start_pos=start_pos,
        active_mask=active_mask,
    )
    seq_col = _extract_sequential_mask(mask, 0, 0, 0, bs, q_head, s_active, s_prior)
    assert torch.all(seq_col[: s_prior - s_active] == 0), "prior positions should be 0"
    assert seq_col[s_prior - 1] == 1, "active position should be 1"


def test_torch_impl_swa_wrap_around():
    """start > end → wrap-around: (iota >= start) OR (iota < end) + active."""
    bs, q_head, s_active, s_prior = 1, 1, 1, 128
    pos_ids = torch.tensor([[16.0]], dtype=DTYPE)
    start_pos = torch.tensor([[96.0]], dtype=DTYPE)
    active_mask = _build_active_mask(s_active, bs, q_head)
    mask = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        start_pos=start_pos,
        active_mask=active_mask,
    )
    seq_col = _extract_sequential_mask(mask, 0, 0, 0, bs, q_head, s_active, s_prior)
    assert torch.all(seq_col[:16] == 1), "iota < end should be 1"
    assert torch.all(seq_col[16:96] == 0), "gap should be 0"
    assert torch.all(seq_col[96 : s_prior - s_active] == 1), "iota >= start should be 1"
    assert seq_col[s_prior - 1] == 1, "active position should be 1"


def test_torch_impl_swa_multi_batch():
    """Different SWA windows per batch element."""
    bs, q_head, s_active, s_prior = 2, 1, 1, 256
    pos_ids = torch.tensor([[100.0, 60.0]], dtype=DTYPE)
    start_pos = torch.tensor([[40.0, 20.0]], dtype=DTYPE)
    active_mask = _build_active_mask(s_active, bs, q_head)
    mask = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        start_pos=start_pos,
        active_mask=active_mask,
    )
    # batch 0: [40, 100) + active
    seq0 = _extract_sequential_mask(mask, 0, 0, 0, bs, q_head, s_active, s_prior)
    assert torch.all(seq0[:40] == 0), "batch 0: before window should be 0"
    assert torch.all(seq0[40:100] == 1), "batch 0: window should be 1"
    assert torch.all(seq0[100 : s_prior - s_active] == 0), (
        "batch 0: after window should be 0"
    )
    assert seq0[s_prior - 1] == 1, "batch 0: active position should be 1"
    # batch 1: [20, 60) + active
    seq1 = _extract_sequential_mask(mask, 1, 0, 0, bs, q_head, s_active, s_prior)
    assert torch.all(seq1[:20] == 0), "batch 1: before window should be 0"
    assert torch.all(seq1[20:60] == 1), "batch 1: window should be 1"
    assert torch.all(seq1[60 : s_prior - s_active] == 0), (
        "batch 1: after window should be 0"
    )
    assert seq1[s_prior - 1] == 1, "batch 1: active position should be 1"


# ---------------------------------------------------------------------------
# Torch active_mask overlay
# ---------------------------------------------------------------------------


def test_torch_impl_active_mask_overlay():
    """Causal active_mask overwrites the active positions with the expected staircase."""
    bs, q_head, s_active, s_prior = 1, 1, 2, 256
    pos_ids = torch.tensor([[256.0, 256.0]], dtype=DTYPE)
    active_mask = _build_active_mask(s_active, bs, q_head)

    mask = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        active_mask=active_mask,
    )
    # Verify active positions carry the overlay
    bl = _get_resized_block_len(bs, q_head, s_active, s_prior)
    for k in range(s_active):
        lin_idx = _seq_pos_to_linear_idx(s_prior - s_active + k, bl)
        assert torch.equal(mask[lin_idx, :, :, :], active_mask[k, :, :, :])
    # Everything else is 1 (pos_id=256 > all iota values in s_prior=256)
    active_idxs = _active_linear_indices(s_active, s_prior, bs, q_head)
    for i in range(s_prior):
        if i not in active_idxs:
            assert torch.all(mask[i, :, :, :] == 1)


# ---------------------------------------------------------------------------
# gen_attention_decode_mask on Neuron (kernel vs. torch reference) — block KV
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bs,q_head,s_active,s_prior",
    [
        (1, 1, 1, 128),
        (1, 8, 1, 128),
        (1, 8, 1, 256),
        (1, 8, 1, 512),
        (1, 8, 1, 1024),
        (1, 8, 1, 4096),
        (1, 8, 1, 8192),
        (1, 8, 1, 16384),
        (1, 16, 1, 128),
        (1, 32, 1, 256),
    ],
)
def test_causal_mask_kernel(
    compiled_gen_attention_decode_mask, bs, q_head, s_active, s_prior, test_device
):
    """NKI kernel causal mask matches PyTorch reference"""
    pos_vals = torch.randint(0, s_prior, (bs * s_active,))
    pos_ids = pos_vals.unsqueeze(0).to(DTYPE)
    active_mask = _build_active_mask(s_active, bs, q_head)

    expected = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        active_mask=active_mask,
    )
    result = compiled_gen_attention_decode_mask(
        pos_ids=pos_ids.to(test_device),
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
    )
    result = result.to("cpu")

    assert_close(result, expected, rtol=RTOL)


@pytest.mark.parametrize(
    "bs,q_head,s_active,s_prior",
    [
        (2, 8, 1, 128),
        (4, 8, 1, 256),
        (8, 4, 1, 128),
        (16, 8, 1, 16384),
    ],
)
def test_causal_mask_kernel_multi_batch(
    compiled_gen_attention_decode_mask, bs, q_head, s_active, s_prior, test_device
):
    """NKI kernel causal mask with multiple batch elements"""
    pos_vals = torch.randint(0, s_prior, (bs * s_active,))
    pos_ids = pos_vals.unsqueeze(0).to(DTYPE)
    active_mask = _build_active_mask(s_active, bs, q_head)

    expected = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        active_mask=active_mask,
    )
    result = compiled_gen_attention_decode_mask(
        pos_ids=pos_ids.to(test_device),
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
    )
    result = result.to("cpu")

    assert_close(result, expected, rtol=RTOL)


@pytest.mark.parametrize(
    "bs,s_active,s_prior,block_len",
    [
        (1, 2, 16384, BLOCK_LEN),
        (1, 4, 16384, BLOCK_LEN),
        (1, 8, 16384, BLOCK_LEN),
        # Batch-sharded (bs*q_head*s_active > 128 with even bs) with s_active>1
        # and a small s_prior that forces the kernel to resize block_len.
        # Regression for _resize_block_len diverging from the kernel's
        # sprior_n_prgs choice, which shuffled active-token rows to the wrong
        # linear indices.
        (64, 4, 512, 128),
        (128, 4, 512, 128),
        (256, 5, 512, 128),
    ],
)
def test_causal_mask_kernel_multi_active(
    compiled_gen_attention_decode_mask, bs, s_active, s_prior, block_len, test_device
):
    """NKI kernel causal mask with multiple active tokens"""
    q_head = 8
    pos_vals = torch.sort(torch.randint(0, s_prior, (bs * s_active,))).values
    pos_ids = pos_vals.unsqueeze(0).to(DTYPE)
    active_mask = _build_active_mask(s_active, bs, q_head)

    expected = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=block_len,
        active_mask=active_mask,
    )
    result = compiled_gen_attention_decode_mask(
        pos_ids=pos_ids.to(test_device),
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=block_len,
    )
    result = result.to("cpu")

    assert_close(result, expected, rtol=RTOL)


@pytest.mark.parametrize(
    "bs,s_prior",
    [
        (1, 128),
        (1, 256),
        (1, 1024),
        (1, 2048),
        (1, 4096),
        (1, 8192),
        (1, 16384),
        (2, 128),
    ],
)
def test_swa_mask_kernel(compiled_gen_attention_decode_mask, bs, s_prior, test_device):
    """NKI kernel SWA banded mask matches PyTorch reference"""
    q_head, s_active = 8, 1
    window = s_prior // 4
    pos_vals = torch.randint(window, s_prior, (bs * s_active,))
    pos_ids = pos_vals.unsqueeze(0).to(DTYPE)
    start_pos = (pos_ids - window).clamp(min=0).to(DTYPE)
    active_mask = _build_active_mask(s_active, bs, q_head)

    expected = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        start_pos=start_pos,
        active_mask=active_mask,
    )
    result = compiled_gen_attention_decode_mask(
        pos_ids=pos_ids.to(test_device),
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        start_pos=start_pos.to(test_device),
    )
    result = result.to("cpu")

    assert_close(result, expected, rtol=RTOL)


@pytest.mark.parametrize("s_active", [2, 4, 8])
def test_swa_mask_nki_kernel_stale_positions(
    compiled_gen_attention_decode_mask, s_active, test_device
):
    """NKI mask kernel vs torch golden at s_prior=256 (Eagle3 E2E SWA config).

    Verifies the NKI kernel produces per-token SWA masks matching the torch
    fallback for s_active > 1. Both use per-token start bounds.
    """
    bs, q_head, s_prior = 1, 8, 256
    window = 128
    pos_start = window
    pos_vals = torch.arange(pos_start, pos_start + s_active, dtype=DTYPE)
    pos_ids = pos_vals.unsqueeze(0)
    start_pos = (pos_ids - window + 1).clamp(min=0)

    # Golden: torch impl (per-token start)
    active_mask = _build_active_mask(s_active, bs, q_head)
    golden = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        start_pos=start_pos,
        active_mask=active_mask,
    )

    # Compiled kernel (NKI on device, torch fallback on CPU)
    result = compiled_gen_attention_decode_mask(
        pos_ids=pos_ids.to(test_device),
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        start_pos=start_pos.to(test_device),
        block_len=BLOCK_LEN,
    ).to("cpu")

    assert_close(result, golden, rtol=0.0, name="nki_vs_golden")


@pytest.mark.parametrize(
    "bs,q_head,s_prior,s_active",
    [
        (1, 8, 128, 1),
        (1, 8, 256, 1),
        (1, 8, 1024, 3),
        (1, 8, 2048, 4),
        (1, 8, 4096, 1),
        (1, 8, 8192, 1),
        (1, 8, 16384, 3),
        (4, 8, 128, 1),
        (4, 8, 256, 1),
        (4, 8, 1024, 4),
        (4, 8, 2048, 2),
        (4, 8, 4096, 1),
        (4, 8, 8192, 1),
        (4, 8, 16384, 2),
    ],
)
def test_active_mask_kernel(
    compiled_gen_attention_decode_mask, bs, q_head, s_prior, s_active, test_device
):
    """NKI kernel with active_mask overlay matches PyTorch reference"""
    stride = max(s_prior // (bs + 1), s_active)
    all_pos = []
    for b in range(bs):
        end = s_prior - b * stride
        start = max(end - s_active, 0)
        batch_pos = torch.arange(start, start + s_active).to(DTYPE)
        all_pos.append(batch_pos)

    pos_ids = torch.cat(all_pos).unsqueeze(0)
    active_mask = _build_active_mask(s_active, bs, q_head)

    expected = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        active_mask=active_mask,
    )
    result = compiled_gen_attention_decode_mask(
        pos_ids=pos_ids.to(test_device),
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
    )
    result = result.to("cpu")

    assert_close(result, expected, rtol=RTOL)


def test_kernel_all_masked(compiled_gen_attention_decode_mask, test_device):
    """pos_id=0 → prior all masked; only active position is 1."""
    bs, q_head, s_active, s_prior = 1, 8, 1, 128
    pos_ids = torch.zeros(1, bs * s_active, dtype=DTYPE)
    active_mask = _build_active_mask(s_active, bs, q_head)

    expected = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        active_mask=active_mask,
    )
    result = compiled_gen_attention_decode_mask(
        pos_ids=pos_ids.to(test_device),
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
    )
    result = result.to("cpu")

    assert_close(result, expected, rtol=RTOL)

    # Verify semantics in sequential order
    for qh in range(q_head):
        seq_col = _extract_sequential_mask(
            result, 0, qh, 0, bs, q_head, s_active, s_prior
        )
        assert torch.all(seq_col[: s_prior - s_active] == 0), (
            f"qh {qh}: prior should be 0"
        )
        assert seq_col[s_prior - 1] == 1, f"qh {qh}: active position should be 1"


def test_kernel_all_unmasked(compiled_gen_attention_decode_mask, test_device):
    """pos_id >= s_prior for all queries → entire mask is one."""
    bs, q_head, s_active, s_prior = 1, 8, 1, 128
    pos_ids = torch.full((1, bs * s_active), float(s_prior + 10), dtype=DTYPE)
    active_mask = _build_active_mask(s_active, bs, q_head)

    expected = _torch_gen_attention_decode_mask_impl(
        pos_ids,
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        active_mask=active_mask,
    )
    result = compiled_gen_attention_decode_mask(
        pos_ids=pos_ids.to(test_device),
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
    )
    result = result.to("cpu")

    assert_close(result, expected, rtol=RTOL)
    assert torch.all(result == 1)


@pytest.mark.parametrize(
    "bs,q_head,s_prior",
    [
        (1, 8, 256),
        (1, 8, 2048),
        (4, 8, 256),
        (4, 8, 2048),
        (8, 8, 512),
        (8, 8, 4096),
    ],
)
def test_dcp_decode_mask_kernel_matches_torch(
    compiled_gen_attention_decode_mask,
    bs,
    q_head,
    s_prior,
    test_device,
    monkeypatch,
):
    """The DCP gen_mask_tkg_hbm path must equal its torch fallback."""
    cached = torch.tensor(
        [
            (b * (s_prior - 1)) // max(1, bs - 1) if bs > 1 else s_prior // 2
            for b in range(bs)
        ],
        dtype=torch.int64,
    )
    local_filled, dcp_active_mask = _dcp_local_filled_and_owner(
        cached_seq_len=cached,
        block_size=BLOCK_LEN,
        dcp_size=4,
        dcp_rank=1,
        interleave=BLOCK_LEN,
    )
    pos_ids = cached.to(DTYPE).view(1, bs)

    with monkeypatch.context() as patch:
        patch.setattr(
            "vllm_neuron.functional.attention.attention_decode_mask._can_use_kernel",
            lambda *_args, **_kwargs: False,
        )
        expected = gen_attention_decode_mask(
            pos_ids=pos_ids,
            bs=bs,
            q_head=q_head,
            s_active=1,
            s_prior=s_prior,
            block_len=BLOCK_LEN,
            local_filled_slots=local_filled,
            dcp_active_mask=dcp_active_mask,
        )
    result = compiled_gen_attention_decode_mask(
        pos_ids=pos_ids.to(test_device),
        bs=bs,
        q_head=q_head,
        s_active=1,
        s_prior=s_prior,
        block_len=BLOCK_LEN,
        local_filled_slots=local_filled.to(test_device),
        dcp_active_mask=dcp_active_mask.to(test_device),
    ).to("cpu")

    assert_close(result, expected, rtol=RTOL)


class TestDecodeMaskPerRequestCachedSeqLen:
    """DCP masks must use each request's physical fill and active-token owner.

    The oracle counts write-side KV positions independently of the read-side
    formula. A batch-max scalar cannot represent a heterogeneous decode batch.
    """

    # A homogeneous batch would not distinguish per-request and batch-max masks.
    PER_REQ_N = [120, 512, 900, 65, 1500, 333, 777, 40]
    BLOCK_SIZE = 32
    DCP_SIZE = 4
    # Static-FP8 hardcodes interleave = block_size (model_static_fp8.py forward
    # decode); block_len = block_size exercises the block-KV shuffle basis.
    INTERLEAVE = 32
    S_PRIOR = 2048
    Q_HEAD = 8
    S_ACTIVE = 1

    @staticmethod
    def _physical_fill_count(n, block_size, dcp_size, dcp_rank):
        """Count prior positions physically written to ``dcp_rank``."""
        vbs = block_size * dcp_size
        return sum(
            1
            for pos in range(int(n))
            if (pos % vbs) // block_size % dcp_size == dcp_rank
        )

    def _physical_owner(self, n, block_size, dcp_size):
        """Find the rank whose physical fill grows from position ``n``."""
        before = [
            self._physical_fill_count(n, block_size, dcp_size, r)
            for r in range(dcp_size)
        ]
        after = [
            self._physical_fill_count(n + 1, block_size, dcp_size, r)
            for r in range(dcp_size)
        ]
        gained = [r for r in range(dcp_size) if after[r] == before[r] + 1]
        assert len(gained) == 1, f"n={n}: exactly one rank must gain, got {gained}"
        return gained[0]

    def _gen_mask(self, local_filled_slots, dcp_active_mask):
        """Build a DCP decode mask from the supplied per-rank metadata."""
        pos_ids = torch.tensor(self.PER_REQ_N, dtype=torch.float32).view(
            1, len(self.PER_REQ_N)
        )
        return gen_attention_decode_mask(
            pos_ids=pos_ids,
            bs=len(self.PER_REQ_N),
            q_head=self.Q_HEAD,
            s_active=self.S_ACTIVE,
            s_prior=self.S_PRIOR,
            start_pos=None,
            block_len=self.BLOCK_SIZE,
            local_filled_slots=local_filled_slots,
            dcp_active_mask=dcp_active_mask,
        )

    def _per_request_lf_owner(self, cp_rank):
        """Return per-request fill and ownership for one DCP rank."""
        return _dcp_local_filled_and_owner(
            cached_seq_len=torch.tensor(self.PER_REQ_N, dtype=torch.int64),
            block_size=self.BLOCK_SIZE,
            dcp_size=self.DCP_SIZE,
            dcp_rank=cp_rank,
            interleave=self.INTERLEAVE,
        )

    def test_per_request_cached_seq_len_heterogeneous_batch(self):
        """Each mask row admits that request's physical prior and active slots."""
        for cp_rank in range(self.DCP_SIZE):
            lf, owner = self._per_request_lf_owner(cp_rank)
            mask = self._gen_mask(lf, owner)
            # Row b admits its owned prior slots (positions < local_filled[b]) plus
            # the single active token at seq slot s_prior-1 iff this rank owns it.
            for b, n in enumerate(self.PER_REQ_N):
                want_prior = self._physical_fill_count(
                    n, self.BLOCK_SIZE, self.DCP_SIZE, cp_rank
                )
                want = want_prior + int(owner[b].item())
                admitted = int(mask[:, b, 0, 0].sum().item())
                assert admitted == want, (
                    f"cp_rank={cp_rank} req={b} n={n}: mask admits {admitted} "
                    f"slots, per-request-correct is {want} "
                    f"(prior {want_prior} + active-owner {int(owner[b].item())}); "
                    f"a batch-max scalar would admit the longest line's count for all"
                )

    def test_batch_max_scalar_over_admits_stale_slots(self):
        """A batch-max scalar over-admits prior slots for shorter requests."""
        cp_rank = 1
        batch_max = torch.tensor([max(self.PER_REQ_N)], dtype=torch.int64)
        lf_max, owner_max = _dcp_local_filled_and_owner(
            cached_seq_len=batch_max,
            block_size=self.BLOCK_SIZE,
            dcp_size=self.DCP_SIZE,
            dcp_rank=cp_rank,
            interleave=self.INTERLEAVE,
        )
        mask = self._gen_mask(lf_max, owner_max)
        admitted = [
            int(mask[:, b, 0, 0].sum().item()) for b in range(len(self.PER_REQ_N))
        ]
        # Every row is identical (one scalar broadcast) — the root cause of the
        # length-dependent degradation.
        assert len(set(admitted)) == 1, (
            f"batch-max scalar should give one identical row for all requests, "
            f"got {admitted}"
        )
        # And it over-admits versus each shorter line's true physical fill.
        longest = max(self.PER_REQ_N)
        for b, n in enumerate(self.PER_REQ_N):
            if n == longest:
                continue
            true_prior = self._physical_fill_count(
                n, self.BLOCK_SIZE, self.DCP_SIZE, cp_rank
            )
            assert admitted[b] > true_prior, (
                f"req={b} n={n}: batch-max scalar admits {admitted[b]} but this "
                f"line physically owns only {true_prior} prior slots (stale KV)"
            )

    def test_dcp_active_mask_per_request_owner(self):
        """Each request admits its active token on exactly its physical owner."""
        for cp_rank in range(self.DCP_SIZE):
            lf, owner = self._per_request_lf_owner(cp_rank)
            mask = self._gen_mask(lf, owner)
            active_lin = self.S_PRIOR - self.S_ACTIVE  # active token seq slot
            for b, n in enumerate(self.PER_REQ_N):
                phys_owner = self._physical_owner(n, self.BLOCK_SIZE, self.DCP_SIZE)
                admits_active = bool(mask[active_lin, b, 0, 0].item())
                assert admits_active == (cp_rank == phys_owner), (
                    f"cp_rank={cp_rank} req={b} n={n}: admits_active="
                    f"{admits_active} but physical owner is rank {phys_owner}"
                )
            # The per-request owner mask is genuinely non-uniform across the batch
            # (the property the scalar path destroys) for at least one rank.
        owners_by_req = [
            self._physical_owner(n, self.BLOCK_SIZE, self.DCP_SIZE)
            for n in self.PER_REQ_N
        ]
        assert len(set(owners_by_req)) > 1, (
            "test batch must span >1 owner rank to exercise per-request gating; "
            f"got {owners_by_req}"
        )

    def test_bs1_unaffected(self):
        """A length-one vector and scalar threshold are identical at bs=1."""
        cp_rank = 1
        n = 900  # a single representative request
        lf, owner = _dcp_local_filled_and_owner(
            cached_seq_len=torch.tensor([n], dtype=torch.int64),
            block_size=self.BLOCK_SIZE,
            dcp_size=self.DCP_SIZE,
            dcp_rank=cp_rank,
            interleave=self.INTERLEAVE,
        )
        pos_ids = torch.tensor([n], dtype=torch.float32).view(1, 1)
        kwargs = dict(
            pos_ids=pos_ids,
            bs=1,
            q_head=self.Q_HEAD,
            s_active=self.S_ACTIVE,
            s_prior=self.S_PRIOR,
            start_pos=None,
            block_len=self.BLOCK_SIZE,
        )
        mask_vec = gen_attention_decode_mask(
            local_filled_slots=lf, dcp_active_mask=owner, **kwargs
        )
        # A 0-dim scalar threshold is the pre-fix single-request input; at bs=1 it
        # must produce the identical mask as the length-1 vector.
        mask_scalar = gen_attention_decode_mask(
            local_filled_slots=lf.reshape(()),
            dcp_active_mask=owner.reshape(()),
            **kwargs,
        )
        assert mask_vec.shape == (self.S_PRIOR, 1, self.Q_HEAD, self.S_ACTIVE)
        assert torch.equal(mask_vec, mask_scalar), (
            "bs=1: per-request [1] threshold must equal the scalar threshold "
            "(fix is inert for single-request decode)"
        )
        # And the single row admits exactly its own physical fill (+ active owner).
        want = self._physical_fill_count(
            n, self.BLOCK_SIZE, self.DCP_SIZE, cp_rank
        ) + int(owner.item())
        assert int(mask_vec[:, 0, 0, 0].sum().item()) == want


class TestDecodeMaskShuffleOrder:
    """DCP prior masks must follow block-KV's shuffled physical layout.

    The oracle maps sequential positions to linear slots independently of the
    production read-side iota.
    """

    BLOCK_SIZE = 32
    Q_HEAD = 8
    S_ACTIVE = 1
    # s_prior=512 with these dims resizes to a block_len that is NOT identity
    # (block_len>1), so linear order and sequential order genuinely diverge —
    # the regime where flat and shuffle disagree. bs=8 keeps the resize path the
    # same as the production decode bucket.
    BS = 8
    S_PRIOR = 512

    def _resized_block_len(self):
        return _resize_block_len(
            self.BLOCK_SIZE, self.BS, self.Q_HEAD, self.S_ACTIVE, self.S_PRIOR
        )

    @staticmethod
    def _linear_of_seq_pos(p, block_len):
        """Map a sequential position to its linear block-KV HBM slot."""
        fold_idx = p // (P_MAX * block_len)
        within = p % (P_MAX * block_len)
        partition = within // block_len
        blk_off = within % block_len
        tile_idx = fold_idx * block_len + blk_off
        return tile_idx * P_MAX + partition

    def _admitted_linear_slots(self, local_filled):
        """Return admitted linear prior slots with the active token disabled."""
        lf = torch.full((self.BS,), local_filled, dtype=torch.int64)
        # dcp_active_mask=0 everywhere isolates the PRIOR mask (drop the active
        # token) so the test targets only the shuffle-order gating.
        owner = torch.zeros(self.BS, dtype=torch.int64)
        pos_ids = torch.zeros(1, self.BS * self.S_ACTIVE, dtype=torch.float32)
        mask = gen_attention_decode_mask(
            pos_ids=pos_ids,
            bs=self.BS,
            q_head=self.Q_HEAD,
            s_active=self.S_ACTIVE,
            s_prior=self.S_PRIOR,
            start_pos=None,
            block_len=self.BLOCK_SIZE,
            local_filled_slots=lf,
            dcp_active_mask=owner,
        )
        col = mask[:, 0, 0, 0]
        return {i for i in range(self.S_PRIOR) if bool(col[i].item())}

    def test_prior_mask_gates_shuffled_slots_not_linear(self):
        """Admit physical slots for sequential positions, not flat indices."""
        bl = self._resized_block_len()
        for local_filled in (100, 200, 333):
            admitted = self._admitted_linear_slots(local_filled)
            want_shuffle = {self._linear_of_seq_pos(p, bl) for p in range(local_filled)}
            want_flat = set(range(local_filled))
            assert len(admitted) == local_filled
            assert admitted == want_shuffle, (
                f"local_filled={local_filled}: mask admits {len(admitted)} slots "
                f"that must be the physical locations of sequential positions "
                f"[0,{local_filled}); got a mismatch of "
                f"{len(admitted ^ want_shuffle)} slots vs the shuffle oracle"
            )
            # The bug and the fix genuinely differ at this geometry (else the test
            # proves nothing): the flat set is NOT the correct shuffled set.
            assert want_shuffle != want_flat, (
                f"local_filled={local_filled}: shuffle and flat sets coincide — "
                "geometry is not exercising the bug"
            )


# ---------------------------------------------------------------------------
# kv_heads: the mask follows the decode kernel's folded GQA geometry
# ---------------------------------------------------------------------------
#
# At kv_heads > 1 the decode kernel folds the KV heads into the batch, so it
# resizes block_len for (bs * kv_heads, q_head // kv_heads). The mask generator
# and the torch fallback must use the same geometry.


def _gen_mask(pos, bs, q_head, s_prior, block_len, kv_heads=1):
    return _torch_gen_attention_decode_mask_impl(
        pos_ids=pos.to(torch.float32).reshape(1, -1),
        bs=bs,
        q_head=q_head,
        s_active=1,
        s_prior=s_prior,
        block_len=block_len,
        active_mask=_build_active_mask(1, bs, q_head),
        kv_heads=kv_heads,
    )


# Odd bs at s_prior <= lnc * P_MAX: unfolded shards s_prior, folded shards
# batch. Even bs or a long context: both geometries shard the same way.
_KV_FOLD_CASES = [
    (1, 16, 2, 256, True),
    (3, 16, 2, 256, True),
    (1, 16, 4, 256, True),
    (2, 16, 2, 256, False),
    (4, 16, 2, 256, False),
    (1, 16, 2, 1024, False),
]


def test_resize_block_len_folds_kv_heads(monkeypatch):
    monkeypatch.setattr(mask_mod, "get_logical_nc_config", lambda: 2)
    kwargs = dict(block_len=32, s_active=1, s_prior=256)
    assert _resize_block_len(bs=1, q_head=16, **kwargs) == 1  # s_prior sharded
    assert _resize_block_len(bs=1, q_head=16, kv_heads=2, **kwargs) == 2  # batch
    assert _resize_block_len(bs=1, q_head=16, kv_heads=2, **kwargs) == (
        _resize_block_len(bs=2, q_head=8, **kwargs)
    )


@pytest.mark.parametrize(
    "bs, q_head, kv_heads, s_prior, layouts_differ", _KV_FOLD_CASES
)
def test_gen_mask_kv_heads_matches_folded_generation(
    monkeypatch, bs, q_head, kv_heads, s_prior, layouts_differ
):
    """A kv_heads mask equals a mask generated directly for the folded geometry."""
    monkeypatch.setattr(mask_mod, "get_logical_nc_config", lambda: 2)
    block_len = 32
    pos = torch.tensor([(s_prior // 2 + 37 * b) % (s_prior - 1) for b in range(bs)])
    qpg = q_head // kv_heads
    folded_ref = _gen_mask(
        pos.repeat_interleave(kv_heads), bs * kv_heads, qpg, s_prior, block_len
    ).reshape(s_prior, bs, q_head, 1)

    unfolded = _gen_mask(pos, bs, q_head, s_prior, block_len)
    assert torch.equal(unfolded, folded_ref) is not layouts_differ, (
        "geometry does not exercise the intended case"
    )
    got = _gen_mask(pos, bs, q_head, s_prior, block_len, kv_heads=kv_heads)
    assert torch.equal(got, folded_ref)


def test_gen_mask_via_kernel_runs_the_folded_geometry(monkeypatch):
    """The NKI mask kernel gets the folded batch, heads and positions."""
    monkeypatch.setattr(mask_mod, "get_logical_nc_config", lambda: 2)
    seen = {}

    def fake_mask_kernel(
        pos_ids, *, bs, q_head, s_active, s_prior, start_pos_hbm, block_len, active_mask
    ):
        seen.update(bs=bs, q_head=q_head, pos=pos_ids.reshape(-1).tolist())
        return _torch_gen_attention_decode_mask_impl(
            pos_ids,
            bs,
            q_head,
            s_active,
            s_prior,
            start_pos_hbm,
            block_len,
            active_mask,
        )

    monkeypatch.setattr(
        mask_mod,
        "wrap_nki",
        lambda _k: type("W", (), {"__getitem__": lambda s, g: fake_mask_kernel})(),
    )
    bs, q_head, kv_heads, s_prior, block_len = 3, 16, 2, 256, 32
    pos = torch.tensor([100.0, 37.0, 200.0])
    got = mask_mod._gen_mask_via_kernel(
        pos.reshape(1, -1),
        bs,
        q_head,
        1,
        s_prior,
        None,
        block_len,
        _build_active_mask(1, bs, q_head),
        kv_heads=kv_heads,
    )

    assert seen == {
        "bs": 6,
        "q_head": 8,
        "pos": [100.0, 100.0, 37.0, 37.0, 200.0, 200.0],
    }
    assert torch.equal(
        got, _gen_mask(pos, bs, q_head, s_prior, block_len, kv_heads=kv_heads)
    )


def test_torch_fallback_reads_kv_heads_mask(monkeypatch):
    """The torch fallback decodes a kv_heads mask with the same folded geometry.

    At LNC 1 both geometries shard the same way, so the LNC-1 output is the
    reference for the LNC-2 output, whose layout depends on the fold.
    """
    from vllm_neuron.functional.attention.attention_decode import (
        _torch_attention_decode_impl,
    )

    torch.manual_seed(0)
    B, q_heads, kv_heads, d_head, H, s_prior, block_len = 1, 16, 2, 64, 256, 256, 32
    X = torch.randn(B, 1, H, dtype=torch.bfloat16)
    W_qkv = torch.randn(H, d_head * (q_heads + 2 * kv_heads), dtype=torch.bfloat16)
    K = torch.randn(
        s_prior // block_len, kv_heads, block_len, d_head, dtype=torch.bfloat16
    )
    V = torch.randn_like(K)
    table = torch.arange(s_prior // block_len, dtype=torch.int32).view(1, -1)
    pos = torch.tensor([100])

    def run(lnc):
        monkeypatch.setattr(mask_mod, "get_logical_nc_config", lambda: lnc)
        mask = _gen_mask(pos, B, q_heads, s_prior, block_len, kv_heads=kv_heads)
        return _torch_attention_decode_impl(
            X=X,
            W_qkv=W_qkv,
            K_cache=K,
            V_cache=V,
            active_blocks_table=table,
            attention_mask=mask,
        )[0]

    assert torch.equal(run(2), run(1))


def test_qk_swap_decision_receives_kv_heads(monkeypatch):
    """The swap layout must be decided with the kernel's real kv_heads."""
    seen = {}

    def fake_is_qk_swapped(**kwargs):
        seen.update(kwargs)
        return False

    monkeypatch.setattr(mask_mod, "_nki_is_qk_swapped", fake_is_qk_swapped)
    monkeypatch.setattr(
        mask_mod, "_QK_SWAP_PARAMS", frozenset({"bs", "q_head", "kv_heads"})
    )
    mask = torch.zeros(1024, 1, 16, 1)
    mask_mod.maybe_transpose_mask_for_qk_swap(mask, d_head=64, kv_heads=2)
    assert seen == {"bs": 1, "q_head": 16, "kv_heads": 2}


def test_use_kernel_false_never_calls_the_kernel(monkeypatch):
    """use_kernel=False builds the mask with torch even where the kernel could run.

    The DFlash draft relies on this: at LNC=2 the kernel-built block mask in the
    full draft graph lowers draft acceptance at 2-8 requests per step.
    """
    bs, s_active, s_prior, q_head = 2, 4, 2 * P_MAX, 2
    pos_ids = torch.arange(bs * s_active, dtype=torch.float32).reshape(1, -1) + 5
    kwargs = {
        "bs": bs,
        "q_head": q_head,
        "s_active": s_active,
        "s_prior": s_prior,
        "block_len": s_active,
        "is_causal": False,
    }
    reference = gen_attention_decode_mask(pos_ids, **kwargs)

    def _fail(*args, **kwargs):
        raise AssertionError("gen_mask_tkg_hbm kernel must not be called")

    monkeypatch.setattr(mask_mod, "_can_use_kernel", lambda *a, **k: True)
    monkeypatch.setattr(mask_mod, "_gen_mask_via_kernel", _fail)
    mask = gen_attention_decode_mask(pos_ids, use_kernel=False, **kwargs)
    assert torch.equal(mask, reference)
