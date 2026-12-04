# SPDX-License-Identifier: Apache-2.0
"""Raw attention_tkg kernel wrapper for pre-processed Q/K/V inputs.

This module provides a direct path to the attention_tkg NKI kernel that
bypasses the attention_block_tkg mega-kernel (which fuses QKV projection).
Used for models that need custom pre-processing (e.g., Gemma4 V-norm) or
where the mega-kernel's identity-trick causes HBM overflow due to the
unnecessary matmul buffer allocation.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import torch
from torch import Tensor

# ToT migration: use the nkilib core attention_tkg kernel (+ its utils/allocator)
# instead of the pre-branch vendored copy under vllm_neuron.nki.kernels. The core
# kernel is the upstream of that vendored fork; the only functional delta is that
# it has NO `lse_out` param (the vendored copy added one for the split-KV /
# flash-decoding combine, which the balanced config rejected — so that path is
# dropped here). is_batch_sharded is no longer needed once lse_out is gone.
import os as _os

from vllm_neuron.model.gemma4.nkilib_attention_tkg_gk import (
    attention_tkg as _attention_tkg_vendored,
)

_BHSD = _os.environ.get("NKILIB_ATTN_TKG_BHSD", "0") == "1"
# Smallest d_head that takes the BHSD store (256: all Gemma4 layers, measured +2.1-2.3 % RTFx;
# 512: global layers only, +0.5-0.9 %).
_BHSD_MIN_D = int(_os.environ.get("NKILIB_ATTN_TKG_BHSD_MIN_D", "256"))

if _os.environ.get("NKILIB_ATTN_TKG_GROUP_KTP", "0") == "1":
    # Task 037 A: vendored attention_tkg with batched K-transpose PSUM eviction.
    attention_tkg = _attention_tkg_vendored
else:
    from nkilib.core.attention.attention_tkg import attention_tkg
from nkilib.core.attention.attention_tkg_utils import (
    AttnTKGConfig,
)
from nkilib.core.utils.allocator import SbufManager

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel


@nki.jit
def _attention_tkg_raw_kernel(
    # Q/K in tiled SBUF layout: [p_max, n_d_tiles * free]
    q_hbm: nl.ndarray,
    k_active_hbm: nl.ndarray,
    v_active_hbm: nl.ndarray,
    k_cache: nl.ndarray,
    v_cache: nl.ndarray,
    attention_mask: nl.ndarray,
    active_blocks_table: nl.ndarray,
    rope_pos_ids: nl.ndarray,
    start_pos_ids: nl.ndarray = None,  # [B, s_active] float32 or None (SWA lower bound)
    # Config scalars
    bs: int = 1,
    q_head: int = 4,
    s_active: int = 1,
    s_prior: int = 1024,
    d_head: int = 512,
    block_len: int = 128,
    softmax_scale: float = 1.0,
    use_pos_id: int = 0,
    v_dma_cap: int = 0,
    fp8_packed: int = 0,
    max_context_len: nl.ndarray = None,
):
    """NKI wrapper that loads pre-transposed Q/K into SBUF and calls attention_tkg.

    The kernel internally uses d_head=128 (p_max) with tiling in the free dimension:
        Q in SBUF: [p_max, n_d_tiles * q_free] where q_free = bs * q_head * s_active
        K in SBUF: [p_max, n_d_tiles * k_free] where k_free = bs * s_active

    Input layouts (HBM):
        q_hbm: [d_head, q_free] where q_free = bs * q_head * s_active
        k_active_hbm: [d_head, k_free] where k_free = bs * s_active
        v_active_hbm: [B, 1, s_active, d_head]
        k_cache: [num_blocks, block_len, d_head] (fp8_packed: same bytes, read as
            [num_blocks, block_len // 2, d_head, 2])
        v_cache: [num_blocks, block_len, d_head]
        attention_mask: [s_prior, B, q_head, s_active]
        active_blocks_table: [B, num_blocks] int32
        rope_pos_ids: [B, s_active] float32
        start_pos_ids: [B, s_active] float32 or None — per-query sliding-window
            START position (inclusive, frame-local). Enables the in-kernel SWA
            lower bound; None gives a causal-only prior mask (full context).

    Returns:
        out: [B, q_head, d_head, s_active] in shared_hbm
    """
    # A pooled cache may arrive in another layer's [rows, block, dim] layout
    # (same bytes per block); reinterpret it as [num_blocks, block_len, d_head].
    if tuple(k_cache.shape[1:]) != (block_len, d_head):
        n_blocks = k_cache.shape[0] * k_cache.shape[1] * k_cache.shape[2] // (
            block_len * d_head
        )
        k_cache = k_cache.reshape((n_blocks, block_len, d_head))
        v_cache = v_cache.reshape((n_blocks, block_len, d_head))
    if fp8_packed:
        # Task 037 B: packed FP8 K, [blocks, block_len // 2, d_head, 2] (same bytes).
        k_cache = k_cache.reshape((k_cache.shape[0], block_len // 2, d_head, 2))

    sbm = SbufManager(
        sb_lower_bound=0,
        sb_upper_bound=nl.tile_size.total_available_sbuf_size,
        use_auto_alloc=True,
    )
    sbm.open_scope(name="attn-tkg-raw-scope")

    p_max = 128
    q_free = bs * q_head * s_active
    k_free = bs * s_active
    n_d_tiles = d_head // p_max

    # DMA Q into SBUF using per-d_tile copies (matches kernel test pattern)
    q_sb = sbm.alloc_stack(
        (p_max, n_d_tiles * q_free), dtype=q_hbm.dtype, buffer=nl.sbuf
    )
    for i_d in range(n_d_tiles):
        d_start = i_d * p_max
        nisa.dma_copy(
            q_sb[:, i_d * q_free : (i_d + 1) * q_free],
            q_hbm[d_start : d_start + p_max, :],
        )

    # DMA K into SBUF using per-d_tile copies
    k_sb = sbm.alloc_stack(
        (p_max, n_d_tiles * k_free), dtype=k_active_hbm.dtype, buffer=nl.sbuf
    )
    for i_d in range(n_d_tiles):
        d_start = i_d * p_max
        nisa.dma_copy(
            k_sb[:, i_d * k_free : (i_d + 1) * k_free],
            k_active_hbm[d_start : d_start + p_max, :],
        )

    # Allocate output in HBM (returned as kernel output, not input mutation)
    # Task 057 (NKILIB_ATTN_TKG_BHSD=1, verify s_active > 1, d_head 512): the vendored kernel
    # stores [B, H, S, d] rows (d contiguous) instead of the 2-byte-strided
    # [B, H, d, S] store; the torch wrapper returns a [B, H, d, S] view.
    bhsd = _BHSD and s_active > 1 and d_head >= _BHSD_MIN_D
    out_hbm = nl.ndarray(
        (bs, q_head, s_active, d_head) if bhsd else (bs, q_head, d_head, s_active),
        dtype=q_hbm.dtype,
        buffer=nl.shared_hbm,
    )

    # Trace-time: keep the batched V-prior DMA under 64 KB (see
    # clamp_nkilib_v_dma_batch_cap). v_dma_cap is a kernel argument, so it is
    # part of the NKI compile-cache key.
    clamp_nkilib_v_dma_batch_cap(v_dma_cap)

    cfg = AttnTKGConfig(
        bs=bs,
        q_head=q_head,
        s_active=s_active,
        curr_sprior=s_prior,
        full_sprior=s_prior,
        d_head=d_head,
        block_len=block_len,
        tp_k_prior=True,
        strided_mm1=False,
        use_pos_id=bool(use_pos_id),
        fuse_rope=False,
        use_gpsimd_sb2sb=True,
        qk_in_sb=True,
        k_out_in_sb=False,
        out_in_sb=False,
        enable_fa_s_prior_tiling=True,
        fp8_packed=bool(fp8_packed),
    )

    # fp8_packed with d_head > 128 exists only in the vendored copy (Task 037 B).
    _attn = _attention_tkg_vendored if (fp8_packed or bhsd) else attention_tkg
    _attn(
        q=q_sb,
        k_active=k_sb,
        v_active=v_active_hbm,
        k_prior=k_cache,
        v_prior=v_cache,
        mask=attention_mask,
        out=out_hbm,
        cfg=cfg,
        sbm=sbm,
        active_blocks_table=active_blocks_table,
        rope_pos_ids=rope_pos_ids if use_pos_id else None,
        start_pos_ids=start_pos_ids,
        max_context_len=max_context_len,
    )

    sbm.close_scope()

    return out_hbm


def attention_tkg_raw(
    q: Tensor,
    k_active: Tensor,
    v_active: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    attention_mask: Tensor,
    active_blocks_table: Tensor,
    bs: int,
    q_head: int,
    s_active: int,
    s_prior: int,
    d_head: int,
    block_len: int,
    softmax_scale: float,
    positions: Tensor = None,
    start_pos: Tensor = None,
    fp8_packed: bool = False,
    max_context_len: Tensor = None,
) -> Tensor:
    """Call the raw attention_tkg kernel on pre-processed Q/K/V tensors.

    Args:
        q: [q_head, B*s_active, d_head] - query after RoPE
        k_active: [1, B*s_active, d_head] - key for current tokens after RoPE
        v_active: [1, B*s_active, d_head] - value for current tokens (normed)
        k_cache: [num_blocks, block_len, d_head] - block KV cache (3D, squeezed)
        v_cache: [num_blocks, block_len, d_head] - block KV cache (3D, squeezed)
        attention_mask: [s_prior, B, q_head, s_active]
        active_blocks_table: [B, num_blocks] int32
        bs, q_head, s_active, s_prior, d_head, block_len: shape params
        softmax_scale: attention softmax scale factor
        positions: [B*s_active] int64 - token positions (enables use_pos_id mode).
            NOTE: in use_pos_id mode the kernel generates the prior mask in-kernel
            from these positions, so they must be expressed in the SAME coordinate
            frame as the (possibly SWA-trimmed) KV cache passed via
            ``active_blocks_table`` — i.e. frame-local, not absolute. The caller is
            responsible for subtracting any ``swa_kv_pos_offset`` before calling.
        start_pos: [B*s_active] - per-query sliding-window START position
            (inclusive, frame-local), enabling the in-kernel SWA lower bound. The
            kernel synthesizes the prior mask as ``iota < rope_pos_ids AND iota >=
            start_pos_ids`` in SBUF. When None, that mask is causal-only (full
            context), so the SWA lower bound is silently dropped and the layer
            attends the whole causal prefix. Required for SWA layers at long
            context (context > sliding_window). Global (full-context) layers
            pass None.

    Returns:
        output: [B, q_head, d_head, s_active]

    NOTE: The split-KV / flash-decoding LSE-export path (return_lse) was dropped
    in the ToT migration — the nkilib core attention_tkg kernel has no lse_out
    param, and the balanced Gemma4 config rejected split-KV. Re-add via nkilib if
    flash-decoding is ever revived.
    """
    # Scale Q
    q_scaled = q * softmax_scale

    p_max = 128
    q_free = bs * q_head * s_active
    k_free = bs * s_active

    # Transpose Q to kernel's HBM input layout: [d_head, q_free]
    # Original Q: [q_head, B*s_active, d_head]
    # Kernel expects indexing: [d, b * H * s_active + h * s_active + s]
    q_reshaped = q_scaled.reshape(q_head, bs, s_active, d_head)
    q_reshaped = q_reshaped.permute(1, 0, 2, 3)  # [B, H, S, d]
    q_flat = q_reshaped.reshape(q_free, d_head)  # [q_free, d_head]
    q_kernel = q_flat.t().contiguous()  # [d_head, q_free]

    # Transpose K to kernel's HBM input layout: [d_head, k_free]
    # Original K_active: [1, B*s_active, d_head]
    k_flat = k_active.squeeze(0)  # [k_free, d_head]
    k_kernel = k_flat.t().contiguous()  # [d_head, k_free]

    # V_active: [1, B*s_active, d_head] -> [B, 1, s_active, d_head]
    v_kernel = v_active.squeeze(0).reshape(bs, s_active, d_head).unsqueeze(1)

    use_pos_id = positions is not None

    if can_run_kernel(q):
        if use_pos_id:
            rope_pos_ids = positions.reshape(bs, s_active).to(torch.float32)
            # Kernel synthesizes the prior mask in SBUF from rope_pos_ids and
            # ignores the pre-generated full-shape mask. Callers on the
            # use_pos_id fast path may pass attention_mask=None; pick a
            # dtype from q for the local all-ones active scaffold.
            _dtype = attention_mask.dtype if attention_mask is not None else q.dtype
            #
            # Active-block mask: causal over the active tokens. The prior mask that
            # nkilib builds in-kernel (gen_mask_tkg.py) ends at the per-BATCH base
            # position pos_ids[b, 0], so it never admits the active tokens; the
            # active block alone decides which of them each verify query sees.
            # (An earlier all-ones form measured a higher acceptance length only
            # because it leaked the futures j+1..S-1 to query j.)
            # Mask is indexed [KEY, B, q_head, QUERY]; triu(ones)[key, query] == 1 iff
            # query >= key, so verify query j sees active keys 0..j and NOT its own
            # futures j+1..K. All-ones admitted those futures, which breaks the greedy
            # spec-decode invariant at s_active = K+1. It is a NO-OP at s_active = 1,
            # which is why it survived every MTP-off test and every acceptance A/B.
            active_mask = (
                torch.triu(
                    torch.ones(s_active, s_active, dtype=_dtype, device=q.device)
                )
                .reshape(s_active, 1, 1, s_active)
                .expand(s_active, bs, q_head, s_active)
                .contiguous()
            )
            # Per-query SWA window start (frame-local), enabling the in-kernel
            # sliding-window lower bound. None for global (full-context) layers.
            start_pos_ids = (
                start_pos.reshape(bs, s_active).to(torch.float32)
                if start_pos is not None
                else None
            )
        else:
            rope_pos_ids = torch.zeros(
                (bs, s_active), dtype=torch.float32, device=q.device
            )
            active_mask = attention_mask
            start_pos_ids = None

        # SWA lower bound: only meaningful on the use_pos_id path (kernel
        # synthesizes its prior mask from rope_pos_ids + start_pos_ids in
        # SBUF). On the pre-generated-mask path (use_pos_id=False), SWA is
        # already baked into ``attention_mask``, so start_pos_ids is None.
        start_pos_ids = (
            start_pos.reshape(bs, s_active).to(torch.float32)
            if (start_pos is not None and use_pos_id)
            else None
        )

        # Launch on the platform's logical-core grid. The kernel derives its own
        # batch / s_prior sharding from nl.num_programs(); when neither applies
        # (bs=1 with a short prior) both programs compute the full result. A grid
        # of 1 inside an LNC=2 graph is rejected by neuronx-cc 2.0.40x
        # (NCC_EVRF066), which broke every seq<=512 bs=1 logit test in CI.
        lnc = get_logical_nc_config()

        wrapped = wrap_nki(_attention_tkg_raw_kernel)
        result = wrapped[lnc](
            q_hbm=q_kernel,
            k_active_hbm=k_kernel,
            v_active_hbm=v_kernel,
            k_cache=k_cache,
            v_cache=v_cache,
            attention_mask=active_mask,
            active_blocks_table=active_blocks_table,
            rope_pos_ids=rope_pos_ids,
            start_pos_ids=start_pos_ids,
            bs=bs,
            q_head=q_head,
            s_active=s_active,
            s_prior=s_prior,
            d_head=d_head,
            block_len=block_len,
            softmax_scale=1.0,
            use_pos_id=1 if use_pos_id else 0,
            v_dma_cap=gemma4_v_dma_cap(),
            fp8_packed=1 if fp8_packed else 0,
            # Task 062: dynamic FA early-exit (nki 0.8). Skips KV tiles past the
            # real max context across the batch. Needs use_pos_id (append mask).
            max_context_len=max_context_len if use_pos_id else None,
        )
        out = result.transpose(-1, -2) if (_BHSD and s_active > 1 and d_head >= _BHSD_MIN_D) else result
    else:
        # CPU/fallback: standard attention computation
        num_blocks = active_blocks_table.shape[1]
        k_gathered = []
        v_gathered = []
        for b in range(bs):
            blocks = active_blocks_table[b]
            valid = blocks >= 0
            k_blocks = k_cache[blocks[valid]]
            if fp8_packed:
                k_blocks = (
                    k_blocks.reshape(-1, block_len // 2, d_head, 2)
                    .transpose(-1, -2)
                    .reshape(-1, block_len, d_head)
                )
            v_blocks = v_cache[blocks[valid]]
            k_seq = k_blocks.reshape(-1, d_head)
            v_seq = v_blocks.reshape(-1, d_head)
            pad_len = s_prior - k_seq.shape[0]
            if pad_len > 0:
                k_seq = torch.nn.functional.pad(k_seq, (0, 0, 0, pad_len))
                v_seq = torch.nn.functional.pad(v_seq, (0, 0, 0, pad_len))
            k_gathered.append(k_seq[:s_prior])
            v_gathered.append(v_seq[:s_prior])

        k_full = torch.stack(k_gathered)
        v_full = torch.stack(v_gathered)

        q_4d = q_scaled.reshape(q_head, bs, s_active, d_head).permute(1, 0, 2, 3)
        k_4d = k_full.unsqueeze(1)
        v_4d = v_full.unsqueeze(1)

        scores = torch.matmul(q_4d, k_4d.transpose(-2, -1))

        # attention_mask may be None (use_pos_id fast path). Reconstruct the
        # causal + SWA mask locally: ``iota < pos_ids AND (start_pos is None
        # OR iota >= start_pos)``. On global layers start_pos is None.
        if attention_mask is None:
            iota = torch.arange(s_prior, device=q.device, dtype=torch.float32)
            pos_ids_bs = positions.reshape(bs, s_active).to(torch.float32)
            causal = iota.view(1, 1, s_prior, 1) < pos_ids_bs.view(bs, 1, 1, s_active)
            if start_pos is not None:
                sp = start_pos.reshape(bs, s_active).to(torch.float32)
                causal = causal & (
                    iota.view(1, 1, s_prior, 1) >= sp.view(bs, 1, 1, s_active)
                )
            causal = causal.expand(bs, q_head, s_prior, s_active).float()
            scores = scores.masked_fill(causal == 0, float("-inf"))
        else:
            mask_perm = attention_mask.permute(1, 2, 3, 0)
            scores = scores.masked_fill(mask_perm == 0, float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = attn_weights.to(v_full.dtype)

        attn_output = torch.matmul(attn_weights, v_4d)

        out = attn_output.permute(0, 1, 3, 2).contiguous()

    return out


# nkilib attention_tkg batches the V-prior DMA of block KV up to a fixed token
# count (V_CAP = 128 or 160 tokens). One batched DMA element is then
# V_CAP * d_head * dtype_bytes, which is 128-160 KB for bf16 at d_head 512 and
# fails the compile with "[NCC_IBVF083] vector DGE elem_size (innermost dim)
# exceeds the 64KB descriptor limit" for every decode bucket with bs >= 2.
# (Gemma4-31B serves an FP8 KV cache, which halves the element.) The K-prior
# load already uses a 32-token cap on trn2. Clamp the V caps to
# VLLM_NEURON_GEMMA4_V_DMA_CAP tokens (default 32: 32 KB at d_head 512 bf16).
_V_DMA_CAP_MIN_ORIGINAL = 128
_V_DMA_CAP_PATCHED = False


def gemma4_v_dma_cap() -> int:
    """The V-prior DMA cap in tokens that the Gemma4 decode kernels pass on."""
    from vllm_neuron import envs

    return int(envs.VLLM_NEURON_GEMMA4_V_DMA_CAP)


def clamp_nkilib_v_dma_batch_cap(cap_tokens: int) -> None:
    """Clamp the V-load DMA batch cap of the nkilib attention_tkg kernels.

    The clamp applies to the calls whose cap is at least 128 tokens, which are
    the V-prior loads; the K-load caps (32 or 64) do not change. It patches the
    nkilib module function once per process. The Gemma4 decode kernels call it
    at trace time, so the patch is in place in whichever process traces them,
    and only a process that traces a Gemma4 kernel gets it.
    """
    global _V_DMA_CAP_PATCHED
    if _V_DMA_CAP_PATCHED or cap_tokens <= 0:
        return
    import importlib

    for mod_name in (
        "nkilib.core.attention.attention_tkg",
        "nkilib.models.gemma4.attention.attention_tkg",
    ):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        orig = getattr(mod, "_compute_dma_batch_params", None)
        if orig is None or getattr(orig, "_gemma4_v_cap", None) is not None:
            continue

        def _clamped(*args, _orig=orig, **kwargs):
            if kwargs.get("cap", 0) >= _V_DMA_CAP_MIN_ORIGINAL:
                kwargs["cap"] = min(kwargs["cap"], cap_tokens)
            return _orig(*args, **kwargs)

        _clamped._gemma4_v_cap = cap_tokens
        mod._compute_dma_batch_params = _clamped
    _V_DMA_CAP_PATCHED = True
