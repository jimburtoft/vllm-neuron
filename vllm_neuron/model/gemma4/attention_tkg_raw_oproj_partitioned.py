# SPDX-License-Identifier: Apache-2.0
"""Raw attention_tkg kernel wrapper with FUSED output projection.

This is the sibling of ``attention_tkg_raw.py`` that additionally fuses the
O-projection (W_out matmul) inside the same NKI kernel. The attention output
is kept in SBUF (``out_in_sb=True`` on AttnTKGConfig) and chained directly
into ``output_projection_tkg``, avoiding a CoreBarrier + cross-pcore DMA
reload of the attention output between attention and the O-projection.

I/O contract (FUSED output projection):
    Inputs (HBM):
        q:               [q_head, B*s_active, d_head]  - query after RoPE
        k_active:        [1, B*s_active, d_head]       - key (RoPE'd)
        v_active:        [1, B*s_active, d_head]       - value (normed)
        k_cache:         [num_blocks, block_len, d_head]
        v_cache:         [num_blocks, block_len, d_head]
        attention_mask:  [s_prior, B, q_head, s_active]
        active_blocks_table: [B, num_blocks] int32
        o_proj_weight:   [q_head * d_head, H_per_rank] - O-proj weight (W_out)
        positions:       [B*s_active] int64 (optional)

    Output (HBM):
        projected hidden state: [B, S_active, H_per_rank]

d_head > P_MAX handling (Option B from the analysis):
    ``output_projection_tkg`` (nkilib/core/output_projection/output_projection_tkg.py)
    enforces ``d_original_size <= P_MAX = 128`` at line 710-713. The
    ``calculate_head_packing`` helper in ``output_projection_utils.py`` can ONLY
    PACK small heads (D < 128 with N folded into D) — it cannot split D > 128.
    ``attention_block_tkg.py`` (lines 595, 691-718) also assumes D <= 128 for
    the O-proj path (it allocates ``(d_head, ...)`` as partition dim, which
    fails for d_head=256/512). There is no other nkilib O-proj kernel that
    supports D > 128 (verified via grep across nkilib).

    So we fan out the matmul over the d_head dimension ourselves:
        attn[d] = concat_{i_d} attn_tile_{i_d}[p]   where d = i_d * P_MAX + p
        w[d,h] = concat_{i_d} w_tile_{i_d}[p,h]
        proj[s,h] = sum_{n,d} attn[d,n,s] * w[n*d_head+d, h]
                  = sum_{i_d} sum_{n,p} attn_tile_{i_d}[p,n,s]
                                       * w_tile_{i_d}[n*P_MAX+p, h]
    For each i_d we (1) copy the i_d-th slice of the SBUF attention buffer
    into a freshly-allocated ``(P_MAX, bs*q_head*s_active)`` SBUF tensor
    (required for the contiguous partition access rule —
    ``nki/isa/_validation.py::validate_contiguous_partition_access`` asserts
    that the access pattern's partition stride equals the base tensor's full
    free-dim size, so a slice of a larger ``(P_MAX, n_d_tiles*total)`` tile
    fails when output_projection_tkg's ``_shuffle_attn`` builds its
    ``select(dim=2, index=n_orig)`` access pattern), (2) reshape it to
    ``(P_MAX, B, N, S)``, (3) pass the i_d-th slice of the pre-reshaped
    weight tensor ``[n_d_tiles, q_head*P_MAX, H]`` to ``output_projection_tkg``
    with ``OUT_IN_SB=True``, and (4) add the per-tile partial projection into
    a persistent SBUF accumulator. After the loop we DMA the accumulator to
    the per-prg shard of a shared HBM output tensor.

    A fresh per-iter SBUF tile is also necessary because the per-iter copy
    target lives in its own scope and is freed (along with the
    ``output_projection_tkg`` returned tile) before the next iteration begins.
    The accumulator is allocated OUTSIDE the inner scope so it persists.

SBUF handoff contract (attention_tkg -> per-tile output_projection_tkg):
    With ``out_in_sb=True``, attention_tkg writes its result to an SBUF tile of
    shape ``(P_MAX, n_d_tiles * bs * q_head * s_active)`` — see attention_tkg.py
    lines 3700-3711. The free-dim layout is:
        out[p, i_d * (bs*q_head*s_active)
              + b * (q_head*s_active)
              + h * s_active
              + s]
    Slice ``attn_sb[:, i_d * total : (i_d+1) * total]`` (with
    ``total = bs * q_head * s_active``) is contiguous in the free dim; we
    copy it into a fresh ``(P_MAX, total)`` SBUF tile reshape-compatible with
    ``(P_MAX, bs, q_head, s_active)`` which is exactly the
    ``[D, B, N, S]`` layout that ``output_projection_tkg`` expects.
"""

import math

import nki
import nki.isa as nisa
import nki.language as nl
import torch
from torch import Tensor

# Gemma4-specific fork of the core attention_tkg kernel (same signature and
# AttnTKGConfig field order) with the partitioned block-K load and the batch-shard
# threshold override; see nkilib/models/gemma4/README.md.
from nkilib.models.gemma4.attention.attention_tkg import attention_tkg
from nkilib.models.gemma4.attention.attention_tkg_utils import (
    AttnTKGConfig,
    is_batch_sharded,
    partitioned_kv_load_recommended,
)
from nkilib.core.output_projection.output_projection_tkg import output_projection_tkg
from nkilib.core.utils.allocator import SbufManager
from nkilib.core.utils.common_types import DtypeMode, QuantizationType

from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from vllm_neuron.model.gemma4.attention_tkg_raw import (
    clamp_nkilib_v_dma_batch_cap,
    gemma4_v_dma_cap,
)
from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel


@nki.jit
def _attention_tkg_raw_oproj_kernel_partitioned(
    # Q/K in tiled SBUF layout: [p_max, n_d_tiles * free]
    q_hbm: nl.ndarray,
    k_active_hbm: nl.ndarray,
    v_active_hbm: nl.ndarray,
    k_cache: nl.ndarray,
    v_cache: nl.ndarray,
    attention_mask: nl.ndarray,
    active_blocks_table: nl.ndarray,
    rope_pos_ids: nl.ndarray,
    # O-proj weight: [n_d_tiles, q_head*p_max, H_per_rank] HBM, pre-tiled by the
    # wrapper (reshape+permute+contiguous). The kernel does one
    # ``output_projection_tkg`` call per d-tile and adds partials via an SBUF
    # accumulator.
    w_out_hbm: nl.ndarray,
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
    # Partitioned variant flags (see AttnTKGConfig for details).
    partitioned_kv_load: bool = False,
    batch_shard_sprior_max: int = 0,
    v_dma_cap: int = 0,
):
    """NKI wrapper that loads pre-transposed Q/K into SBUF, runs attention_tkg
    with output kept in SBUF, then fuses the O-projection via
    output_projection_tkg.

    The kernel internally uses d_head=128 (p_max) with tiling in the free dimension:
        Q in SBUF: [p_max, n_d_tiles * q_free] where q_free = bs * q_head * s_active
        K in SBUF: [p_max, n_d_tiles * k_free] where k_free = bs * s_active

    Input layouts (HBM):
        q_hbm: [d_head, q_free] where q_free = bs * q_head * s_active
        k_active_hbm: [d_head, k_free] where k_free = bs * s_active
        v_active_hbm: [B, 1, s_active, d_head]
        k_cache: [num_blocks, block_len, d_head]
        v_cache: [num_blocks, block_len, d_head]
        attention_mask: [s_prior, B, q_head, s_active]
        active_blocks_table: [B, num_blocks] int32
        rope_pos_ids: [B, s_active] float32
        w_out_hbm: [n_d_tiles, q_head*p_max, H_per_rank] (see above)

    Returns:
        proj_out_hbm: [bs * s_active, H_per_rank] in shared_hbm
    """
    # Trace-time: keep the batched V-prior DMA under 64 KB (see
    # attention_tkg_raw.clamp_nkilib_v_dma_batch_cap). v_dma_cap is a kernel
    # argument, so it is part of the NKI compile-cache key.
    clamp_nkilib_v_dma_batch_cap(v_dma_cap)
    sbm = SbufManager(
        sb_lower_bound=0,
        sb_upper_bound=nl.tile_size.total_available_sbuf_size,
        use_auto_alloc=True,
    )
    sbm.open_scope(name="attn-tkg-raw-oproj-scope")

    p_max = 128
    q_free = bs * q_head * s_active
    k_free = bs * s_active
    n_d_tiles = d_head // p_max

    # H_per_rank is the trailing dim of the weight.
    H_per_rank = w_out_hbm.shape[-1]
    bxs = bs * s_active
    total = bs * q_head * s_active  # free-dim stride between d-tiles in attn_sb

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

    # Allocate attention output in SBUF (kept on-chip; no HBM round-trip).
    # attention_tkg writes its output in the tiled layout (see attention_tkg.py:3700-3711):
    #   shape (p_max=128, n_d_tiles * bs * q_head * s_active)
    #   indexed [p, i_d * (bs*q_head*s_active) + b*q_head*s_active + h*s_active + s]
    # Logical d_head index = i_d * p_max + p.
    attn_sb = sbm.alloc_stack(
        (p_max, n_d_tiles * total),
        dtype=q_hbm.dtype,
        buffer=nl.sbuf,
    )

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
        out_in_sb=True,
        enable_fa_s_prior_tiling=True,
        partitioned_kv_load=partitioned_kv_load,
        batch_shard_sprior_max=batch_shard_sprior_max,
    )

    attention_tkg(
        q=q_sb,
        k_active=k_sb,
        v_active=v_active_hbm,
        k_prior=k_cache,
        v_prior=v_cache,
        mask=attention_mask,
        out=attn_sb,
        cfg=cfg,
        sbm=sbm,
        active_blocks_table=active_blocks_table,
        rope_pos_ids=rope_pos_ids if use_pos_id else None,
        start_pos_ids=start_pos_ids,
    )

    # ---------------------------------------------------------------
    # Fused O-projection (one ``output_projection_tkg`` call per d-tile).
    # ---------------------------------------------------------------
    # output_projection_tkg shards H across LNC programs internally
    # (get_program_sharding_info). When called with OUT_IN_SB=True it returns
    # an SBUF tile of shape (min(bxs, P_MAX), h_sharded) per program.
    #
    # attn_sb layout (from attention_tkg._gather_and_store_output):
    #   shape (P_MAX, n_d_tiles * bs * q_head * s_active)
    #   free-dim index: i_d * (bs*q_head*s_active) + b * (q_head*s_active) + qh*s_active + s
    # Under batch-shard (bs_n_prgs > 1) attention_tkg sendrecvs each pcore's
    # partial output into the mirror slot so ``attn_sb`` contains the FULL-batch
    # data on both pcores. The loop below operates on this full-batch data.
    # bxs <= P_MAX in our use case (Gemma4 SWA decode: bxs=8).
    num_prgs = nl.num_programs(axes=0)
    prg_id = nl.program_id(axis=0)
    h_sharded = H_per_rank // num_prgs

    # Persistent accumulator: kept in SBUF for the entire fan-out so it's
    # not freed between output_projection_tkg() calls (each of which
    # opens/closes its own scope).
    acc_sb = sbm.alloc_stack((bxs, h_sharded), dtype=q_hbm.dtype, buffer=nl.sbuf)

    for i_d in range(n_d_tiles):
        # Per-iter scope so the per-tile SBUF copy and the output_projection_tkg
        # internal allocations are freed before the next iteration starts.
        # acc_sb (allocated in the outer scope) is unaffected.
        sbm.open_scope(name=f"oproj_d_tile_{i_d}")

        # Copy the i_d-th slice of attn_sb into a freshly-allocated SBUF tile
        # of shape (P_MAX, total). This is REQUIRED: the contiguous-partition-
        # access validator (nki/isa/_validation.py:1503) asserts that the
        # partition stride of any access pattern equals the BASE tensor's free
        # dim. attn_sb has free dim n_d_tiles*total — a sliced view has stride
        # n_d_tiles*total but apparent free dim total, which fails the check
        # downstream inside output_projection_tkg._shuffle_attn (it builds a
        # TensorView.select(dim=2, ...) pattern). Copying into a fresh
        # (P_MAX, total) tile makes p_step == free_dim_size by construction.
        tile_sb = sbm.alloc_stack(
            (p_max, total),
            dtype=q_hbm.dtype,
            buffer=nl.sbuf,
        )
        nisa.tensor_copy(
            dst=tile_sb,
            src=attn_sb[:, i_d * total : (i_d + 1) * total],
        )

        # 4D view: (P_MAX, B, N, S) — what output_projection_tkg expects.
        attn_tile = tile_sb.reshape((p_max, bs, q_head, s_active))

        # i_d-th weight tile: pre-reshaped on host to [n_d_tiles, q_head*p_max, H].
        # Selecting along dim 0 produces a contiguous [q_head*p_max, H] view,
        # which output_projection_tkg's `weight.reshape((N, D, H))` accepts.
        w_tile = w_out_hbm[i_d, :, :]

        # Compute one d-tile's contribution to the projection.
        # OUT_IN_SB=True returns an SBUF tile of shape (bxs, h_sharded) for this prg.
        partial_sb = output_projection_tkg(
            attention=attn_tile,
            weight=w_tile,
            bias=None,
            quantization_type=QuantizationType.NONE,
            weight_scale=None,
            input_scale=None,
            TRANSPOSE_OUT=False,
            OUT_IN_SB=True,
            sbm=sbm,
            dtype_mode=DtypeMode.NON_OCP,
        )

        # Accumulate into the persistent acc_sb (lives in the outer scope).
        # No allocations happen between partial_sb's last write and this read.
        if i_d == 0:
            nisa.tensor_copy(dst=acc_sb, src=partial_sb)
        else:
            nisa.tensor_tensor(dst=acc_sb, data1=acc_sb, data2=partial_sb, op=nl.add)

        sbm.close_scope()

    # Allocate the final HBM output (shared across all programs) and DMA the
    # per-prg shard from acc_sb into its slice.
    proj_out_hbm = nl.ndarray(
        (bxs, H_per_rank),
        dtype=q_hbm.dtype,
        buffer=nl.shared_hbm,
        name="attn_tkg_raw_oproj_out",
    )
    # Each program writes to its h-shard: columns [prg_id*h_sharded : (prg_id+1)*h_sharded].
    nisa.dma_copy(
        proj_out_hbm[:, prg_id * h_sharded : (prg_id + 1) * h_sharded],
        acc_sb,
    )

    sbm.close_scope()

    return proj_out_hbm


def attention_tkg_raw_oproj_partitioned(
    q: Tensor,
    k_active: Tensor,
    v_active: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    attention_mask: Tensor,
    active_blocks_table: Tensor,
    o_proj_weight: Tensor,
    bs: int,
    q_head: int,
    s_active: int,
    s_prior: int,
    d_head: int,
    block_len: int,
    softmax_scale: float,
    positions: Tensor = None,
    start_pos: Tensor = None,
    kv_idx: int = 0,
    num_kv_heads_per_rank: int = 1,
    # Partitioned variant flags. When ``partitioned_kv_load=True``, the K-side DMA uses
    # one fat indirect DMA over ``blocks_per_load`` partitions instead of many folds.
    # ``batch_shard_sprior_max`` overrides the batch-shard s_prior threshold (default rule:
    # curr_sprior <= 2 * p_max). Set this to the target bucket length (e.g. 1280 for Gemma4 SWA)
    # to force batch-sharded LNC2 dispatch at that bucket.
    partitioned_kv_load: bool = False,
    batch_shard_sprior_max: int = 0,
) -> Tensor:
    """Call the raw attention_tkg kernel with fused O-projection on
    pre-processed Q/K/V tensors.

    This is parallel to ``attention_tkg_raw`` but takes an additional
    ``o_proj_weight`` and returns the projected hidden state instead of the
    raw attention output.

    Args:
        q: [q_head, B*s_active, d_head] (per-KV) OR
           [nkh*q_head, B*s_active, d_head] (full stacked) - query after RoPE
        k_active: [1, B*s_active, d_head] (per-KV) OR
                  [nkh, B*s_active, d_head] (full stacked) - key for current tokens
        v_active: same layout as k_active
        k_cache: [num_blocks, block_len, d_head] (rank-3, single-head view) OR
                 [num_blocks, num_kv_heads_per_rank, block_len, d_head] (rank-4, full cache)
        v_cache: same layout as k_cache
        attention_mask: [s_prior, B, q_head, s_active]
        active_blocks_table: [B, num_blocks] int32
        o_proj_weight: [q_head * d_head, H_per_rank] (per-KV) OR
                       [nkh * q_head * d_head, H_per_rank] (full stacked)
        bs, q_head, s_active, s_prior, d_head, block_len: shape params.
                       q_head is the per-KV-group query-head count.
        softmax_scale: attention softmax scale factor
        positions: [B*s_active] int64 - token positions (enables use_pos_id mode)
        kv_idx: which KV head this call handles. Used for the per-KV-head
                selection of k_cache/v_cache, q, k_active, v_active, and W_out
                when the caller passes the stacked/full-rank tensors.
        num_kv_heads_per_rank: KV heads per TP rank. Must match k_cache.shape[1]
                       when k_cache is rank-4 and must match the stacked
                       leading-dim scaling of q/k_active/v_active/o_proj_weight.

    Returns:
        output: [B, S_active, H_per_rank] - projected hidden state

    Per-KV selection is done INSIDE the wrapper for ALL kv-indexed inputs
    (KV cache, Q, K_active, V_active, W_out) so callers can pass whole
    tensors without slice ops in the caller's FX graph:
      - k_cache/v_cache: rank-4 → rank-3 metadata reshape + block-table
        remap (blk_id -> blk_id * nkh + kv_idx), avoiding the strided-DMA
        slice on dim 1.
      - q: stacked → per-KV dim-0 slice.
      - k_active/v_active: stacked → per-KV dim-0 slice.
      - o_proj_weight: stacked → per-KV row-slice on dim 0.
    Each branch is a no-op when the caller already passes the per-KV shape.
    """
    if k_cache.dim() == 4:
        num_blocks, nkh_cache, blk_len_shape, d_shape = k_cache.shape
        assert nkh_cache == num_kv_heads_per_rank, (
            f"k_cache dim(1)={nkh_cache} does not match num_kv_heads_per_rank="
            f"{num_kv_heads_per_rank}."
        )
        k_cache = k_cache.reshape(num_blocks * nkh_cache, blk_len_shape, d_shape)
        v_cache = v_cache.reshape(num_blocks * nkh_cache, blk_len_shape, d_shape)
        valid_mask = active_blocks_table >= 0
        remapped = active_blocks_table * nkh_cache + kv_idx
        active_blocks_table = torch.where(
            valid_mask, remapped, torch.full_like(active_blocks_table, -1)
        )

    # Partitioned K DMA requires sprior_n_prgs=1 (batch-sharded LNC=2 dispatch).
    # is_batch_sharded needs bs % 2 == 0, so odd bs (bs=1, bs=3, ...) is ineligible
    # and NKI kernel validation trips with [NCC_INKI016]. Fall back to the stock
    # (mode-0) DMA path for those buckets. p_max=128 matches AttnTKGConfig defaults.
    if partitioned_kv_load and not is_batch_sharded(
        bs,
        q_head,
        s_active,
        s_prior,
        128,
        False,  # fuse_rope: this wrapper only serves the pre-rotated path
        batch_shard_sprior_max=batch_shard_sprior_max,
    ):
        partitioned_kv_load = False
    # nkilib's advisory rule (nkilib/models/gemma4/README.md): the partitioned
    # load trades fewer K DMA descriptors for more PE transposes, so it pays off
    # only when the stock load would resize the cache blocks (a prior that is not
    # a whole number of 128-block folds) AND at least 4 batches share a core.
    # With block_table_align_tokens=2048 the sliding-window prior is exactly one
    # 128-block fold at block_len 16: no resize, so the partitioned load only
    # adds transposes. Measured on one TP16 replica (8k/1k, same node): the stock
    # load is 2-4% faster at concurrency 4-32 and equal at 1-2. The resized block
    # length is computed here for the batch-sharded, non-tiled case because the
    # nkilib resize helper prints and cannot run inside the compiled graph.
    if partitioned_kv_load:
        num_blocks_per_batch = s_prior // block_len
        reduced_block_len = math.gcd(block_len, max(1, s_prior // 128))
        if not partitioned_kv_load_recommended(
            bs // 2, num_blocks_per_batch, block_len, reduced_block_len, 128
        ):
            partitioned_kv_load = False

    # Per-KV-head activation selection done INSIDE the wrapper so the caller
    # can pass the full stacked Q/K/V without slicing (mirrors the k_cache
    # rank-4 flatten path). All slices below are on dim 0 of contiguous
    # tensors — pointer offset, no strided DMA — but keeping them here means
    # zero visible slice ops in the caller's FX graph.
    #
    #  - q: caller-full shape [nkh*q_head, B*s_active, d_head]
    #        → per-KV shape [q_head, B*s_active, d_head]
    #  - k_active / v_active: caller-full shape [nkh, B*s_active, d_head]
    #        → per-KV shape [1, B*s_active, d_head]
    # When the caller already passes the per-KV slice (its leading dim
    # matches the per-KV expected size), these branches are no-ops.
    if q.shape[0] == num_kv_heads_per_rank * q_head:
        q_start = kv_idx * q_head
        q = q[q_start : q_start + q_head]
    if k_active.shape[0] == num_kv_heads_per_rank:
        k_active = k_active[kv_idx : kv_idx + 1]
    if v_active.shape[0] == num_kv_heads_per_rank:
        v_active = v_active[kv_idx : kv_idx + 1]

    # Scale Q
    q_scaled = q * softmax_scale

    p_max = 128
    q_free = bs * q_head * s_active
    k_free = bs * s_active
    n_d_tiles = d_head // p_max
    assert d_head % p_max == 0, (
        f"d_head ({d_head}) must be a multiple of p_max ({p_max}) for this kernel"
    )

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

    # H_per_rank is the second dim of W_out.
    H_per_rank = o_proj_weight.shape[1]

    # W_out row-slice per KV head done INSIDE the wrapper so the caller can
    # pass the full [nkh*q_head*d_head, H_per_rank] weight untouched (mirrors
    # the k_cache/v_cache rank-4 flatten path — no visible slice op in the
    # caller's FX graph). When the caller already passes the per-KV slice
    # (its shape is (q_head*d_head, H_per_rank)), this branch is a no-op.
    if o_proj_weight.shape[0] == num_kv_heads_per_rank * q_head * d_head:
        per_head_rows = q_head * d_head
        o_proj_weight = o_proj_weight[
            kv_idx * per_head_rows : (kv_idx + 1) * per_head_rows, :
        ]

    # Pre-tile o_proj_weight from the raw [q_head*d_head, H_per_rank] layout
    # (q_head outermost) into the per-d-tile layout [n_d_tiles, q_head*p_max,
    # H_per_rank] the kernel's per-d-tile loop consumes. The
    # reshape+permute+contiguous materializes a transpose -- NKI's TensorView
    # cannot express this flatten metadata-only because q_head and P_MAX are
    # non-contiguous after the permute. torch.compile traces this
    # .contiguous() as a per-forward device DMA.
    # Pre-reshape O-proj weight so each d-tile is a contiguous 2D block.
    # Original: [q_head*d_head, H_per_rank] indexed [n*d_head + d, h]
    # Target:   [n_d_tiles, q_head*p_max, H_per_rank] indexed [i_d, n*p_max + p, h]
    #           where d = i_d * p_max + p
    #
    #   [q_head*d_head, H] --reshape--> [q_head, d_head, H]
    #                       --reshape--> [q_head, n_d_tiles, p_max, H]
    #                       --permute--> [n_d_tiles, q_head, p_max, H]
    #                       --reshape--> [n_d_tiles, q_head*p_max, H]
    # contiguous() is required because the permute makes the memory non-contiguous.
    w_for_kernel = (
        o_proj_weight.reshape(q_head, n_d_tiles, p_max, H_per_rank)
        .permute(1, 0, 2, 3)
        .contiguous()
        .reshape(n_d_tiles, q_head * p_max, H_per_rank)
    )

    if can_run_kernel(q):
        if use_pos_id:
            rope_pos_ids = positions.reshape(bs, s_active).to(torch.float32)
            # attention_mask may be None on the fast path where the caller
            # skipped gen_attention_decode_mask (kernel synthesizes the prior
            # mask in SBUF from rope_pos_ids + start_pos_ids). Build a tiny
            # local active mask.
            _dtype = attention_mask.dtype if attention_mask is not None else q.dtype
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
        else:
            rope_pos_ids = torch.zeros(
                (bs, s_active), dtype=torch.float32, device=q.device
            )
            active_mask = attention_mask

        # SWA lower bound: only meaningful on the use_pos_id path (the kernel
        # generates its own prior mask from rope_pos_ids + start_pos_ids
        # inside attention_tkg). On the pre-generated-mask path, the caller
        # already baked SWA into ``attention_mask``, so start_pos_ids is None.
        start_pos_ids = (
            start_pos.reshape(bs, s_active).to(torch.float32)
            if (start_pos is not None and use_pos_id)
            else None
        )

        # Platform grid: the kernel derives its own sharding from
        # nl.num_programs(); a grid of 1 inside an LNC=2 graph is rejected by
        # neuronx-cc 2.0.40x (NCC_EVRF066).
        lnc = get_logical_nc_config()

        # wrap_nki DMA-aliasing invariant (learned on this plugin's torch-xla lowering
        # stack, which differs from torch_neuronx): inside a wrapped kernel, MULTIPLE
        # separate single-slice ``nisa.dma_copy`` calls to one operand, keyed by a
        # scalar index, collapse to the FIRST index. A per-head loop of single-column
        # DMAs once aliased every packed query head to head 0 and produced garbage
        # tokens. Load or store a packed axis with ONE multi-partition DMA (axis on
        # the partition dim) plus an on-chip transpose, never with a per-index loop.
        wrapped = wrap_nki(_attention_tkg_raw_oproj_kernel_partitioned)
        proj_out = wrapped[lnc](
            q_hbm=q_kernel,
            k_active_hbm=k_kernel,
            v_active_hbm=v_kernel,
            k_cache=k_cache,
            v_cache=v_cache,
            attention_mask=active_mask,
            active_blocks_table=active_blocks_table,
            rope_pos_ids=rope_pos_ids,
            w_out_hbm=w_for_kernel,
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
            partitioned_kv_load=partitioned_kv_load,
            batch_shard_sprior_max=batch_shard_sprior_max,
        )
        # Kernel returns [B*s_active, H_per_rank]; reshape to [B, s_active, H_per_rank]
        out = proj_out.reshape(bs, s_active, H_per_rank)
    else:
        # CPU/fallback: standard attention computation + O-projection.
        # Same operation as the on-device kernel: attention + matmul against W_out.
        num_blocks = active_blocks_table.shape[1]
        k_gathered = []
        v_gathered = []
        for b in range(bs):
            blocks = active_blocks_table[b]
            valid = blocks >= 0
            k_blocks = k_cache[blocks[valid]]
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

        # attention_mask may be None on the fast path — reproduce the
        # causal (+SWA) mask locally for the CPU fallback.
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
        # attn_output: [B, q_head, s_active, d_head]
        # Fuse O-projection on CPU to match the on-device kernel's output.
        # The kernel's attention output indexes as [d, b, n, s] (D, B, N, S);
        # output_projection_tkg shuffles to [d, n*b*s] and matmuls against
        # weight[n*d, h]. The equivalent torch op is:
        #   reshape attn_output -> [B, s_active, q_head*d_head] then matmul.
        attn_flat = (
            attn_output.permute(0, 2, 1, 3)
            .contiguous()
            .reshape(bs, s_active, q_head * d_head)
        )
        out = torch.matmul(attn_flat, o_proj_weight)  # [B, s_active, H_per_rank]

    return out
