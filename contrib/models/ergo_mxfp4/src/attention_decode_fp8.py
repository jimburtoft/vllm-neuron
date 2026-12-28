# SPDX-License-Identifier: Apache-2.0
"""Torch decode-attention fallback with FP8 / [out, in] QKV weights (Ergo contrib).

A copy of ``vllm_neuron.functional.attention.attention_decode._torch_attention_decode_impl`` (vllm-neuron
0.32.0.1.4.0) with one addition: ``W_qkv_col_scale``. With it the QKV projection takes

* a ROW-quantized FP8 ``[H, I]`` weight with a ``[128, I]`` scale, through the nkilib ``qkv_tkg`` kernel;
* a BF16 or weight-only FP8 weight in ``nn.Linear`` layout ``[I, H]``.

``W_qkv_col_scale=None`` runs the stock code unchanged (unit test: ``test/unit/test_attention_decode_fp8.py``).
The private helpers are imported from the core module, so only this function is duplicated.
"""

import os
from typing import Optional, Tuple

import torch
from torch import Tensor
from torch.distributed import ProcessGroup

from vllm_neuron.functional.attention.attention_decode import (  # noqa: F401
    _MASK_P_MAX,
    _infer_kv_heads,
    _mask_resize_block_len,
    _swizzle_packed_k,
    _torch_apply_rope,
    _torch_rms_norm,
    _torch_rms_norm_heads,
    _unswizzle_packed_k,
)


def _torch_attention_decode_impl(
    # -- input
    X: Tensor,
    X_hidden_dim_actual: Optional[int] = None,
    # -- rmsnorm X
    rmsnorm_X_enabled: bool = False,
    rmsnorm_X_eps: Optional[float] = None,
    rmsnorm_X_gamma: Optional[Tensor] = None,
    # -- qkv projections
    W_qkv: Tensor = None,
    bias_qkv: Optional[Tensor] = None,
    W_qkv_col_scale: Optional[Tensor] = None,
    # -- Q/K processing: pre-RoPE RMSNorm
    rmsnorm_QK_pre_rope_enabled: bool = False,
    rmsnorm_QK_pre_rope_eps: float = 1e-6,
    rmsnorm_QK_pre_rope_W_Q: Optional[Tensor] = None,
    rmsnorm_QK_pre_rope_W_K: Optional[Tensor] = None,
    # -- Q/K processing: RoPE
    cos: Optional[Tensor] = None,
    sin: Optional[Tensor] = None,
    rope_contiguous_layout: bool = True,
    # -- Q/K processing: post-RoPE RMSNorm
    rmsnorm_QK_post_rope_enabled: bool = False,
    rmsnorm_QK_post_rope_eps: float = 1e-6,
    rmsnorm_QK_post_rope_W_Q: Optional[Tensor] = None,
    rmsnorm_QK_post_rope_W_K: Optional[Tensor] = None,
    # -- attention
    active_blocks_table: Optional[Tensor] = None,
    K_cache: Tensor = None,
    V_cache: Tensor = None,
    attention_mask: Tensor = None,
    sink: Tensor = None,
    softmax_scale: Optional[float] = None,
    # -- KV cache update
    update_cache: bool = False,
    kv_cache_update_idx: Optional[Tensor] = None,
    # -- FP8 KV cache quantization
    k_scale: Optional[Tensor] = None,
    v_scale: Optional[Tensor] = None,
    # -- packed FP8 K cache layout
    fp8_packed: bool = False,
    # -- output projection
    W_out: Optional[Tensor] = None,
    bias_out: Optional[Tensor] = None,
    # -- Attention Dependent DP
    attention_dp: int = 1,
    attention_dp_group: Optional[ProcessGroup] = None,
    attention_dp_rank: int = 0,
    attention_dp_rank_tensor: Optional[Tensor] = None,
    kv_needs_a2a: bool = False,
    # -- DCP Decode (Gather Q + LSE correction)
    dcp_size: int = 1,
    dcp_group=None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """
    PyTorch fallback implementation of the fused attention block for TKG.

    Supports **block KV cache** layout only, with single or multiple KV heads.

    Cache layout convention (matching the model code):
        - 4D: [num_blocks, kv_heads, block_len, d_head]
        - 3D: [num_blocks, block_len, d_head]  (kv_heads=1, pre-squeezed by caller)

    The implementation follows the same algorithmic stages as the NKI kernel:

        RMSNorm(X) → QKV projection → split Q/K/V → optional pre-RoPE
        RMSNorm → RoPE → optional post-RoPE RMSNorm → GQA attention with
        block KV cache → optional KV cache update → optional output projection.

    The attention mask is expected to come from ``gen_mask`` and therefore
    already contains the active-token causal pattern in its last ``S_tkg``
    rows.

    The KV cache update uses ``index_put_`` with (block, head, position)
    indices, matching the pattern used in the model's ``forward_decode``
    and ``forward_prefill`` methods.

    Returns:
        - update_cache=True: ``output`` only (the caches are written in place,
          so the new K/V tokens are redundant).
        - update_cache=False: ``(output, K_out, V_out)`` where K_out/V_out are
          the new K/V tokens for the caller to write into its cache.

        output:
            - With W_out: [B*S_tkg, H]
            - Without W_out: [B, q_heads, d_head, S_tkg]
        K_out: [d_head, B, S_tkg] new K tokens (update_cache=False only).
        V_out: [B, 1, S_tkg, d_head] new V tokens (update_cache=False only).
    """
    assert active_blocks_table is not None, (
        "PyTorch attention_block fallback only supports block KV cache "
        "(active_blocks_table must be provided)"
    )

    B, S_tkg, H = X.shape

    # ── Determine kv_heads and cache geometry ─────────────────────────────
    # Model convention:
    #   4D cache: [num_blocks, kv_heads_cache, block_len, d_head]
    #   3D cache: [num_blocks, block_len, d_head]  (kv_heads=1, squeezed)
    # Geometry is derived from V_cache because it is never packed; the packed
    # K_cache (fp8_packed=True) stores block_len//2 in a swizzled layout and so
    # cannot be read for block_len/d_head directly. kv_heads_cache comes from the
    # shared _infer_kv_heads (same convention as the kernel router).
    kv_heads_cache = _infer_kv_heads(V_cache)
    if V_cache.dim() == 4:
        num_blocks_total, _, block_len, d_head = V_cache.shape
    else:
        num_blocks_total, block_len, d_head = V_cache.shape

    if fp8_packed:
        # Packed K: [num_blocks, (kv_heads,) block_len // 2, d_head, 2] fp8.
        expected = (
            (num_blocks_total, kv_heads_cache, block_len // 2, d_head, 2)
            if V_cache.dim() == 4
            else (num_blocks_total, block_len // 2, d_head, 2)
        )
        assert tuple(K_cache.shape) == expected, (
            f"fp8_packed K_cache shape mismatch: expected {expected}, "
            f"got {tuple(K_cache.shape)}"
        )

    # kv_heads for QKV split: derived from weight. With kv_needs_a2a the weight
    # has fewer KV heads than the cache (weight is dependent-DP-sharded, cache stores
    # the gathered result). Derive from cache + attention_dp to get the projected count.
    kv_heads = kv_heads_cache // attention_dp if kv_needs_a2a else kv_heads_cache

    I = W_qkv.shape[0] if (W_qkv_col_scale is not None and W_qkv_col_scale.shape[0] != 128) else W_qkv.shape[1]
    q_heads = I // d_head - 2 * kv_heads
    num_kv_groups = q_heads // kv_heads  # GQA group size

    # num_blocks is the last axis for both [B, num_blocks] (kv_heads=1) and
    # [B, kv_heads, num_blocks] (GQA); shape[1] would wrongly pick kv_heads for a
    # 3D GQA table.
    num_blocks_per_seq = active_blocks_table.shape[-1]
    S_ctx = num_blocks_per_seq * block_len

    # The gather below flattens the table as [B, num_blocks] and lacks the
    # per-head-inner squeeze a 3D GQA table needs, so reject GQA here instead of
    # silently gathering wrong blocks (the kernel path handles kv_heads>1).
    if active_blocks_table.dim() > 2 and kv_heads_cache > 1:
        raise NotImplementedError(
            "Torch fallback for block-KV attention does not support GQA "
            f"(kv_heads={kv_heads_cache}) with a per-head block table; use the "
            "NKI kernel path or a single-KV-head (2D) table."
        )

    # ================================================================
    # Stage 1: Optional RMSNorm on input
    # ================================================================
    hidden = X
    if rmsnorm_X_enabled:
        eps = rmsnorm_X_eps if rmsnorm_X_eps is not None else 1e-3
        hidden = _torch_rms_norm(hidden, eps, rmsnorm_X_gamma, X_hidden_dim_actual)

    # ================================================================
    # Stage 2: QKV projection
    # ================================================================
    _cpu = os.environ.get("VLLM_NEURON_CPU_MODE", "0").lower() in ("1", "true")
    if (W_qkv_col_scale is not None and W_qkv.dtype == torch.float8_e4m3fn and W_qkv_col_scale.shape[0] == 128
            and _cpu):
        qkv = (hidden @ W_qkv.to(hidden.dtype)) * W_qkv_col_scale[0:1].to(hidden.dtype)
    elif W_qkv_col_scale is not None and W_qkv.dtype == torch.float8_e4m3fn and W_qkv_col_scale.shape[0] == 128:
        # ROW FP8 via the nkilib qkv_tkg kernel: W_qkv [H, I] fp8, scale [128, I] (pre-broadcast)
        from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
        from nkilib.core.qkv.qkv_tkg import qkv_tkg
        from nkilib.core.utils.common_types import NormType as _NT
        from nkilib.core.utils.common_types import QuantizationType

        from vllm_neuron.utils.hardware_config import get_logical_nc_config

        _I = int(W_qkv.shape[1])
        _D = int(d_head)
        _KV = int(kv_heads_cache)
        qkv = wrap_nki(qkv_tkg)[get_logical_nc_config()](
            hidden=hidden.contiguous(), qkv_w=W_qkv, d_head=_D, num_kv_heads=_KV, num_q_heads=_I // _D - 2 * _KV,
            norm_type=_NT.NO_NORM, quantization_type=QuantizationType.ROW, qkv_w_scale=W_qkv_col_scale)
        qkv = qkv if isinstance(qkv, torch.Tensor) else qkv[0]
    elif W_qkv_col_scale is not None and W_qkv_col_scale.numel() == 1 and W_qkv.dtype == hidden.dtype:
        # bf16 W_qkv in nn.Linear layout [I, H] (scale is a 1-element dummy flag)
        qkv = torch.nn.functional.linear(hidden, W_qkv)
    elif W_qkv_col_scale is not None:  # weight-only FP8, W_qkv in nn.Linear layout [I, H], per-output scale
        qkv = torch.nn.functional.linear(hidden, W_qkv.to(hidden.dtype)) * W_qkv_col_scale.to(hidden.dtype)
    else:
        qkv = hidden @ W_qkv  # [B, S_tkg, I]
    if bias_qkv is not None:
        qkv = qkv + bias_qkv

    # ================================================================
    # Stage 3: Split Q, K, V and reshape to head layout
    # ================================================================
    q_end = q_heads * d_head
    k_end = q_end + kv_heads * d_head

    q = qkv[..., :q_end]  # [B, S_tkg, q_heads * d_head]
    k = qkv[..., q_end:k_end]  # [B, S_tkg, kv_heads * d_head]
    v = qkv[..., k_end:]  # [B, S_tkg, kv_heads * d_head]

    q = q.view(B, S_tkg, q_heads, d_head).transpose(1, 2)  # [B, q_heads, S_tkg, d_head]
    k = k.view(B, S_tkg, kv_heads, d_head).transpose(
        1, 2
    )  # [B, kv_heads, S_tkg, d_head]
    v = v.view(B, S_tkg, kv_heads, d_head).transpose(
        1, 2
    )  # [B, kv_heads, S_tkg, d_head]

    # ================================================================
    # Stage 4: Optional pre-RoPE RMSNorm on Q/K
    # ================================================================
    if rmsnorm_QK_pre_rope_enabled:
        q = _torch_rms_norm_heads(q, rmsnorm_QK_pre_rope_eps, rmsnorm_QK_pre_rope_W_Q)
        k = _torch_rms_norm_heads(k, rmsnorm_QK_pre_rope_eps, rmsnorm_QK_pre_rope_W_K)

    # ================================================================
    # Stage 5: Dependent DP all-to-all Q + select local K/V
    # Done before RoPE so RoPE only needs local batch's cos/sin.
    # ================================================================
    if attention_dp > 1:
        from vllm_neuron.functional import all_to_all

        # q: [DDP*B_local, q_heads_small, S_tkg, d_head]
        # Contiguous needed: transpose from QKV split leaves q non-contiguous
        # all-to-all: swap batch↔heads
        # → [B_local, DDP*q_heads_small, S_tkg, d_head]
        q = all_to_all(
            q.contiguous(),
            split_dim=0,
            concat_dim=1,
            group=attention_dp_group,
            rank=attention_dp_rank_tensor,
        )

        B_local = q.shape[0]

        if kv_needs_a2a:
            # KV also sharded across attention DP — a2a to gather all KV heads
            k = all_to_all(
                k.contiguous(),
                split_dim=0,
                concat_dim=1,
                group=attention_dp_group,
                rank=attention_dp_rank_tensor,
            )
            v = all_to_all(
                v.contiguous(),
                split_dim=0,
                concat_dim=1,
                group=attention_dp_group,
                rank=attention_dp_rank_tensor,
            )
        else:
            # KV fits in TP — just select local batch.
            # SPMD: when a runtime rank tensor is supplied, express the slice as
            # `index_select(arange(B_local) + rank * B_local)` so the graph is
            # rank-invariant. Otherwise fall back to the baked-int slice (MPMD).
            if attention_dp_rank_tensor is not None:
                # Keep the rank tensor 1-D (shape (1,)) — do NOT ``.reshape(())``
                # to a 0-D scalar. Under chunked prefill
                # (max_num_batched_tokens < max_model_len) torch.compile
                # constant-folds a 0-D reshape into a Python scalar and bakes a
                # per-rank slice into the FX graph, splintering the compile
                # cache (see fe1252e42 / shard_select). The 1-D form broadcasts
                # through arange + add without collapsing.
                offset = attention_dp_rank_tensor.to(torch.int64) * B_local
                idx = torch.arange(B_local, device=k.device, dtype=torch.int64) + offset
                k = k.index_select(0, idx)
                v = v.index_select(0, idx)
            else:
                k = k[attention_dp_rank * B_local : (attention_dp_rank + 1) * B_local]
                v = v[attention_dp_rank * B_local : (attention_dp_rank + 1) * B_local]

        # Update head counts for post-all-to-all state
        q_heads = q.shape[1]
        kv_heads = k.shape[1]
        num_kv_groups = q_heads // kv_heads
        B = B_local

    # ================================================================
    # Stage 6: RoPE (on local batch only when attention DP enabled)
    # ================================================================
    if cos is not None and sin is not None:
        q, k = _torch_apply_rope(q, k, cos, sin, rope_contiguous_layout)

    # ================================================================
    # Stage 6.5: Optional post-RoPE RMSNorm on Q/K
    # ================================================================
    if rmsnorm_QK_post_rope_enabled:
        q = _torch_rms_norm_heads(q, rmsnorm_QK_post_rope_eps, rmsnorm_QK_post_rope_W_Q)
        k = _torch_rms_norm_heads(k, rmsnorm_QK_post_rope_eps, rmsnorm_QK_post_rope_W_K)

    # ================================================================
    # Stage 6.8: DCP AllGather Q across DCP group
    # Each rank has Q for its local heads. After gather, every rank has
    # Q for all heads in the DCP group (the KV replica set).
    # ================================================================
    if dcp_size > 1:
        q = dcp_group.all_gather(q.contiguous(), dim=1)
        q_heads = q.shape[1]
        num_kv_groups = q_heads // kv_heads

    # ================================================================
    # Stage 7: Attention with block KV cache
    # ================================================================

    # 7a. Gather K/V from block cache → [B, kv_heads_cache, S_ctx, d_head]
    # Use kv_heads_cache (not kv_heads) since the cache stores the full
    # per-TP heads, which may differ from the projected count with kv_needs_a2a.
    #
    # torch fallback only: clamp -1 sentinels back to 0 for KV block indexing
    safe_idx = torch.where(
        active_blocks_table < 0,
        torch.zeros_like(active_blocks_table),
        active_blocks_table,
    )
    flat_idx = safe_idx.long().reshape(-1)  # [B * num_blocks_per_seq]

    # When the cache is FP8, cast to compute dtype before indexing since
    # PyTorch CPU does not support fancy indexing on float8 dtypes.
    # Dequantization scales are already fused into softmax_scale (for K)
    # and W_out (for V) by the caller.
    #
    # For the packed FP8 K cache, un-swizzle to the standard
    # [num_blocks, (kv_heads,) block_len, d_head] layout first so the gather
    # logic below is identical to the unpacked path.
    # Gather the touched blocks, then cast (an FP8 cache would otherwise be converted whole in every layer;
    # torch >= 2.13 indexes float8 tensors on CPU). Packed FP8 K: un-swizzle the gathered blocks only.
    K_blocks = K_cache[flat_idx]
    if fp8_packed:
        K_blocks = _unswizzle_packed_k(K_blocks)
    K_blocks = K_blocks.to(X.dtype)
    V_blocks = V_cache[flat_idx].to(X.dtype)

    if V_cache.dim() == 4:
        # 4D: [num_blocks, kv_heads_cache, block_len, d_head]
        K_blocks = K_blocks.view(
            B, num_blocks_per_seq, kv_heads_cache, block_len, d_head
        )
        V_blocks = V_blocks.view(
            B, num_blocks_per_seq, kv_heads_cache, block_len, d_head
        )
        K_gathered = K_blocks.permute(0, 2, 1, 3, 4).reshape(
            B, kv_heads_cache, S_ctx, d_head
        )
        V_gathered = V_blocks.permute(0, 2, 1, 3, 4).reshape(
            B, kv_heads_cache, S_ctx, d_head
        )
    else:
        # 3D: [num_blocks, block_len, d_head] (kv_heads=1)
        K_gathered = K_blocks.reshape(B, S_ctx, d_head).unsqueeze(
            1
        )  # [B, 1, S_ctx, d_head]
        V_gathered = V_blocks.reshape(B, S_ctx, d_head).unsqueeze(
            1
        )  # [B, 1, S_ctx, d_head]

    # 7b. Place active K/V into the last S_tkg positions.
    #     The mask's last S_tkg rows (from gen_mask's active_mask) encode
    #     the causal pattern among active tokens; stale cache data in
    #     those positions is masked out.
    #
    #     When FP8 KV cache is enabled, round-trip active k/v through FP8
    #     quantization so the quantization noise matches the kernel path.
    #     k_scale/v_scale are reciprocal scales: quantize via (tensor * scale).

    # k, v: [B, kv_heads, S_tkg, d_head]
    if k_scale is not None:
        from vllm_neuron.utils.dtype_utils import FP8_CLAMP_MAX

        k_fp8 = (
            (k * k_scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX).to(torch.float8_e4m3fn)
        )
        v_fp8 = (
            (v * v_scale).clamp(-FP8_CLAMP_MAX, FP8_CLAMP_MAX).to(torch.float8_e4m3fn)
        )
        K_gathered[:, :, -S_tkg:, :] = k_fp8.to(X.dtype)
        V_gathered[:, :, -S_tkg:, :] = v_fp8.to(X.dtype)
        k = k_fp8
        v = v_fp8
    else:
        K_gathered[:, :, -S_tkg:, :] = k
        V_gathered[:, :, -S_tkg:, :] = v

    # 7c. GQA expansion: [B, kv_heads, S_ctx, d_head] → [B, q_heads, S_ctx, d_head]
    K_full = K_gathered.repeat_interleave(
        num_kv_groups, dim=1
    )  # [B, q_heads, S_ctx, d_head]
    V_full = V_gathered.repeat_interleave(
        num_kv_groups, dim=1
    )  # [B, q_heads, S_ctx, d_head]

    # 7d. Compute attention scores
    scale = softmax_scale if softmax_scale is not None else d_head**-0.5
    # q: [B, q_heads, S_tkg, d_head] × K^T: [B, q_heads, d_head, S_ctx]
    scores = (
        torch.matmul(q, K_full.transpose(-2, -1)) * scale
    )  # [B, q_heads, S_tkg, S_ctx]

    # 7e. Apply attention mask
    # attention_mask: [S_ctx, B, q_heads, S_tkg] → [B, q_heads, S_tkg, S_ctx]
    # The mask uses the decode kernel's folded GQA layout, which folds the KV
    # heads of the cache (gen_attention_decode_mask(kv_heads=...)).
    resized_bl = _mask_resize_block_len(
        block_len, B, q_heads, S_tkg, S_ctx, kv_heads=kv_heads_cache
    )
    if resized_bl > 0:
        # gen_mask_tkg stores block-KV masks in its partition-major HBM layout.
        # Convert that layout back to the block/offset order used by K_gathered.
        # DCP uses the same mask layout; only its validity threshold differs.
        mask = (
            attention_mask.permute(1, 2, 3, 0)
            .reshape(-1, resized_bl, _MASK_P_MAX)
            .swapaxes(-1, -2)
            .reshape(B, q_heads, S_tkg, S_ctx)
        )
    else:
        mask = attention_mask.permute(1, 2, 3, 0)

    scores = scores.to(torch.float32)
    scores = scores.masked_fill(mask == 0, float("-inf"))

    # 7f. Attention sink
    if sink is not None:
        # sink shape: [q_heads, 1] (pre-gathered across attention DP at load time).
        sink_score = (
            sink.to(torch.float32).view(1, q_heads, 1, 1).expand(B, -1, S_tkg, -1)
        )
        scores = torch.cat([scores, sink_score], dim=-1)  # [B, q_heads, S_tkg, S_ctx+1]

    # 7g. Softmax → weighted sum
    # With DCP, extract partial LSE before softmax for cross-rank correction.
    if dcp_size > 1:
        partial_lse = torch.logsumexp(scores, dim=-1)  # [B, q_heads, S_tkg]

    attn_weights = torch.softmax(scores, dim=-1).to(q.dtype)

    # Strip the sink column so the matmul only touches real V positions
    if sink is not None:
        attn_weights = attn_weights[..., :-1]  # [B, q_heads, S_tkg, S_ctx]

    attn_out = torch.matmul(attn_weights, V_full)  # [B, q_heads, S_tkg, d_head]

    # ================================================================
    # Stage 7.5a: DCP LSE correction + ReduceScatter
    # Each rank computed attention over its local KV shard. Combine partials
    # across DCP ranks using LSE-weighted correction, then reduce-scatter
    # to distribute heads back to their owning ranks.
    # ================================================================
    if dcp_size > 1:
        all_lse = dcp_group.all_gather(
            partial_lse.contiguous(), dim=0
        )  # [dcp_size * B, q_heads, S_tkg]
        all_lse = all_lse.view(
            dcp_size, B, q_heads, S_tkg
        )  # [dcp_size, B, q_heads, S_tkg]
        global_lse = torch.logsumexp(all_lse, dim=0)  # [B, q_heads, S_tkg]

        correction = torch.exp(
            partial_lse - global_lse
        )  # [B, q_heads, S_tkg] (float32)
        attn_out = (attn_out.float() * correction.unsqueeze(-1)).to(attn_out.dtype)

        attn_out = dcp_group.reduce_scatter(
            attn_out.contiguous(), dim=1
        )  # [B, q_heads_local, S_tkg, d_head]
        q_heads = attn_out.shape[1]

    # ================================================================
    # Stage 7.5b: Dependent DP reverse all-to-all
    # ================================================================
    if attention_dp > 1:
        # attn_out: [B_local, DDP*q_heads_small, S_tkg, d_head]
        # → [DDP*B_local, q_heads_small, S_tkg, d_head]
        attn_out = all_to_all(
            attn_out,
            split_dim=1,
            concat_dim=0,
            group=attention_dp_group,
            rank=attention_dp_rank_tensor,
        )

        # Restore B to DDP*B_local for O projection and return
        B = attn_out.shape[0]
        q_heads = attn_out.shape[1]

    # ================================================================
    # Stage 8: KV cache update
    # ================================================================
    if update_cache:
        # In-place KV cache update via index_put_.
        # kv_cache_update_idx: [B_attn, S_tkg] (caller-sliced when attention_dp > 1
        # — the NKI kernel expects the same B_attn = B/KVDP layout).
        # slot = block_idx * block_len + position_in_block.
        assert kv_cache_update_idx is not None, (
            "kv_cache_update_idx must be provided when update_cache=True"
        )
        # DCP non-owning ranks receive -1 sentinels in slot_mapping. The NKI
        # kernel handles this via oob_mode.skip in scatter DMA. The caller
        # casts to uint32 for the kernel (so -1 becomes 0xFFFFFFFF). Convert
        # back to signed and detect sentinels, then redirect them to the LAST
        # cache slot (block num_blocks_total-1, position block_len-1) rather
        # than slot 0. The cache is over-allocated, so the last slot is never a
        # real token's write target — writing there is a harmless no-op. This
        # matches the pre-#2306 model-level behavior, where a raw -1 index
        # negative-indexed to the last block. (Redirecting to slot 0 instead
        # corrupts the first token's KV.)
        max_slot = num_blocks_total * block_len
        slot_mapping = kv_cache_update_idx.to(torch.int64).reshape(-1)  # [B*S_tkg]
        is_sentinel = (slot_mapping < 0) | (slot_mapping >= max_slot)
        slot_mapping = torch.where(
            is_sentinel,
            torch.full_like(slot_mapping, max_slot - 1),
            slot_mapping,
        )

        block_indices = (slot_mapping // block_len).repeat(kv_heads)
        position_indices = (slot_mapping % block_len).repeat(kv_heads)
        head_indices = torch.arange(
            kv_heads, dtype=torch.long, device=K_cache.device
        ).repeat_interleave(slot_mapping.shape[0])

        # k, v: [B, kv_heads, S_tkg, d_head] → [kv_heads, B*S_tkg, d_head]
        k_flat = k.transpose(0, 1).reshape(-1, d_head).to(K_cache.dtype)
        v_flat = v.transpose(0, 1).reshape(-1, d_head).to(V_cache.dtype)

        # Sentinel slots were redirected to the harmless last cache slot above
        # (not slot 0), so their real K/V values write to a never-read target —
        # no need to zero them out (zeroing slot 0 corrupted the first token's
        # KV).
        if fp8_packed:
            # K_cache is the swizzled packed FP8 layout. Un-swizzle into a
            # standard [num_blocks, (kv_heads,) block_len, d_head] buffer,
            # scatter the new tokens with the same (block, head, position)
            # indices as the unpacked path, then re-swizzle and write back in
            # place. The scatter runs in the compute dtype to avoid fp8 fancy
            # indexing (unsupported on CPU); fp8→compute→fp8 is lossless since
            # k is already fp8-quantized.
            K_unpacked = _unswizzle_packed_k(K_cache).to(X.dtype)
            k_flat_c = k_flat.to(X.dtype)
            if V_cache.dim() == 4:
                K_unpacked.index_put_(
                    (block_indices, head_indices, position_indices), k_flat_c
                )
                V_cache.index_put_(
                    (block_indices, head_indices, position_indices), v_flat
                )
            else:
                K_unpacked.index_put_((block_indices, position_indices), k_flat_c)
                V_cache.index_put_((block_indices, position_indices), v_flat)
            K_cache.copy_(_swizzle_packed_k(K_unpacked.to(K_cache.dtype)))
        elif V_cache.dim() == 4:
            K_cache.index_put_((block_indices, head_indices, position_indices), k_flat)
            V_cache.index_put_((block_indices, head_indices, position_indices), v_flat)
        else:
            # 3D: [num_blocks, block_len, d_head] (kv_heads=1, pre-squeezed)
            K_cache.index_put_((block_indices, position_indices), k_flat)
            V_cache.index_put_((block_indices, position_indices), v_flat)
        K_out = V_out = None
    else:
        # No cache update: return new K/V tokens.
        # Use k.shape[0] (the local batch), NOT B: with attention DP, Stage 5
        # slices k/v to B_local, while Stage 7.5b restores B to DDP*B_local for
        # the output projection. K_new: [d_head, B_local*kv_heads, S_tkg]
        # (matches NKI kernel output).
        B_kv = k.shape[0]
        k_for_return = k.reshape(B_kv * kv_heads, S_tkg, d_head)
        K_out = k_for_return.permute(2, 0, 1).contiguous()
        # V_out: [B_kv, kv_heads, S_tkg, d_head]
        V_out = v

    # ================================================================
    # Stage 9: Output projection
    # ================================================================
    if W_out is not None:
        # attn_out: [B, q_heads, S_tkg, d_head] → [B*S_tkg, q_heads*d_head]
        attn_flat = attn_out.transpose(1, 2).reshape(B * S_tkg, q_heads * d_head)
        output = attn_flat @ W_out  # [B*S_tkg, H]
        if bias_out is not None:
            output = output + bias_out
    else:
        # Without projection: return [B, q_heads, d_head, S_tkg] (matches NKI kernel)
        output = attn_out.permute(0, 1, 3, 2).contiguous()

    # When update_cache=True the caches are written in place, so the new K/V
    # tokens are redundant — return only the attention output. The
    # update_cache=False path still returns the new tokens for the caller to
    # write into its cache.
    if update_cache:
        return output
    return output, K_out, V_out
