"""Fused decode layer: gated attention block + TP all-reduce + residual / norms + FP8 double_row MLP, in ONE kernel.

Why: an NKI kernel's SBUF dies when it returns, so the decode MLP (a pure weight stream, ~50 MB per core per layer)
could never start loading while attention runs. In one kernel the MLP gate-weight ring is issued FIRST, then the
attention block runs (its DMA queues are busy only ~65 % of its time at B=128), so the first ring slices land during
attention.

Per layer (B*S = T <= 128 tokens, LNC=2, TP ranks given by ``tp_groups``):
    attn_part = attention_block_tkg(X, ...)             # gated, output projection -> partial [T, H] (HBM)
    attn      = all_reduce_sum(attn_part, tp_groups)    # in-kernel collective (nki.collectives)
    h         = post_attention_norm(attn)               # centered RMSNorm (gamma = 1 + w, fp32), eps_post
    resid     = X + h                                   # fp32 add, returned as the new residual (bf16)
    m_in      = pre_ffn_norm(resid)                     # centered RMSNorm, eps_pre
    mlp_part  = mlp_tkg_row_dr_body(m_in, ..., ring)    # FP8 double_row MLP, partial [T, H]
Returns (mlp_part [1, T, H], resid [1, T, H], K_new, V_new). The model all-reduces mlp_part (as today).

The X input here is the layer input BEFORE the input norm (the attention block folds the input norm, rmsnorm_X).
"""

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
from nkilib.core.utils.common_types import QuantizationType
from nkilib.core.utils.kernel_helpers import get_program_sharding_info

from .attn_gate_tkg import attention_block_tkg as _gated_block
from .mlp_tkg_row_dr import mlp_tkg_row_dr_body, mlp_tkg_row_dr_prefetch

_P = 128


def _centered_rmsnorm_rows(dst, src, gamma_sb, T, H, eps):
    """dst[t, :] = src[t, :] * rsqrt(mean(src[t]^2) + eps) * gamma (fp32 math, rows on partitions)."""
    sq = nl.ndarray((_P, H), dtype=nl.float32, buffer=nl.sbuf)
    ssum = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(
        dst=sq[0:T, 0:H],
        op=nl.square,
        data=src[0:T, 0:H],
        reduce_op=nl.add,
        reduce_res=ssum[0:T, 0:1],
        reduce_cmd=nisa.reduce_cmd.reset_reduce,
    )
    rstd = nl.ndarray((_P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(
        dst=rstd[0:T, 0:1], op=nl.rsqrt, data=ssum[0:T, 0:1], scale=1.0 / H, bias=eps
    )
    nisa.scalar_tensor_tensor(
        dst=dst[0:T, 0:H],
        data=src[0:T, 0:H],
        op0=nl.multiply,
        operand0=rstd[0:T, 0:1],
        op1=nl.multiply,
        operand1=gamma_sb[0:T, 0:H],
    )


@nki.jit
def fused_decode_layer_kernel(
    X,
    W_qkv,
    W_gate_attn,
    W_out,
    K_cache,
    V_cache,
    active_blocks_table,
    attention_mask,
    cos,
    sin,
    k_scale,
    v_scale,
    rmsnorm_X_gamma,
    post_attn_gamma,
    pre_ffn_gamma,
    gate_w,
    up_w,
    down_w,
    gate_w_scale,
    up_w_scale,
    down_w_scale,
    softmax_scale: float = 1.0,
    qk_norm_eps: float = 1e-5,
    gate_dq: float = 1.0,
    eps_in: float = 1e-5,
    eps_post: float = 1e-8,
    eps_pre: float = 1e-5,
    tp_groups=None,
    prefetch: int = 4,
):
    """See module docstring. X: [B, S, H] bf16 (layer input, un-normed). Gammas: [1, H] fp32 (1 + w).

    ``tp_groups``: tuple of rank tuples for the attention all-reduce (None: TP1, no collective).
    ``prefetch``: number of MLP gate-ring slices (0.64 MB per core each) issued before the attention block; 0 = none
    (the MLP issues its ring itself, as unfused). Larger values make the compiler spill the slices around attention.
    """
    B, S, H = X.shape
    T = B * S
    I = gate_w.shape[1]
    _, n_prgs, prg_id = get_program_sharding_info()

    ring = (
        mlp_tkg_row_dr_prefetch(gate_w, I, H, n_pre=prefetch) if prefetch > 0 else None
    )

    attn_res = _gated_block(
        X=X,
        X_hidden_dim_actual=None,
        rmsnorm_X_enabled=True,
        rmsnorm_X_eps=eps_in,
        rmsnorm_X_gamma=rmsnorm_X_gamma,
        W_qkv=W_qkv,
        bias_qkv=None,
        quantization_type_qkv=QuantizationType.NONE,
        weight_dequant_scale_qkv=None,
        input_dequant_scale_qkv=None,
        rmsnorm_QK_pre_rope_enabled=True,
        rmsnorm_QK_pre_rope_eps=qk_norm_eps,
        rmsnorm_QK_pre_rope_W_Q=None,
        rmsnorm_QK_pre_rope_W_K=None,
        cos=cos,
        sin=sin,
        rope_contiguous_layout=True,
        rmsnorm_QK_post_rope_enabled=False,
        rmsnorm_QK_post_rope_eps=1e-6,
        rmsnorm_QK_post_rope_W_Q=None,
        rmsnorm_QK_post_rope_W_K=None,
        K_cache_transposed=False,
        active_blocks_table=active_blocks_table,
        K_cache=K_cache,
        V_cache=V_cache,
        attention_mask=attention_mask,
        sink=None,
        update_cache=False,
        kv_cache_update_idx=None,
        W_out=W_out,
        bias_out=None,
        quantization_type_out=QuantizationType.NONE,
        weight_dequant_scale_out=None,
        input_dequant_scale_out=None,
        transposed_out=False,
        out_in_sb=False,
        softmax_scale=softmax_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        fp8_packed=False,
        sbm=None,
        KVDP=1,
        KVDP_replica_group=None,
        pos_ids=None,
        swa_start_pos_ids=None,
        S_ctx=None,
        W_gate=W_gate_attn,
        W_gate_scale=None,
        gate_dq=gate_dq,
    )
    attn_part, K_new, V_new = (
        attn_res[0],
        attn_res[1],
        attn_res[2],
    )  # attn_part: [T, H] shared HBM

    # each core wrote its H half of the attention partial (H-sharded output projection): sync the cores
    nisa.core_barrier(data=attn_part, cores=(0, 1))
    # ---- TP all-reduce of the attention partial (in-kernel collective) ----
    if tp_groups is not None:
        attn_red = nl.ndarray((T, H), dtype=attn_part.dtype, buffer=nl.shared_hbm)
        ncc.all_reduce(
            srcs=[attn_part.reshape((T, H))],
            dsts=[attn_red],
            replica_group=ncc.ReplicaGroup([list(g) for g in tp_groups]),
            op=nl.add,
        )
    else:
        attn_red = attn_part.reshape((T, H))
    if tp_groups is not None:
        nisa.core_barrier(data=attn_red, cores=(0, 1))

    # ---- post-attention norm, residual add, pre-FFN norm (rows on partitions, fp32) ----
    a_sb = nl.ndarray((_P, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=a_sb[0:T, 0:H], src=attn_red)
    g_post = nl.ndarray((_P, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=g_post[0:T, 0:H], src=post_attn_gamma.ap(pattern=[[0, T], [1, H]], offset=0)
    )
    h_sb = nl.ndarray((_P, H), dtype=nl.float32, buffer=nl.sbuf)
    _centered_rmsnorm_rows(h_sb, a_sb, g_post, T, H, eps_post)
    x_sb = nl.ndarray((_P, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb[0:T, 0:H], src=X.reshape((T, H)))
    nisa.tensor_tensor(
        dst=h_sb[0:T, 0:H], data1=h_sb[0:T, 0:H], data2=x_sb[0:T, 0:H], op=nl.add
    )
    resid_bf = nl.ndarray((_P, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=resid_bf[0:T, 0:H], src=h_sb[0:T, 0:H])
    resid = nl.ndarray((1, T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    if prg_id == 0:
        nisa.dma_copy(dst=resid.reshape((T, H)), src=resid_bf[0:T, 0:H])
    nisa.core_barrier(data=resid, cores=(0, 1))
    # the MLP input is normed from the bf16 residual (as the unfused path: residual is stored bf16)
    r32 = nl.ndarray((_P, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=r32[0:T, 0:H], src=resid_bf[0:T, 0:H])
    g_pre = nl.ndarray((_P, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=g_pre[0:T, 0:H], src=pre_ffn_gamma.ap(pattern=[[0, T], [1, H]], offset=0)
    )
    m32 = nl.ndarray((_P, H), dtype=nl.float32, buffer=nl.sbuf)
    _centered_rmsnorm_rows(m32, r32, g_pre, T, H, eps_pre)
    m_bf = nl.ndarray((_P, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_copy(dst=m_bf[0:T, 0:H], src=m32[0:T, 0:H])
    m_in = nl.ndarray((1, T, H), dtype=nl.bfloat16, buffer=nl.private_hbm)
    nisa.dma_copy(dst=m_in.reshape((T, H)), src=m_bf[0:T, 0:H])

    mlp_part = mlp_tkg_row_dr_body(
        m_in, gate_w, up_w, down_w, gate_w_scale, up_w_scale, down_w_scale, ring=ring
    )
    return mlp_part, resid, K_new, V_new
