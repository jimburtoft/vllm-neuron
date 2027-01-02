# SPDX-License-Identifier: Apache-2.0
"""MXFP4 expert MLP for trn2 (no MX matmul on NeuronCore-v3): dequantize in SBUF, BF16 nc_matmul.

    y = relu(x @ W_up^T)^2 @ W_down^T          x [T, H] bf16, T <= 128

Weights use a kernel layout produced on the host by ``repack_mx`` (exact, lossless bit moves):

    q  uint8 [K, N/2] : contraction dim K on rows (SBUF partitions), output dim N packed along the row.
                        Within each 512-column chunk c, byte j of a row holds column 512c+j (low nibble)
                        and column 512c+256+j (high nibble).
    s  uint8 [K/32, N]: E8M0 scale of (32-row block of K, column).

For the up projection K = H, N = I. For the down projection K = I, N = H.

e2m1 nibble n: c = n & 7, sign = n >> 3, |v| = 0.5c + 0.5*max(c-4, 0) + max(c-6, 0)
(= {0, .5, 1, 1.5, 2, 3, 4, 6}). Scale 2^(s-127) is built exactly as the fp32 bit pattern s << 23.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import os as _os

# ERGO_NKI_NON_SSA=1: compile the top-level kernels with CompileConfig(non_ssa_legalization=True) (cc 2.28+ opt-in;
# steering nki.md#non-ssa-legalization). Default off until the A/B (task 048) says otherwise.
if _os.environ.get("ERGO_NKI_NON_SSA", "0") == "1":
    from nki.compiler import CompileConfig as _CC

    _jit = nki.jit(compile_config=_CC(non_ssa_legalization=True))
else:
    _jit = nki.jit

P = 128
NCHUNK = 512  # output columns per PSUM tile (one fp32 bank)
HALF = NCHUNK // 2


def _dequant_tile(dst, q_hbm, s_hbm, k0, n0, ncols_total):
    """dst: SBUF bf16 [P, NCHUNK] <- dequant(q_hbm[k0:k0+P, n0/2 : n0/2+HALF], s_hbm[k0/32 .. +4, n0:n0+NCHUNK])."""
    qu8 = nl.ndarray((P, HALF), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.dma_copy(dst=qu8, src=q_hbm[k0:k0 + P, n0 // 2:n0 // 2 + HALF])
    qi = nl.ndarray((P, HALF), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=qi, src=qu8)

    # Scale: rows k0..k0+127 use scale rows k0/32 .. k0/32+3, each broadcast over 32 partitions.
    su8 = nl.ndarray((P, NCHUNK), dtype=nl.uint8, buffer=nl.sbuf)
    g0 = k0 // 32
    for g in range(P // 32):
        nisa.dma_copy(
            dst=su8[g * 32:(g + 1) * 32, 0:NCHUNK],
            src=s_hbm.ap(pattern=[[0, 32], [1, NCHUNK]], offset=(g0 + g) * ncols_total + n0),
        )
    si = nl.ndarray((P, NCHUNK), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=si, src=su8)
    nisa.tensor_scalar(dst=si, data=si, op0=nl.left_shift, operand0=23)
    scale = si.view(nl.float32)  # exactly 2^(s-127)

    for half in range(2):
        n = nl.ndarray((P, HALF), dtype=nl.int32, buffer=nl.sbuf)
        if half == 0:
            nisa.tensor_scalar(dst=n, data=qi, op0=nl.bitwise_and, operand0=15)
        else:
            nisa.tensor_scalar(dst=n, data=qi, op0=nl.right_shift, operand0=4)
        c_i = nl.ndarray((P, HALF), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=c_i, data=n, op0=nl.bitwise_and, operand0=7)
        s_i = nl.ndarray((P, HALF), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=s_i, data=n, op0=nl.right_shift, operand0=3)
        c = nl.ndarray((P, HALF), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=c, src=c_i)
        sg = nl.ndarray((P, HALF), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=sg, src=s_i)
        # sign factor 1 - 2s
        nisa.tensor_scalar(dst=sg, data=sg, op0=nl.multiply, operand0=-2.0, op1=nl.add, operand1=1.0)
        # magnitude
        t1 = nl.ndarray((P, HALF), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=t1, data=c, op0=nl.subtract, operand0=4.0, op1=nl.maximum, operand1=0.0)
        t2 = nl.ndarray((P, HALF), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=t2, data=c, op0=nl.subtract, operand0=6.0, op1=nl.maximum, operand1=0.0)
        mag = nl.ndarray((P, HALF), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=mag, data1=c, data2=t1, op=nl.add)
        nisa.tensor_scalar(dst=mag, data=mag, op0=nl.multiply, operand0=0.5)
        nisa.tensor_tensor(dst=mag, data1=mag, data2=t2, op=nl.add)
        nisa.tensor_tensor(dst=mag, data1=mag, data2=sg, op=nl.multiply)
        nisa.tensor_tensor(
            dst=dst[0:P, half * HALF:(half + 1) * HALF],
            data1=mag,
            data2=scale[0:P, half * HALF:(half + 1) * HALF],
            op=nl.multiply,
        )


def _proj(out_sb, lhsT_tiles, q_hbm, s_hbm, K, N, T, act_relu2):
    """out_sb [T, N] (bf16) = act( lhs[T, K] @ W[K, N] ), lhsT_tiles: SBUF bf16 [P, K/P, T] (K on partitions)."""
    for nc in range(N // NCHUNK):
        ps = nl.ndarray((T, NCHUNK), dtype=nl.float32, buffer=nl.psum)
        for kt in range(K // P):
            w = nl.ndarray((P, NCHUNK), dtype=nl.bfloat16, buffer=nl.sbuf)
            _dequant_tile(w, q_hbm, s_hbm, kt * P, nc * NCHUNK, N)
            nisa.nc_matmul(dst=ps, stationary=lhsT_tiles[0:P, kt, 0:T], moving=w, accumulate=(kt > 0))
        if act_relu2:
            r = nl.ndarray((T, NCHUNK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=r, data=ps, op0=nl.maximum, operand0=0.0)
            nisa.tensor_tensor(dst=out_sb[0:T, nc * NCHUNK:(nc + 1) * NCHUNK], data1=r, data2=r, op=nl.multiply)
        else:
            nisa.tensor_copy(dst=out_sb[0:T, nc * NCHUNK:(nc + 1) * NCHUNK], src=ps)


@_jit
def mx_expert_mlp(x, up_q, up_s, dn_q, dn_s):
    """x [T, H] bf16; up_q [H, I/2] u8, up_s [H/32, I] u8; dn_q [I, H/2] u8, dn_s [I/32, H] u8 -> y [T, H] bf16."""
    T, H = x.shape
    I = up_s.shape[1]
    assert T <= P and H % NCHUNK == 0 and I % NCHUNK == 0 and H % P == 0 and I % P == 0
    y = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)

    # x^T tiles [P, H/P, T] (strided DMA; x is small)
    xT = nl.ndarray((P, H // P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    for kt in range(H // P):
        nisa.dma_copy(dst=xT[0:P, kt, 0:T], src=x.ap(pattern=[[1, P], [H, T]], offset=kt * P))

    h = nl.ndarray((T, I), dtype=nl.bfloat16, buffer=nl.sbuf)
    _proj(h, xT, up_q, up_s, H, I, T, act_relu2=True)

    # h^T tiles [P, I/P, T] via Tensor Engine transposes
    hT = nl.ndarray((P, I // P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    for it in range(I // P):
        tp = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=h[0:T, it * P:(it + 1) * P])
        nisa.tensor_copy(dst=hT[0:P, it, 0:T], src=tp)

    ysb = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    _proj(ysb, hT, dn_q, dn_s, I, H, T, act_relu2=False)
    nisa.dma_copy(dst=y, src=ysb)
    return y




# ----------------------------------------------------------------------------- v2: runtime loop over N chunks


def _dequant_tile_dyn(dst, q_hbm, s_hbm, k0, n_off, ncols_total):
    """As _dequant_tile, but the output-column offset ``n_off`` (elements, multiple of NCHUNK) is a runtime scalar."""
    qu8 = nl.ndarray((P, HALF), dtype=nl.uint8, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=qu8,
        src=q_hbm.ap(pattern=[[ncols_total // 2, P], [1, HALF]], offset=k0 * (ncols_total // 2),
                     scalar_offset=n_off // 2, indirect_dim=1),
    )
    qi = nl.ndarray((P, HALF), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=qi, src=qu8)
    su8 = nl.ndarray((P, NCHUNK), dtype=nl.uint8, buffer=nl.sbuf)
    g0 = k0 // 32
    for g in range(P // 32):
        nisa.dma_copy(
            dst=su8[g * 32:(g + 1) * 32, 0:NCHUNK],
            src=s_hbm.ap(pattern=[[0, 32], [1, NCHUNK]], offset=(g0 + g) * ncols_total,
                         scalar_offset=n_off, indirect_dim=1),
        )
    si = nl.ndarray((P, NCHUNK), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=si, src=su8)
    nisa.tensor_scalar(dst=si, data=si, op0=nl.left_shift, operand0=23)
    scale = si.view(nl.float32)
    for half in range(2):
        n = nl.ndarray((P, HALF), dtype=nl.int32, buffer=nl.sbuf)
        if half == 0:
            nisa.tensor_scalar(dst=n, data=qi, op0=nl.bitwise_and, operand0=15)
        else:
            nisa.tensor_scalar(dst=n, data=qi, op0=nl.right_shift, operand0=4)
        c_i = nl.ndarray((P, HALF), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=c_i, data=n, op0=nl.bitwise_and, operand0=7)
        s_i = nl.ndarray((P, HALF), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=s_i, data=n, op0=nl.right_shift, operand0=3)
        c = nl.ndarray((P, HALF), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=c, src=c_i)
        sg = nl.ndarray((P, HALF), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=sg, src=s_i)
        nisa.tensor_scalar(dst=sg, data=sg, op0=nl.multiply, operand0=-2.0, op1=nl.add, operand1=1.0)
        t1 = nl.ndarray((P, HALF), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=t1, data=c, op0=nl.subtract, operand0=4.0, op1=nl.maximum, operand1=0.0)
        t2 = nl.ndarray((P, HALF), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=t2, data=c, op0=nl.subtract, operand0=6.0, op1=nl.maximum, operand1=0.0)
        mag = nl.ndarray((P, HALF), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=mag, data1=c, data2=t1, op=nl.add)
        nisa.tensor_scalar(dst=mag, data=mag, op0=nl.multiply, operand0=0.5)
        nisa.tensor_tensor(dst=mag, data1=mag, data2=t2, op=nl.add)
        nisa.tensor_tensor(dst=mag, data1=mag, data2=sg, op=nl.multiply)
        nisa.tensor_tensor(dst=dst[0:P, half * HALF:(half + 1) * HALF], data1=mag,
                           data2=scale[0:P, half * HALF:(half + 1) * HALF], op=nl.multiply)


def _proj_dyn(out_hbm, lhsT_tiles, q_hbm, s_hbm, K, N, T, act_relu2):
    """out_hbm [T, N] (bf16, HBM) = act(lhs @ W); runtime loop over N/NCHUNK output chunks."""

    def body(i):
        n_off = i * NCHUNK
        ps = nl.ndarray((T, NCHUNK), dtype=nl.float32, buffer=nl.psum)
        for kt in range(K // P):
            w = nl.ndarray((P, NCHUNK), dtype=nl.bfloat16, buffer=nl.sbuf)
            _dequant_tile_dyn(w, q_hbm, s_hbm, kt * P, n_off, N)
            nisa.nc_matmul(dst=ps, stationary=lhsT_tiles[0:P, kt, 0:T], moving=w, accumulate=(kt > 0))
        o = nl.ndarray((T, NCHUNK), dtype=nl.bfloat16, buffer=nl.sbuf)
        if act_relu2:
            r = nl.ndarray((T, NCHUNK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=r, data=ps, op0=nl.maximum, operand0=0.0)
            nisa.tensor_tensor(dst=o, data1=r, data2=r, op=nl.multiply)
        else:
            nisa.tensor_copy(dst=o, src=ps)
        nisa.dma_copy(dst=out_hbm.ap(pattern=[[N, T], [1, NCHUNK]], offset=0, scalar_offset=n_off, indirect_dim=1),
                      src=o)

    nl.fori_loop(0, N // NCHUNK, body)


@_jit
def mx_expert_mlp_v2(x, up_q, up_s, dn_q, dn_s):
    """Same contract as mx_expert_mlp; output-chunk loops are runtime loops (far fewer instructions)."""
    T, H = x.shape
    I = up_s.shape[1]
    assert T <= P and H % NCHUNK == 0 and I % NCHUNK == 0 and H % P == 0 and I % P == 0
    y = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    h_hbm = nl.ndarray((T, I), dtype=nl.bfloat16, buffer=nl.hbm)

    xT = nl.ndarray((P, H // P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    for kt in range(H // P):
        nisa.dma_copy(dst=xT[0:P, kt, 0:T], src=x.ap(pattern=[[1, P], [H, T]], offset=kt * P))
    _proj_dyn(h_hbm, xT, up_q, up_s, H, I, T, act_relu2=True)

    hT = nl.ndarray((P, I // P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    for it in range(I // P):
        nisa.dma_copy(dst=hT[0:P, it, 0:T], src=h_hbm.ap(pattern=[[1, P], [I, T]], offset=it * P))
    _proj_dyn(y, hT, dn_q, dn_s, I, H, T, act_relu2=False)
    return y


# ----------------------------------------------------------------------------- host side (torch)


def repack_mx(q, s):
    """Release layout (out, in): q u8 [OUT, IN/2] (low nibble = even in), s u8 [OUT, IN/32]
    -> kernel layout: q' u8 [IN, OUT/2] (per 512-col chunk: byte j = col j | col j+256 << 4), s' u8 [IN/32, OUT].
    Works on leading batch dims (experts)."""
    import torch

    *lead, out_dim, half = q.shape
    codes = torch.stack([q & 15, q >> 4], dim=-1).reshape(*lead, out_dim, half * 2)  # [.., OUT, IN]
    codes = codes.transpose(-1, -2).contiguous()  # [.., IN, OUT]
    in_dim = codes.shape[-2]
    assert out_dim % NCHUNK == 0
    c = codes.reshape(*lead, in_dim, out_dim // NCHUNK, 2, HALF)
    packed = (c[..., 0, :] | (c[..., 1, :] << 4)).reshape(*lead, in_dim, out_dim // 2).contiguous()
    return packed.to(torch.uint8), s.transpose(-1, -2).contiguous()


def ref_dequant_release(q, s):
    """Release layout -> float32 [OUT, IN] (reference)."""
    import torch

    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
    *lead, out_dim, half = q.shape
    v = e2m1[torch.stack([q & 15, q >> 4], -1).long()].reshape(*lead, out_dim, s.shape[-1], 32)
    return (v * torch.exp2(s.float() - 127.0).unsqueeze(-1)).reshape(*lead, out_dim, half * 2)


def ref_expert(x, up_q, up_s, dn_q, dn_s):
    """Reference on release-layout weights (fp32 math, bf16 h like the kernel)."""
    import torch

    wu = ref_dequant_release(up_q, up_s)  # [I, H]
    wd = ref_dequant_release(dn_q, dn_s)  # [H, I]
    h = torch.relu(x.float() @ wu.t()) ** 2
    h = h.to(torch.bfloat16).float()
    return (h @ wd.t()).to(torch.bfloat16)


def ref_kernel_layout_expert(x, up_q, up_s, dn_q, dn_s):
    """Torch twin of mx_expert_mlp on the kernel layout (CPU mode). Same math as the kernel."""
    import torch

    def deq(q, s):  # q [K, N/2], s [K/32, N] -> [K, N]
        e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                            device=q.device)
        Kd = q.shape[0]
        qi = q.to(torch.int64) & 255
        lo, hi = e2m1[qi & 15], e2m1[qi >> 4]
        w = torch.stack([lo.reshape(Kd, -1, HALF), hi.reshape(Kd, -1, HALF)], 2).reshape(Kd, -1)
        return w * torch.exp2(s.float() - 127.0).repeat_interleave(32, 0)

    h = torch.relu(x.float() @ deq(up_q, up_s)) ** 2
    h = h.to(torch.bfloat16).float()
    return (h @ deq(dn_q, dn_s)).to(torch.bfloat16)


# ----------------------------------------------------------------------------- v3: GpSimd TensorDequantize (x8 records)
#
# Layout (per projection, contraction K, output N; host: repack_x8):
#   rec u8 [K/8, (N/512) * 2560]: row kp = 128*kt + p (kt = K/1024 supertile, p = SBUF partition).
#     Chunk nc (512 output columns) = 128 records of 20 bytes; record r, lane b -> output column n = 512 nc + 4 r + b.
#     Word 0 byte b: scale byte 4*(e - 127 - off[n]) mod 256; words 1..4 byte b: codes of passes j = 2w, 2w+1
#     (low, high nibble) of W[k = 1024 kt + 8 p + j, n]. The 8 codes of a lane share one MX block (32 | 8p+j).
#   fac f32 [1, N]: 2^off[n]  (per-column offset, so every block's shift fits the exact window [-13, 13]).
# TensorDequantize group 8 writes pass j of lane (r, b) to fp8 byte 32 r + 4 j + b: the matmul of pass j reads
# moving columns c = 4 r + b with an access pattern (offset 4 j, strides 32 / 1).

X8_REC = 20
X8_PER_CHUNK = NCHUNK // 4  # 128 records per 512 columns
X8_ROW = X8_PER_CHUNK * X8_REC  # 2560 bytes per row per chunk


def _dequant_x8(dst, src):
    """GpSimd TensorDequantize group 8 (E2M1 -> float8_e5m2 + per-lane scale). Unnamed (callable many times)."""
    from nki.compiler._builtins import get_backend
    from nki.experimental._dequantize import _make_simulate_fn
    from nki.experimental._sync_type import sync_type
    from nki.language.tensor import tensor_ap_view

    n_par = src.shape[0]
    asm_bytes = (
        "7B_10_00_00_"
        "{events:NEURON_ISA_TBP_EVENTS:DATAPATH}_"
        "{srcs[0]:NEURON_ISA_TPB_TENSOR3D}_"
        "00_00_00_00_"
        f"09_09_{n_par:02X}_01_08_"
        "00_00_00_00_00_00_00_"
        "{dsts[0]:NEURON_ISA_TPB_TENSOR3D}_"
        "00_00_00_00"
    )
    get_backend().inline_asm_bytes(
        asm_bytes=asm_bytes,
        sync_type=sync_type.datapath,
        engine=nisa.engine.gpsimd,
        latency_ns=100,
        mem_reads=[tensor_ap_view(src.view(nl.uint32))],
        mem_writes=[tensor_ap_view(dst.view(nl.uint32))],
        scalars=[],
        callee_attrs="",
        simulate_fn=_make_simulate_fn(1, 8),
        name=None,
    )


def _x_to_passT(dstT, src_sb, T, K):
    """dstT [P, K/1024, 8, T] bf16 <- transpose of src_sb [T, K] with k = 1024 kt + 8 p + j (Tensor Engine)."""
    for kt in range(K // 1024):
        for j in range(8):
            tp = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=src_sb.ap(pattern=[[K, T], [8, P]], offset=kt * 1024 + j))
            nisa.tensor_copy(dst=dstT[0:P, kt, j, 0:T], src=tp)


def _proj_x8(out_hbm, xT, rec, fac, K, N, T, act_relu2):
    """out_hbm [T, N] bf16 = act((x @ W) * fac); runtime loop over 512-column chunks."""
    row_bytes = (N // NCHUNK) * X8_ROW

    def body(i):
        ps = nl.ndarray((T, NCHUNK), dtype=nl.float32, buffer=nl.psum)
        for kt in range(K // 1024):
            src = nl.ndarray((P, X8_ROW), dtype=nl.uint8, buffer=nl.sbuf)
            nisa.dma_copy(dst=src, src=rec.ap(pattern=[[row_bytes, P], [1, X8_ROW]], offset=kt * P * row_bytes,
                                              scalar_offset=i * X8_ROW, indirect_dim=1))
            w8 = nl.ndarray((P, 8 * NCHUNK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            _dequant_x8(w8, src)
            for j in range(8):
                nisa.nc_matmul(dst=ps, stationary=xT[0:P, kt, j, 0:T],
                               moving=w8.ap(pattern=[[8 * NCHUNK, P], [32, X8_PER_CHUNK], [1, 4]], offset=4 * j),
                               accumulate=(kt > 0 or j > 0))
        f = nl.ndarray((T, NCHUNK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=f, src=fac.ap(pattern=[[0, T], [1, NCHUNK]], offset=0, scalar_offset=i * NCHUNK, indirect_dim=1))
        o32 = nl.ndarray((T, NCHUNK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=o32, data1=ps, data2=f, op=nl.multiply)
        o = nl.ndarray((T, NCHUNK), dtype=nl.bfloat16, buffer=nl.sbuf)
        if act_relu2:
            nisa.tensor_scalar(dst=o32, data=o32, op0=nl.maximum, operand0=0.0)
            nisa.tensor_tensor(dst=o, data1=o32, data2=o32, op=nl.multiply)
        else:
            nisa.tensor_copy(dst=o, src=o32)
        nisa.dma_copy(dst=out_hbm.ap(pattern=[[N, T], [1, NCHUNK]], offset=0, scalar_offset=i * NCHUNK, indirect_dim=1),
                      src=o)

    nl.fori_loop(0, N // NCHUNK, body)


@_jit
def mx_expert_mlp_v3(x, up_rec, up_fac, dn_rec, dn_fac):
    """x [T, H] bf16; up_rec u8 [H/8, (I/512)*2560], up_fac f32 [1, I]; dn_rec u8 [I/8, (H/512)*2560],
    dn_fac f32 [1, H] (from repack_x8) -> y [T, H] bf16."""
    T, H = x.shape
    I = up_fac.shape[1]
    assert T <= P and H % 1024 == 0 and I % 1024 == 0
    y = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    h_hbm = nl.ndarray((T, I), dtype=nl.bfloat16, buffer=nl.hbm)

    x_sb = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    xT = nl.ndarray((P, H // 1024, 8, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    _x_to_passT(xT, x_sb, T, H)
    _proj_x8(h_hbm, xT, up_rec, up_fac, H, I, T, act_relu2=True)

    h_sb = nl.ndarray((T, I), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=h_sb, src=h_hbm)
    hT = nl.ndarray((P, I // 1024, 8, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    _x_to_passT(hT, h_sb, T, I)
    _proj_x8(y, hT, dn_rec, dn_fac, I, H, T, act_relu2=False)
    return y


def repack_x8(q, s):
    """Release layout q u8 [..., OUT=N, IN/2] (low nibble = even in), s u8 [..., N, IN/32]
    -> (rec u8 [..., K/8, (N/512)*2560], fac f32 [..., 1, N]) for mx_expert_mlp_v3. Exact; raises if a column's
    nonzero MX scales span more than 26 binades."""
    import torch

    *lead, N, half = q.shape
    K = half * 2
    assert K % 1024 == 0 and N % NCHUNK == 0
    codes = torch.stack([q & 15, q >> 4], dim=-1).reshape(*lead, N, K)  # [.., N, K]
    nz_blk = (codes.reshape(*lead, N, K // 32, 32) & 7).ne(0).any(-1)  # [.., N, K/32]
    e = s.to(torch.int32)
    big = torch.where(nz_blk, e, torch.full_like(e, -1)).amax(-1)  # [.., N]
    off = torch.where(big >= 0, big - 140, torch.zeros_like(big))  # max shift 13
    shift = e - 127 - off.unsqueeze(-1)  # [.., N, K/32]
    bad = nz_blk & ((shift < -13) | (shift > 13))
    if bool(bad.any()):
        raise ValueError("MX scales of a column span more than 26 binades; x8 records would not be exact")
    shift = torch.where(nz_blk, shift, torch.zeros_like(shift))
    sbyte = ((4 * shift) % 256).to(torch.uint8)  # [.., N, K/32]

    KT, NC = K // 1024, N // NCHUNK
    # codes [.., N, K] -> [.., KT, p, j, NC, r, b]
    c = codes.transpose(-1, -2).reshape(*lead, KT, P, 8, NC, X8_PER_CHUNK, 4)
    lo = c[..., 0::2, :, :, :]  # j even -> [.., KT, p, 4(w), NC, r, b]
    hi = c[..., 1::2, :, :, :]
    data = (lo | (hi << 4)).to(torch.uint8)
    data = data.permute(*range(len(lead)), len(lead) + 0, len(lead) + 1, len(lead) + 3, len(lead) + 4,
                        len(lead) + 2, len(lead) + 5)  # [.., KT, p, NC, r, w, b]
    # scale byte per (kt, p, n): block = 32 kt + p // 4
    sb = sbyte.transpose(-1, -2)  # [.., K/32, N]
    blk = (torch.arange(KT).unsqueeze(1) * 32 + torch.arange(P).unsqueeze(0) // 4).reshape(-1)  # [KT*P]
    sbk = sb.index_select(-2, blk).reshape(*lead, KT, P, NC, X8_PER_CHUNK, 1, 4)
    rec = torch.cat([sbk, data], dim=-2)  # [.., KT, p, NC, r, 5, 4]
    rec = rec.reshape(*lead, KT * P, NC * X8_ROW).contiguous()
    fac = torch.exp2(off.to(torch.float32)).unsqueeze(-2).contiguous()  # [.., 1, N]
    return rec, fac


def ref_x8_expert_masked(x, up_rec, up_fac, dn_rec, dn_fac, m):
    """ref_x8_expert with a [T, 1] 0/1 row mask applied to relu(x W_up) before squaring (as the pair kernel)."""
    import torch

    h = torch.relu(x.float() @ _ref_deq_x8(up_rec, up_fac)) * m
    h = (h * h).to(torch.bfloat16).float()
    return (h @ _ref_deq_x8(dn_rec, dn_fac)).float()


def _ref_deq_x8(rec, fac):
    """x8 records -> W [K, N] fp32 (as ref_x8_expert)."""
    import torch

    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                        device=rec.device)
    rows, nb = rec.shape
    KT, NC = rows // P, nb // X8_ROW
    r = rec.reshape(KT, P, NC, X8_PER_CHUNK, 5, 4).to(torch.int64)
    sh = r[..., 0, :]
    sh = torch.where(sh >= 128, sh - 256, sh) // 4
    d = r[..., 1:, :]
    lo, hi = e2m1[d & 15], e2m1[d >> 4]
    v = torch.stack([lo, hi], dim=-2).reshape(KT, P, NC, X8_PER_CHUNK, 8, 4)
    v = v * torch.exp2(sh.float()).unsqueeze(-2)
    W = v.permute(0, 1, 4, 2, 3, 5).reshape(KT * P * 8, NC * X8_PER_CHUNK * 4)
    return W * fac.reshape(1, -1)


def ref_x8_expert(x, up_rec, up_fac, dn_rec, dn_fac):
    """Torch twin of mx_expert_mlp_v3 (CPU mode): decode records, matmul in fp32, bf16 h."""
    import torch

    def deq(rec, fac):  # -> [K, N] fp32
        e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                            device=rec.device)
        rows, nb = rec.shape
        KT, NC = rows // P, nb // X8_ROW
        r = rec.reshape(KT, P, NC, X8_PER_CHUNK, 5, 4).to(torch.int64)
        sh = r[..., 0, :]
        sh = torch.where(sh >= 128, sh - 256, sh) // 4  # [KT,P,NC,R,4]
        d = r[..., 1:, :]  # [KT,P,NC,R,4w,4b]
        lo, hi = e2m1[d & 15], e2m1[d >> 4]
        v = torch.stack([lo, hi], dim=-2).reshape(KT, P, NC, X8_PER_CHUNK, 8, 4)  # j = 2w + (hi)
        v = v * torch.exp2(sh.float()).unsqueeze(-2)
        W = v.permute(0, 1, 4, 2, 3, 5).reshape(KT * P * 8, NC * X8_PER_CHUNK * 4)  # k = 1024kt+8p+j, n
        return W * fac.reshape(1, -1)

    h = torch.relu(x.float() @ deq(up_rec, up_fac)) ** 2
    h = h.to(torch.bfloat16).float()
    return (h @ deq(dn_rec, dn_fac)).to(torch.bfloat16)


# ----------------------------------------------------------------------------- v4: all local experts, routed only, LNC split
#
# One launch per MoE layer. ids [NPROG, EH] int32: per physical core, the local expert slots it computes (routed
# experts first); cnt [NPROG, 1] int32: how many. Core p loops over ids[p, 0:cnt[p]]. Output y [E_L, T, H] bf16:
# slots that are not routed are left unwritten (the caller masks them with the affinity).


def _proj_x8_e(out_hbm, out_base, xT, rec, rec_base, fac, fac_base, K, N, T, act_relu2):
    """As _proj_x8 for one expert; *_base are runtime element offsets (NkiScalar) into the stacked tensors."""
    row_bytes = (N // NCHUNK) * X8_ROW

    def body(c):
        ps = nl.ndarray((T, NCHUNK), dtype=nl.float32, buffer=nl.psum)
        for kt in range(K // 1024):
            src = nl.ndarray((P, X8_ROW), dtype=nl.uint8, buffer=nl.sbuf)
            nisa.dma_copy(dst=src, src=rec.ap(pattern=[[row_bytes, P], [1, X8_ROW]], offset=kt * P * row_bytes,
                                              scalar_offset=rec_base + c * X8_ROW, indirect_dim=1))
            w8 = nl.ndarray((P, 8 * NCHUNK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            _dequant_x8(w8, src)
            for j in range(8):
                nisa.nc_matmul(dst=ps, stationary=xT[0:P, kt, j, 0:T],
                               moving=w8.ap(pattern=[[8 * NCHUNK, P], [32, X8_PER_CHUNK], [1, 4]], offset=4 * j),
                               accumulate=(kt > 0 or j > 0))
        f = nl.ndarray((T, NCHUNK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=f, src=fac.ap(pattern=[[0, T], [1, NCHUNK]], offset=0, scalar_offset=fac_base + c * NCHUNK,
                                        indirect_dim=1))
        o32 = nl.ndarray((T, NCHUNK), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=o32, data1=ps, data2=f, op=nl.multiply)
        o = nl.ndarray((T, NCHUNK), dtype=nl.bfloat16, buffer=nl.sbuf)
        if act_relu2:
            nisa.tensor_scalar(dst=o32, data=o32, op0=nl.maximum, operand0=0.0)
            nisa.tensor_tensor(dst=o, data1=o32, data2=o32, op=nl.multiply)
        else:
            nisa.tensor_copy(dst=o, src=o32)
        nisa.dma_copy(dst=out_hbm.ap(pattern=[[N, T], [1, NCHUNK]], offset=0, scalar_offset=out_base + c * NCHUNK,
                                     indirect_dim=1), src=o)

    nl.fori_loop(0, N // NCHUNK, body)


@_jit
def mx_moe_experts_v4(x, up_rec, up_fac, dn_rec, dn_fac, ids, cnt):
    """x [T, H] bf16; up_rec u8 [E_L, H/8, (I/512)*2560], up_fac f32 [E_L, 1, I]; dn_rec u8 [E_L, I/8, (H/512)*2560],
    dn_fac f32 [E_L, 1, H]; ids i32 [NPROG, EH]; cnt i32 [NPROG, 1] -> y [E_L, T, H] bf16 (routed slots only)."""
    T, H = x.shape
    E_L = up_rec.shape[0]
    I = up_fac.shape[2]
    EH = ids.shape[1]
    assert T <= P and H % 1024 == 0 and I % 1024 == 0
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    y = nl.ndarray((E_L, T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    nprog = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    # per-program h scratch (the physical cores of an LNC must not share it)
    h_all = nl.ndarray((nprog, T * I), dtype=nl.bfloat16, buffer=nl.shared_hbm)

    up_stride = up_rec.shape[1] * up_rec.shape[2]
    dn_stride = dn_rec.shape[1] * dn_rec.shape[2]
    # flat 2D views [1, total] so a runtime element offset addresses any expert
    up_rec = up_rec.reshape((1, E_L * up_stride))
    dn_rec = dn_rec.reshape((1, E_L * dn_stride))
    up_fac = up_fac.reshape((1, E_L * I))
    dn_fac = dn_fac.reshape((1, E_L * H))
    y_flat = y.reshape((1, E_L * T * H))

    x_sb = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    xT = nl.ndarray((P, H // 1024, 8, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    _x_to_passT(xT, x_sb, T, H)

    ids_sb = nl.ndarray((1, EH), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ids_sb, src=ids[pid:pid + 1, 0:EH])
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=cnt[pid:pid + 1, 0:1])
    n = nisa.scalar_load(cnt_sb)

    def body_e(i):
        e_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=e_sb, src=ids_sb.ap(pattern=[[EH, 1], [1, 1]], offset=0, scalar_offset=i, indirect_dim=1))
        e = nisa.scalar_load(e_sb)
        h_row = h_all[pid:pid + 1, 0:T * I]
        _proj_x8_e(h_row, 0, xT, up_rec, e * up_stride, up_fac, e * I, H, I, T, act_relu2=True)
        h_sb = nl.ndarray((T, I), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=h_sb, src=h_row.reshape((T, I)))
        hT = nl.ndarray((P, I // 1024, 8, T), dtype=nl.bfloat16, buffer=nl.sbuf)
        _x_to_passT(hT, h_sb, T, I)
        _proj_x8_e(y_flat, e * (T * H), hT, dn_rec, e * dn_stride, dn_fac, e * H, I, H, T, act_relu2=False)

    nl.fori_loop(0, n, body_e)
    return y


def split_routed(mask_local, nprog):
    """mask_local bool [E_L] (expert has >= 1 routed token) -> ids i32 [nprog, ceil(E_L/nprog)], cnt i32 [nprog, 1].

    Routed experts first (stable), dealt round-robin over the programs. Every program gets the SAME trip count
    (ceil(n / nprog)): the kernel's runtime loop synchronizes the physical cores each iteration, and unequal counts
    deadlock. A program with fewer routed experts repeats routed expert ids[0, 0] (same values, same output rows).
    Torch, device-friendly (no host sync).
    """
    import torch

    E_L = mask_local.shape[0]
    eh = (E_L + nprog - 1) // nprog
    order = torch.argsort((~mask_local).to(torch.int32), stable=True).to(torch.int32)  # routed first
    pad = eh * nprog - E_L
    if pad:
        order = torch.cat([order, order[:1].expand(pad)])
    n = mask_local.to(torch.int32).sum()
    slot = torch.arange(eh * nprog, device=order.device, dtype=torch.int32)
    order = torch.where(slot < n, order, order[:1].expand(eh * nprog))  # unrouted slots -> first routed id
    ids = order.reshape(eh, nprog).t().contiguous()
    per = (n + nprog - 1) // nprog
    cnt = per.reshape(1, 1).expand(nprog, 1).to(torch.int32).contiguous()
    return ids, cnt


def ref_x8_moe(x, up_rec, up_fac, dn_rec, dn_fac, ids, cnt, dtype=None):
    """Torch twin of mx_moe_experts_v4/v5 (unrouted slots are zero here)."""
    import torch

    E_L = up_rec.shape[0]
    y = torch.zeros(E_L, x.shape[0], x.shape[1], dtype=dtype or torch.bfloat16, device=x.device)
    for p in range(ids.shape[0]):
        for i in range(int(cnt[p, 0])):
            e = int(ids[p, i])
            y[e] = ref_x8_expert(x, up_rec[e], up_fac[e], dn_rec[e], dn_fac[e]).to(y.dtype)
    return y


# ----------------------------------------------------------------------------- v5: v4 with few registers
#
# Static chunk loops (only the routed-expert loop is dynamic), per-expert base offsets precomputed on the host side
# (offs [NPROG, EH, 5] int32: up_rec, up_fac, dn_rec, dn_fac, y element offsets) and passed as 1x1 SBUF tensors to
# scalar_offset, trip count in a VirtualRegister. Keeps live registers per call O(1) so 63 inlined calls compile.

_OFF_UP, _OFF_UPF, _OFF_DN, _OFF_DNF, _OFF_Y = range(5)
import os as _os

_HWDGE = _os.environ.get("ERGO_MX_HWDGE", "0") == "1"  # weight-record DMAs on hardware DGE (frees GpSimd)


def _rows(T, n, dtype):
    """SBUF [T, n] tile. T < 128: a full 128-partition allocation sliced to T rows, so every such tile starts at
    partition 0 (NCC_IBIR297: two SBUF operands of one instruction need the same base partition). T == 128: unchanged."""
    if T < P:
        return nl.ndarray((P, n), dtype=dtype, buffer=nl.sbuf)[0:T, 0:n]
    return nl.ndarray((T, n), dtype=dtype, buffer=nl.sbuf)


def _proj_x8_static(out_hbm, out_off, xT, rec, rec_off, fac, fac_off, K, N, T, act_relu2, xT8=None, xsc=None,
                    out_hs=None, row_scale=None, acc_hbm=None, acc_base=0, acc_sb=None):
    """out_hbm [1, *] flat; *_off: SBUF [1, 1] int32 tensors with the expert's element base offsets.

    xT8 (optional, float8_e4m3 [P, K/1024, 8, T]) + xsc (f32 [T, 1] per-token dequant scale): fp8 activations and
    double_row matmuls (passes j, j+1 contracted in one instruction)."""
    row_bytes = (N // NCHUNK) * X8_ROW
    _kw = {"dge_mode": nisa.dge_mode.hwdge} if _HWDGE else {}
    for c in range(N // NCHUNK):
        ps = nl.ndarray((T, NCHUNK), dtype=nl.float32, buffer=nl.psum)
        for kt in range(K // 1024):
            src = nl.ndarray((P, X8_ROW), dtype=nl.uint8, buffer=nl.sbuf)
            _kw = {"dge_mode": nisa.dge_mode.hwdge} if _HWDGE else {}
            nisa.dma_copy(dst=src, src=rec.ap(pattern=[[row_bytes, P], [1, X8_ROW]],
                                              offset=kt * P * row_bytes + c * X8_ROW,
                                              scalar_offset=rec_off, indirect_dim=1), **_kw)
            w8 = nl.ndarray((P, 8 * NCHUNK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            _dequant_x8(w8, src)
            if xT8 is None:
                for j in range(8):
                    nisa.nc_matmul(dst=ps, stationary=xT[0:P, kt, j, 0:T],
                                   moving=w8.ap(pattern=[[8 * NCHUNK, P], [32, X8_PER_CHUNK], [1, 4]], offset=4 * j),
                                   accumulate=(kt > 0 or j > 0))
            else:
                # pair passes (jj, jj + 4): their fp8 columns are 16 bytes apart (double_row needs Size % 16 == 0)
                for jj in range(4):
                    TP = xT8.shape[3]
                    nisa.nc_matmul(dst=ps, stationary=xT8.ap(pattern=[[(K // 1024) * 8 * TP, P], [4 * TP, 2], [1, T]],
                                                             offset=(kt * 8 + jj) * TP),
                                   moving=w8.ap(pattern=[[8 * NCHUNK, P], [16, 2], [32, X8_PER_CHUNK], [1, 4]],
                                                offset=4 * jj),
                                   accumulate=(kt > 0 or jj > 0), perf_mode=nisa.matmul_perf_mode.double_row)
        f = _rows(T, NCHUNK, nl.float32)
        nisa.dma_copy(dst=f, src=fac.ap(pattern=[[0, T], [1, NCHUNK]], offset=c * NCHUNK, scalar_offset=fac_off,
                                        indirect_dim=1), **_kw)
        o32 = _rows(T, NCHUNK, nl.float32)
        nisa.tensor_tensor(dst=o32, data1=ps, data2=f, op=nl.multiply)
        if xsc is not None:
            nisa.tensor_scalar(dst=o32, data=o32, op0=nl.multiply, operand0=xsc)
        if acc_sb is not None:
            # accumulate in an SBUF fp32 [T, N] tile (down projection only; no HBM read inside the runtime loop)
            sl = acc_sb[0:T, c * NCHUNK:(c + 1) * NCHUNK]
            nisa.tensor_tensor(dst=sl, data1=sl, data2=o32, op=nl.add)
            continue
        o = _rows(T, NCHUNK, (acc_hbm if acc_hbm is not None else out_hbm).dtype)
        if act_relu2:
            nisa.tensor_scalar(dst=o32, data=o32, op0=nl.maximum, operand0=0.0)
            if row_scale is not None:  # [T, 1] 0/1 row mask: rows of other experts' pairs -> h = 0
                nisa.tensor_scalar(dst=o32, data=o32, op0=nl.multiply, operand0=row_scale)
            nisa.tensor_tensor(dst=o, data1=o32, data2=o32, op=nl.multiply)
        else:
            nisa.tensor_copy(dst=o, src=o32)
        if acc_hbm is not None:
            # accumulate into the shared H-split output [NS, T, Hs] (fp32): DMA-engine add (read-modify-write)
            hs, _ = out_hs
            col = c * NCHUNK
            dst = acc_hbm.ap(pattern=[[hs, T], [1, NCHUNK]], offset=acc_base + (col // hs) * T * hs + col % hs)
            nisa.dma_compute(dst=dst, srcs=[dst, o], reduce_op=nl.add)
        elif out_off is None:
            nisa.dma_copy(dst=out_hbm.ap(pattern=[[N, T], [1, NCHUNK]], offset=c * NCHUNK), src=o)
        elif out_hs is not None:
            # H-split output [NS, rows, T, Hs]: column chunk c goes to shard (c * 512) // Hs at column (c * 512) % Hs;
            # out_off = slot * T * Hs
            hs, shard_stride = out_hs
            col = c * NCHUNK
            nisa.dma_copy(dst=out_hbm.ap(pattern=[[hs, T], [1, NCHUNK]], offset=(col // hs) * shard_stride + col % hs,
                                         scalar_offset=out_off, indirect_dim=1), src=o, **_kw)
        else:
            nisa.dma_copy(dst=out_hbm.ap(pattern=[[N, T], [1, NCHUNK]], offset=c * NCHUNK, scalar_offset=out_off,
                                         indirect_dim=1), src=o, **_kw)


def _proj_x8_kouter(out_hbm, out_off, xT, rec, rec_off, fac, fac_off, K, N, T, act_relu2):
    """_proj_x8_static with the K-tile loop outermost and up to 8 PSUM banks live (one per 512-col chunk), so each
    stationary pass tile xT[:, kt, j] is loaded once per (kt, j) and reused across NB chunks (LDWEIGHTS / NB)."""
    row_bytes = (N // NCHUNK) * X8_ROW
    NC = N // NCHUNK
    NB = min(NC, int(_os.environ.get("ERGO_MX_NBANK", "4")))
    for c0 in range(0, NC, NB):
        nb = min(NB, NC - c0)
        ps = [nl.ndarray((T, NCHUNK), dtype=nl.float32, buffer=nl.psum) for _ in range(nb)]
        for kt in range(K // 1024):
            w8s = []
            for cc in range(nb):
                c = c0 + cc
                src = nl.ndarray((P, X8_ROW), dtype=nl.uint8, buffer=nl.sbuf)
                nisa.dma_copy(dst=src, src=rec.ap(pattern=[[row_bytes, P], [1, X8_ROW]],
                                                  offset=kt * P * row_bytes + c * X8_ROW,
                                                  scalar_offset=rec_off, indirect_dim=1))
                w8 = nl.ndarray((P, 8 * NCHUNK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
                _dequant_x8(w8, src)
                w8s.append(w8)
            for j in range(8):
                for cc in range(nb):
                    nisa.nc_matmul(dst=ps[cc], stationary=xT[0:P, kt, j, 0:T],
                                   moving=w8s[cc].ap(pattern=[[8 * NCHUNK, P], [32, X8_PER_CHUNK], [1, 4]], offset=4 * j),
                                   accumulate=(kt > 0 or j > 0))
        for cc in range(nb):
            c = c0 + cc
            f = nl.ndarray((T, NCHUNK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=f, src=fac.ap(pattern=[[0, T], [1, NCHUNK]], offset=c * NCHUNK, scalar_offset=fac_off,
                                            indirect_dim=1))
            o32 = nl.ndarray((T, NCHUNK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=o32, data1=ps[cc], data2=f, op=nl.multiply)
            o = nl.ndarray((T, NCHUNK), dtype=out_hbm.dtype, buffer=nl.sbuf)
            if act_relu2:
                nisa.tensor_scalar(dst=o32, data=o32, op0=nl.maximum, operand0=0.0)
                nisa.tensor_tensor(dst=o, data1=o32, data2=o32, op=nl.multiply)
            else:
                nisa.tensor_copy(dst=o, src=o32)
            if out_off is None:
                nisa.dma_copy(dst=out_hbm.ap(pattern=[[N, T], [1, NCHUNK]], offset=c * NCHUNK), src=o)
            else:
                nisa.dma_copy(dst=out_hbm.ap(pattern=[[N, T], [1, NCHUNK]], offset=c * NCHUNK, scalar_offset=out_off,
                                             indirect_dim=1), src=o)


def _moe_v5_impl(x, up_rec, up_fac, dn_rec, dn_fac, offs, cnt, y_dtype, y_rows=None, n_hsplit=None):
    """As mx_moe_experts_v4, with offs i32 [NPROG, EH, 5] (from routed_offsets) instead of ids."""
    _PROJ = _proj_x8_kouter if _os.environ.get("ERGO_MX_KOUTER", "0") == "1" else _proj_x8_static
    T, H = x.shape
    E_L = up_rec.shape[0]
    I = up_fac.shape[2]
    EH = offs.shape[1]
    assert T <= P and H % 1024 == 0 and I % 1024 == 0
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    nprog = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    YR = E_L if y_rows is None else y_rows
    if n_hsplit is None:
        y = nl.ndarray((YR, T, H), dtype=y_dtype, buffer=nl.shared_hbm)
    else:
        assert H % (n_hsplit * NCHUNK) == 0
        y = nl.ndarray((n_hsplit, YR, T, H // n_hsplit), dtype=y_dtype, buffer=nl.shared_hbm)
    h_all = nl.ndarray((nprog, T * I), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    up_f = up_rec.reshape((1, E_L * up_rec.shape[1] * up_rec.shape[2]))
    dn_f = dn_rec.reshape((1, E_L * dn_rec.shape[1] * dn_rec.shape[2]))
    upfac_f = up_fac.reshape((1, E_L * I))
    dnfac_f = dn_fac.reshape((1, E_L * H))
    y_f = y.reshape((1, YR * T * H))
    hs_arg = None if n_hsplit is None else (H // n_hsplit, YR * T * (H // n_hsplit))

    x_sb = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    xT = nl.ndarray((P, H // 1024, 8, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    _x_to_passT(xT, x_sb, T, H)

    offs_sb = nl.ndarray((1, EH * 5), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=offs_sb, src=offs.reshape((offs.shape[0], EH * 5))[pid:pid + 1, 0:EH * 5])
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=cnt[pid:pid + 1, 0:1])
    n_reg = nisa.register_alloc()
    nisa.register_load(n_reg, cnt_sb)
    h_row = h_all[pid:pid + 1, 0:T * I]

    def body_e(i):
        o5 = nl.ndarray((1, 5), dtype=nl.int32, buffer=nl.sbuf)
        offs3 = offs_sb.reshape((1, EH, 5))
        nisa.tensor_copy(dst=o5, src=offs3.ap(pattern=[[EH * 5, 1], [1, 5]], offset=0, scalar_offset=i, indirect_dim=1))
        _PROJ(h_row, None, xT, up_f, o5[0:1, _OFF_UP:_OFF_UP + 1], upfac_f, o5[0:1, _OFF_UPF:_OFF_UPF + 1],
                        H, I, T, act_relu2=True)
        h_sb = nl.ndarray((T, I), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=h_sb, src=h_row.reshape((T, I)))
        hT = nl.ndarray((P, I // 1024, 8, T), dtype=nl.bfloat16, buffer=nl.sbuf)
        _x_to_passT(hT, h_sb, T, I)
        if hs_arg is None:
            _PROJ(y_f, o5[0:1, _OFF_Y:_OFF_Y + 1], hT, dn_f, o5[0:1, _OFF_DN:_OFF_DN + 1], dnfac_f,
                  o5[0:1, _OFF_DNF:_OFF_DNF + 1], I, H, T, act_relu2=False)
        else:
            _proj_x8_static(y_f, o5[0:1, _OFF_Y:_OFF_Y + 1], hT, dn_f, o5[0:1, _OFF_DN:_OFF_DN + 1], dnfac_f,
                            o5[0:1, _OFF_DNF:_OFF_DNF + 1], I, H, T, act_relu2=False, out_hs=hs_arg)

    nl.fori_loop(0, n_reg, body_e)
    return y


def _moe_pairs_impl(x, rowe, up_rec, up_fac, dn_rec, dn_fac, offs, cnt, n_hsplit):
    """Pair-tile decode MoE. x [T, H] bf16: T <= 128 gathered pair rows; rowe [T, 1] f32: local expert of each row
    (E_L for padding). offs [NPROG, EH, 6] (``pair_offsets``: expert element offsets, word 5 = expert id).
    For each routed local expert (runtime loop per program): h = relu2(x @ up_e) * [rowe == e], y += h @ down_e.
    Output y f32 [NPROG, NS, T, H/NS]: one contiguous partial per program (the caller sums the NPROG partials)."""
    T, H = x.shape
    E_L = up_rec.shape[0]
    I = up_fac.shape[2]
    EH = offs.shape[1]
    NW = offs.shape[2]
    assert T <= P and H % (n_hsplit * NCHUNK) == 0 and I % 1024 == 0
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    nprog = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    Hs = H // n_hsplit
    y = nl.ndarray((nprog, n_hsplit, T, Hs), dtype=nl.float32, buffer=nl.shared_hbm)
    h_all = nl.ndarray((nprog, T * I), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    up_f = up_rec.reshape((1, E_L * up_rec.shape[1] * up_rec.shape[2]))
    dn_f = dn_rec.reshape((1, E_L * dn_rec.shape[1] * dn_rec.shape[2]))
    upfac_f = up_fac.reshape((1, E_L * I))
    dnfac_f = dn_fac.reshape((1, E_L * H))
    # this program's accumulator: an SBUF fp32 [T, H] tile (T <= 128 partitions x 32 KB), zeroed first; written to
    # the program's [NS, T, Hs] output block after the loop. (Accumulating in HBM with DMA read-modify-write inside
    # the runtime loop fails to compile in the full graph: NCC_IBIR251.)
    y_flat = y.reshape((1, nprog * n_hsplit * T * Hs))
    acc_sb = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(acc_sb, 0.0)

    x_sb = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    xT = nl.ndarray((P, H // 1024, 8, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    _x_to_passT(xT, x_sb, T, H)
    re_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=re_sb, src=rowe)

    offs_sb = nl.ndarray((1, EH * NW), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=offs_sb, src=offs.reshape((offs.shape[0], EH * NW))[pid:pid + 1, 0:EH * NW])
    eidf = nl.ndarray((1, EH), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=eidf, src=offs_sb.reshape((1, EH, NW))[0:1, 0:EH, 5])
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=cnt[pid:pid + 1, 0:1])
    n_reg = nisa.register_alloc()
    nisa.register_load(n_reg, cnt_sb)
    h_row = h_all[pid:pid + 1, 0:T * I]
    hs_arg = (Hs, T * Hs)

    offs_f = offs.reshape((1, offs.shape[0] * EH * NW))

    def body_e(i):
        o6 = nl.ndarray((1, NW), dtype=nl.int32, buffer=nl.sbuf)
        offs3 = offs_sb.reshape((1, EH, NW))
        nisa.tensor_copy(dst=o6, src=offs3.ap(pattern=[[EH * NW, 1], [1, NW]], offset=0, scalar_offset=i, indirect_dim=1))
        i6 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)  # element offset of entry i's words: i * NW
        nisa.tensor_scalar(dst=i6, data=o6[0:1, 4:5], op0=nl.add, operand0=0)
        # row mask [T, 1] = (rowe == row-mask id of entry i): read the id into every row (DMA broadcast)
        efi = nl.ndarray((T, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=efi, src=offs_f.ap(pattern=[[0, T], [1, 1]], offset=pid * EH * NW + 5, scalar_offset=i6,
                                             indirect_dim=1))
        efb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=efb, src=efi)
        msk = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=msk, data1=re_sb, data2=efb, op=nl.equal)
        _proj_x8_static(h_row, None, xT, up_f, o6[0:1, _OFF_UP:_OFF_UP + 1], upfac_f, o6[0:1, _OFF_UPF:_OFF_UPF + 1],
                        H, I, T, act_relu2=True, row_scale=msk)
        h_sb = nl.ndarray((T, I), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=h_sb, src=h_row.reshape((T, I)))
        hT = nl.ndarray((P, I // 1024, 8, T), dtype=nl.bfloat16, buffer=nl.sbuf)
        _x_to_passT(hT, h_sb, T, I)
        _proj_x8_static(None, None, hT, dn_f, o6[0:1, _OFF_DN:_OFF_DN + 1], dnfac_f, o6[0:1, _OFF_DNF:_OFF_DNF + 1],
                        I, H, T, act_relu2=False, out_hs=hs_arg, acc_sb=acc_sb)

    nl.fori_loop(0, n_reg, body_e)
    for c in range(H // NCHUNK):
        col = c * NCHUNK
        o_ = pid * n_hsplit * T * Hs + (col // Hs) * T * Hs + col % Hs
        nisa.dma_copy(dst=y_flat.ap(pattern=[[Hs, T], [1, NCHUNK]], offset=o_), src=acc_sb[0:T, col:col + NCHUNK])
    return y


@_jit
def mx_moe_pairs_hs_f32(x, rowe, up_rec, up_fac, dn_rec, dn_fac, offs, cnt, hspec):
    """Pair-tile decode MoE (see _moe_pairs_impl): y f32 [NPROG, NS, T, H/NS] per-program partials."""
    return _moe_pairs_impl(x, rowe, up_rec, up_fac, dn_rec, dn_fac, offs, cnt, hspec.shape[0])


def pair_offsets(ids, up_rec, up_fac, dn_rec, dn_fac, H, n_routed=None):
    """offs i32 [NPROG, EH, 6] for mx_moe_pairs_hs_f32: expert element offsets (words 0-3), 0 (word 4), row-mask id
    (word 5); word 4 = the entry's element offset in its program row (i * 6, read back by the kernel).

    ``split_routed`` pads the programs' equal trip counts by repeating a routed expert. The pair kernel ACCUMULATES,
    so a repeat would add that expert twice: entries past the ``n_routed`` routed experts (global entry
    i * NPROG + p) get row-mask id -1, which matches no row (their matmuls still run, their h is all zero)."""
    import torch

    up_stride = up_rec.shape[1] * up_rec.shape[2]
    dn_stride = dn_rec.shape[1] * dn_rec.shape[2]
    I = up_fac.shape[2]
    e = ids.to(torch.int32)
    mid = e
    if n_routed is not None:
        nprog, eh = ids.shape
        ent = (torch.arange(eh, device=ids.device, dtype=torch.int32).unsqueeze(0) * nprog
               + torch.arange(nprog, device=ids.device, dtype=torch.int32).unsqueeze(1))  # [NPROG, EH]
        mid = torch.where(ent < n_routed.to(torch.int32), e, torch.full_like(e, -1))
    nprog_, eh_ = ids.shape
    eo = (torch.arange(eh_, device=ids.device, dtype=torch.int32) * 6).unsqueeze(0).expand(nprog_, eh_)
    return torch.stack([e * up_stride, e * I, e * dn_stride, e * H, eo, mid], dim=-1).contiguous()


def ref_x8_moe_pairs_hs(x, rowe, up_rec, up_fac, dn_rec, dn_fac, ids, cnt, ns, offs=None):
    """Torch twin of mx_moe_pairs_hs_f32 (returns the per-program partials, like the kernel). ``offs`` (from
    ``pair_offsets``) supplies the row-mask ids (word 5); without it the expert ids are used."""
    import torch

    T, H = x.shape
    nprog = ids.shape[0]
    y = torch.zeros(nprog, ns, T, H // ns, dtype=torch.float32, device=x.device)
    for p in range(nprog):
        acc = torch.zeros(T, H, dtype=torch.float32, device=x.device)
        for i in range(int(cnt[p, 0])):
            e = int(ids[p, i])
            mid = int(offs[p, i, 5]) if offs is not None else e
            m = (rowe.reshape(-1) == float(mid)).to(torch.float32).unsqueeze(1)
            # same math as ref_x8_expert, with the row mask on h before the square (h = relu(xW)^2 * m^2 = * m)
            out = ref_x8_expert_masked(x, up_rec[e], up_fac[e], dn_rec[e], dn_fac[e], m)
            acc = acc + out.float()
        y[p] = acc.view(T, ns, H // ns).permute(1, 0, 2)
    return y


@_jit
def mx_moe_experts_v5(x, up_rec, up_fac, dn_rec, dn_fac, offs, cnt):
    """As mx_moe_experts_v4, with offs i32 [NPROG, EH, 5] (from routed_offsets) instead of ids. y bf16."""
    return _moe_v5_impl(x, up_rec, up_fac, dn_rec, dn_fac, offs, cnt, nl.bfloat16)


@_jit
def mx_moe_slots_f32(x, up_rec, up_fac, dn_rec, dn_fac, offs, cnt, yspec):
    """Compact-slot variant: y f32 [yspec.shape[0], T, H]; entry (p, i) writes slot from offs[..., 4]
    (routed_offsets_slots). For I-sharded experts: y holds per-slot TP-partial outputs."""
    return _moe_v5_impl(x, up_rec, up_fac, dn_rec, dn_fac, offs, cnt, nl.float32, y_rows=yspec.shape[0])


@_jit
def mx_moe_slots_hs_bf16(x, up_rec, up_fac, dn_rec, dn_fac, offs, cnt, yspec, hspec):
    """mx_moe_slots_f32 with a bf16 H-split output y [NS, R, T, H/NS] (NS = hspec.shape[0], R = yspec.shape[0]):
    the layout a reduce-scatter over NS ranks along H takes without a transpose. offs[..., 4] = slot * T * H/NS."""
    return _moe_v5_impl(x, up_rec, up_fac, dn_rec, dn_fac, offs, cnt, nl.bfloat16, y_rows=yspec.shape[0],
                        n_hsplit=hspec.shape[0])


def ref_x8_moe_slots_hs(x, up_rec, up_fac, dn_rec, dn_fac, ids, slots, cnt, rows, ns):
    """Torch twin of mx_moe_slots_hs_bf16."""
    import torch

    y = ref_x8_moe_slots(x, up_rec, up_fac, dn_rec, dn_fac, ids, slots, cnt, rows)  # [R, T, H] f32
    R, T, H = y.shape
    return y.view(R, T, ns, H // ns).permute(2, 0, 1, 3).contiguous().to(torch.bfloat16)


# ----------------------------------------------------------------------------- blocks: token-grouped (prefill)
#
# xg [NB * 128, H] bf16: block b's 128 gathered token rows (padding rows are zero). offs [NPROG, EH, 6] int32 per
# entry: up_rec, up_fac, dn_rec, dn_fac element offsets of the block's expert, the y slot offset (block * 128 * H/ns)
# and the xg element offset (block * 128 * H). cnt [NPROG, 1]: equal trip counts. Output bf16 H-split
# [ns, NB, 128, H/ns] (unwritten blocks: uninitialized). Each entry runs one expert over its 128-row block, so an
# expert's weights are streamed once per block instead of once per 128-token chunk.

_OFF_X = 5
_OFF_B = 5  # mx_moe_blocks_gather: offs word 5 is the block id (rowtok lookup), not an xg byte offset


def _moe_blocks_impl(xg, up_rec, up_fac, dn_rec, dn_fac, offs, cnt, n_blocks, n_hsplit):
    BT = P
    NBT, H = xg.shape
    E_L = up_rec.shape[0]
    I = up_fac.shape[2]
    EH = offs.shape[1]
    NW = offs.shape[2]
    assert NBT == n_blocks * BT and H % (n_hsplit * NCHUNK) == 0 and I % 1024 == 0
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    nprog = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    Hs = H // n_hsplit
    y = nl.ndarray((n_hsplit, n_blocks, BT, Hs), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    h_all = nl.ndarray((nprog, BT * I), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    up_f = up_rec.reshape((1, E_L * up_rec.shape[1] * up_rec.shape[2]))
    dn_f = dn_rec.reshape((1, E_L * dn_rec.shape[1] * dn_rec.shape[2]))
    upfac_f = up_fac.reshape((1, E_L * I))
    dnfac_f = dn_fac.reshape((1, E_L * H))
    y_f = y.reshape((1, n_hsplit * n_blocks * BT * Hs))
    xg_f = xg.reshape((1, NBT * H))
    hs_arg = (Hs, n_blocks * BT * Hs)

    offs_sb = nl.ndarray((1, EH * NW), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=offs_sb, src=offs.reshape((offs.shape[0], EH * NW))[pid:pid + 1, 0:EH * NW])
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=cnt[pid:pid + 1, 0:1])
    n_reg = nisa.register_alloc()
    nisa.register_load(n_reg, cnt_sb)
    h_row = h_all[pid:pid + 1, 0:BT * I]

    def body_b(i):
        o6 = nl.ndarray((1, NW), dtype=nl.int32, buffer=nl.sbuf)
        offs3 = offs_sb.reshape((1, EH, NW))
        nisa.tensor_copy(dst=o6, src=offs3.ap(pattern=[[EH * NW, 1], [1, NW]], offset=0, scalar_offset=i, indirect_dim=1))
        x_sb = nl.ndarray((BT, H), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb, src=xg_f.ap(pattern=[[H, BT], [1, H]], offset=0, scalar_offset=o6[0:1, _OFF_X:_OFF_X + 1],
                                            indirect_dim=1))
        xT = nl.ndarray((P, H // 1024, 8, BT), dtype=nl.bfloat16, buffer=nl.sbuf)
        _x_to_passT(xT, x_sb, BT, H)
        _proj_x8_static(h_row, None, xT, up_f, o6[0:1, _OFF_UP:_OFF_UP + 1], upfac_f, o6[0:1, _OFF_UPF:_OFF_UPF + 1],
                        H, I, BT, act_relu2=True)
        h_sb = nl.ndarray((BT, I), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=h_sb, src=h_row.reshape((BT, I)))
        hT = nl.ndarray((P, I // 1024, 8, BT), dtype=nl.bfloat16, buffer=nl.sbuf)
        _x_to_passT(hT, h_sb, BT, I)
        _proj_x8_static(y_f, o6[0:1, _OFF_Y:_OFF_Y + 1], hT, dn_f, o6[0:1, _OFF_DN:_OFF_DN + 1], dnfac_f,
                        o6[0:1, _OFF_DNF:_OFF_DNF + 1], I, H, BT, act_relu2=False, out_hs=hs_arg)

    nl.fori_loop(0, n_reg, body_b)
    return y


@_jit
def mx_moe_blocks_hs_bf16(xg, up_rec, up_fac, dn_rec, dn_fac, offs, cnt, hspec):
    """Token-grouped MX experts: y bf16 [NS, NB, 128, H/NS] (NS = hspec.shape[0], NB = xg.shape[0] / 128)."""
    return _moe_blocks_impl(xg, up_rec, up_fac, dn_rec, dn_fac, offs, cnt, xg.shape[0] // P, hspec.shape[0])


def _moe_blocks_gather_impl(xsrc, rowtok, up_rec, up_fac, dn_rec, dn_fac, offs, cnt, n_blocks, n_hsplit):
    """As _moe_blocks_impl, but each block gathers its 128 token rows from xsrc [T + 1, H] (pad row = T) with a
    per-row indirect DMA keyed by rowtok [NB, 128], instead of reading a pre-gathered xg. offs needs 5 words
    (no xg offset). Saves the host-side index_select (a 128 * NB-row HBM write) and its readback."""
    BT = P
    Tp1, H = xsrc.shape
    E_L = up_rec.shape[0]
    I = up_fac.shape[2]
    EH = offs.shape[1]
    NW = offs.shape[2]
    assert H % (n_hsplit * NCHUNK) == 0 and I % 1024 == 0 and rowtok.shape[0] == n_blocks
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    nprog = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    Hs = H // n_hsplit
    y = nl.ndarray((n_hsplit, n_blocks, BT, Hs), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    h_all = nl.ndarray((nprog, BT * I), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    up_f = up_rec.reshape((1, E_L * up_rec.shape[1] * up_rec.shape[2]))
    dn_f = dn_rec.reshape((1, E_L * dn_rec.shape[1] * dn_rec.shape[2]))
    upfac_f = up_fac.reshape((1, E_L * I))
    dnfac_f = dn_fac.reshape((1, E_L * H))
    y_f = y.reshape((1, n_hsplit * n_blocks * BT * Hs))
    xsrc2 = xsrc.reshape((Tp1, 1, H))
    rowtok_f = rowtok.reshape((1, n_blocks * BT))
    hs_arg = (Hs, n_blocks * BT * Hs)

    offs_sb = nl.ndarray((1, EH * NW), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=offs_sb, src=offs.reshape((offs.shape[0], EH * NW))[pid:pid + 1, 0:EH * NW])
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=cnt[pid:pid + 1, 0:1])
    n_reg = nisa.register_alloc()
    nisa.register_load(n_reg, cnt_sb)
    h_row = h_all[pid:pid + 1, 0:BT * I]

    def body_b(i):
        o6 = nl.ndarray((1, NW), dtype=nl.int32, buffer=nl.sbuf)
        offs3 = offs_sb.reshape((1, EH, NW))
        nisa.tensor_copy(dst=o6, src=offs3.ap(pattern=[[EH * NW, 1], [1, NW]], offset=0, scalar_offset=i, indirect_dim=1))
        # this entry's block id (entry i on core pid runs block i * nprog + pid): read its 128 row token ids
        toks = nl.ndarray((BT, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=toks, src=rowtok_f.ap(pattern=[[1, BT], [1, 1]], offset=0,
                                                scalar_offset=o6[0:1, _OFF_B:_OFF_B + 1], indirect_dim=1))
        x_sb = nl.ndarray((BT, 1, H), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb, src=xsrc2.ap(pattern=[[H, BT], [1, 1], [1, H]], offset=0,
                                             vector_offset=toks, indirect_dim=0))
        xT = nl.ndarray((P, H // 1024, 8, BT), dtype=nl.bfloat16, buffer=nl.sbuf)
        _x_to_passT(xT, x_sb.reshape((BT, H)), BT, H)
        _proj_x8_static(h_row, None, xT, up_f, o6[0:1, _OFF_UP:_OFF_UP + 1], upfac_f, o6[0:1, _OFF_UPF:_OFF_UPF + 1],
                        H, I, BT, act_relu2=True)
        h_sb = nl.ndarray((BT, I), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=h_sb, src=h_row.reshape((BT, I)))
        hT = nl.ndarray((P, I // 1024, 8, BT), dtype=nl.bfloat16, buffer=nl.sbuf)
        _x_to_passT(hT, h_sb, BT, I)
        _proj_x8_static(y_f, o6[0:1, _OFF_Y:_OFF_Y + 1], hT, dn_f, o6[0:1, _OFF_DN:_OFF_DN + 1], dnfac_f,
                        o6[0:1, _OFF_DNF:_OFF_DNF + 1], I, H, BT, act_relu2=False, out_hs=hs_arg)

    nl.fori_loop(0, n_reg, body_b)
    return y


@_jit
def mx_moe_blocks_gather_hs_bf16(xsrc, rowtok, up_rec, up_fac, dn_rec, dn_fac, offs, cnt, hspec):
    """Token-grouped MX experts with in-kernel row gather from xsrc [T + 1, H] (pad row = T), rowtok [NB, 128]."""
    return _moe_blocks_gather_impl(xsrc, rowtok, up_rec, up_fac, dn_rec, dn_fac, offs, cnt, rowtok.shape[0],
                                   hspec.shape[0])


def block_offsets_gather(ids, blocks, up_rec, up_fac, dn_rec, dn_fac, H, ns):
    """offs i32 [NPROG, EH, 6] for mx_moe_blocks_gather_hs_bf16: _OFF_B is the block id (for the rowtok lookup)."""
    import torch

    up_stride = up_rec.shape[1] * up_rec.shape[2]
    dn_stride = dn_rec.shape[1] * dn_rec.shape[2]
    I = up_fac.shape[2]
    e = ids.to(torch.int32)
    bl = blocks.to(torch.int32)
    return torch.stack([e * up_stride, e * I, e * dn_stride, e * H, bl * (P * (H // ns)), bl * P], dim=-1).contiguous()


def ref_x8_moe_blocks_gather_hs(xsrc, rowtok, up_rec, up_fac, dn_rec, dn_fac, ids, blocks, cnt, ns):
    """Torch twin of mx_moe_blocks_gather_hs_bf16."""
    import torch

    Tp1, H = xsrc.shape
    nb = rowtok.shape[0]
    y = torch.zeros(nb, P, H, dtype=torch.float32, device=xsrc.device)
    for p in range(ids.shape[0]):
        for i in range(int(cnt[p, 0])):
            e, b = int(ids[p, i]), int(blocks[p, i])
            xb = xsrc.index_select(0, rowtok[b].to(torch.long))  # [128, H]
            y[b] = ref_x8_expert(xb, up_rec[e], up_fac[e], dn_rec[e], dn_fac[e]).float()
    return y.view(nb, P, ns, H // ns).permute(2, 0, 1, 3).contiguous().to(torch.bfloat16)



def block_lists(topi, e_lo, n_local, n_blocks, nprog):
    """Token-grouped block layout for one EP group (torch, static shapes, no host sync).

    topi int [T, k]: global expert ids. Pairs (t, j) whose expert is local are grouped by local expert into blocks of
    128 rows (expert-major, ascending local id). Returns
      tok_rows long [n_blocks * 128]: token of each row, T for padding (an appended zero row of x);
      row_of long [T, k]: row of pair (t, j), n_blocks * 128 if the expert is not local;
      b2e long [n_blocks]: local expert of each block (0 past the used blocks; those blocks are all padding);
      ids long [nprog, EH], blocks long [nprog, EH], cnt int32 [nprog, 1]: entry (p, i) runs block i * nprog + p.
    n_blocks must be >= n_local + ceil(T * min(k, n_local) / 128) + 1 (lossless bound + one padding block).

    Neuron: integer gathers (index_select of an int tensor) fail to compile (NCC_IBCG902), so per-pair lookups of
    per-expert values are one-hot products in float32 (exact below 2^24)."""
    import torch

    T, k = topi.shape
    dev = topi.device
    f32 = torch.float32
    le = topi.to(torch.int32) - e_lo
    inm = (le >= 0) & (le < n_local)
    lec = torch.where(inm, le, torch.full_like(le, n_local)).reshape(-1)  # [M] int32
    oh = torch.nn.functional.one_hot(lec.to(torch.long), n_local + 1).to(f32)  # [M, El + 1]
    rank = (torch.cumsum(oh, 0) * oh).sum(1) - 1.0  # [M] rank of the pair within its expert (exact in f32)
    n_e = oh.sum(0)[:n_local]
    nb_e = torch.floor((n_e + (P - 1)) / P)
    bend = torch.cumsum(nb_e, 0)
    bstart = bend - nb_e
    total = bend[-1]
    bst = torch.cat([bstart, torch.zeros(1, dtype=f32, device=dev)])  # [El + 1]
    bst_pair = (oh * bst.unsqueeze(0)).sum(1)  # [M] block start of the pair's expert
    rq = torch.floor(rank / P)
    row = (bst_pair + rq) * P + (rank - rq * P)
    NR = n_blocks * P
    inm_f = inm.reshape(-1)
    # a pair is kept only if it is local AND its row fits the block budget; overflow (an expert needing more than
    # its share when n_blocks is sized below the worst case) is dropped to the sentinel slot NR (rare; the saving
    # is a smaller EP-TP reduce-scatter). row < NR is the fit test.
    keep = inm_f & (row < float(NR))
    row = torch.where(keep, row, torch.full_like(row, float(NR))).to(torch.long)
    tok_f = torch.arange(T, device=dev, dtype=torch.long).unsqueeze(1).expand(T, k).reshape(-1)
    tok_rows = torch.full((NR + 1,), T, dtype=torch.long, device=dev).scatter(0, row, tok_f)[:NR]
    b = torch.arange(n_blocks, device=dev, dtype=f32)
    b2e = (bend.unsqueeze(0) <= b.unsqueeze(1)).to(f32).sum(1)
    b2e = torch.where(b < total, b2e, torch.zeros_like(b2e))
    EH = (n_blocks + nprog - 1) // nprog
    ent = torch.arange(EH * nprog, device=dev, dtype=f32)
    total_c = torch.clamp(total, max=float(n_blocks))  # never iterate past the block array
    per = torch.floor((total_c + (nprog - 1)) / nprog)
    # entries past `total_c` run the last block (padding rows -> zeros into an unused slot)
    blk = torch.where(ent < total_c, ent, torch.clamp(total_c, max=float(n_blocks - 1)).expand(EH * nprog))
    blocks = blk.reshape(EH, nprog).t().contiguous()
    # ids = b2e[blk] as a one-hot product over the blocks
    ohb = (blk.unsqueeze(1) == b.unsqueeze(0)).to(f32)  # [EH*nprog, NB]
    ids = (ohb * b2e.unsqueeze(0)).sum(1).reshape(EH, nprog).t().contiguous()
    cnt = per.reshape(1, 1).expand(nprog, 1).to(torch.int32).contiguous()
    return tok_rows, row.reshape(T, k), b2e.to(torch.long), ids.to(torch.long), blocks.to(torch.long), cnt


def block_offsets(ids, blocks, up_rec, up_fac, dn_rec, dn_fac, H, ns):
    """offs i32 [NPROG, EH, 6] for mx_moe_blocks_hs_bf16."""
    import torch

    up_stride = up_rec.shape[1] * up_rec.shape[2]
    dn_stride = dn_rec.shape[1] * dn_rec.shape[2]
    I = up_fac.shape[2]
    e = ids.to(torch.int32)
    bl = blocks.to(torch.int32)
    return torch.stack([e * up_stride, e * I, e * dn_stride, e * H, bl * (P * (H // ns)), bl * (P * H)], dim=-1).contiguous()


def ref_x8_moe_blocks_hs(xg, up_rec, up_fac, dn_rec, dn_fac, ids, blocks, cnt, ns):
    """Torch twin of mx_moe_blocks_hs_bf16 (unwritten blocks are zero here)."""
    import torch

    NBT, H = xg.shape
    nb = NBT // P
    y = torch.zeros(nb, P, H, dtype=torch.float32, device=xg.device)
    for p in range(ids.shape[0]):
        for i in range(int(cnt[p, 0])):
            e, b = int(ids[p, i]), int(blocks[p, i])
            y[b] = ref_x8_expert(xg[b * P:(b + 1) * P], up_rec[e], up_fac[e], dn_rec[e], dn_fac[e]).float()
    return y.view(nb, P, ns, H // ns).permute(2, 0, 1, 3).contiguous().to(torch.bfloat16)


@_jit
def mx_moe_experts_v5_f32(x, up_rec, up_fac, dn_rec, dn_fac, offs, cnt):
    """mx_moe_experts_v5 with an fp32 y (for I-sharded experts whose partial outputs are all-reduced)."""
    return _moe_v5_impl(x, up_rec, up_fac, dn_rec, dn_fac, offs, cnt, nl.float32)


def _quant_fp8_rows(dstT8, xsc, src_sb, T, K):
    """Per-token fp8 e4m3 quant: xsc[t] = amax_t / 224; dstT8 = pass-layout transpose of src / xsc (bf16 -> fp8)."""
    ab = nl.ndarray((T, K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=ab, op=nl.abs, data=src_sb)
    am = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(dst=am, data=ab, op=nl.maximum, axis=(1,))
    nisa.tensor_scalar(dst=am, data=am, op0=nl.maximum, operand0=1e-30, op1=nl.multiply, operand1=1.0 / 224.0)
    nisa.tensor_copy(dst=xsc, src=am)
    inv = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv, data=am)
    xs = nl.ndarray((T, K), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=xs, data=src_sb, op0=nl.multiply, operand0=inv)
    tmpT = nl.ndarray((P, K // 1024, 8, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    _x_to_passT(tmpT, xs, T, K)
    nisa.tensor_copy(dst=dstT8[0:P, 0:K // 1024, 0:8, 0:T], src=tmpT)


@_jit
def mx_moe_experts_v6(x, up_rec, up_fac, dn_rec, dn_fac, offs, cnt):
    """v5 with fp8 (e4m3, per-token scale) activations and double_row matmuls."""
    T, H = x.shape
    E_L = up_rec.shape[0]
    I = up_fac.shape[2]
    EH = offs.shape[1]
    assert T <= P and H % 1024 == 0 and I % 1024 == 0
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    nprog = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    y = nl.ndarray((E_L, T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    h_all = nl.ndarray((nprog, T * I), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    up_f = up_rec.reshape((1, E_L * up_rec.shape[1] * up_rec.shape[2]))
    dn_f = dn_rec.reshape((1, E_L * dn_rec.shape[1] * dn_rec.shape[2]))
    upfac_f = up_fac.reshape((1, E_L * I))
    dnfac_f = dn_fac.reshape((1, E_L * H))
    y_f = y.reshape((1, E_L * T * H))

    x_sb = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    TP = ((T + 15) // 16) * 16  # pass stride padded to 16 bytes (double_row pair stride)
    xT8 = nl.ndarray((P, H // 1024, 8, TP), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    xsc = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    _quant_fp8_rows(xT8, xsc, x_sb, T, H)

    offs_sb = nl.ndarray((1, EH * 5), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=offs_sb, src=offs.reshape((offs.shape[0], EH * 5))[pid:pid + 1, 0:EH * 5])
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=cnt[pid:pid + 1, 0:1])
    n_reg = nisa.register_alloc()
    nisa.register_load(n_reg, cnt_sb)
    h_row = h_all[pid:pid + 1, 0:T * I]

    def body_e(i):
        o5 = nl.ndarray((1, 5), dtype=nl.int32, buffer=nl.sbuf)
        offs3 = offs_sb.reshape((1, EH, 5))
        nisa.tensor_copy(dst=o5, src=offs3.ap(pattern=[[EH * 5, 1], [1, 5]], offset=0, scalar_offset=i, indirect_dim=1))
        _proj_x8_static(h_row, None, None, up_f, o5[0:1, _OFF_UP:_OFF_UP + 1], upfac_f, o5[0:1, _OFF_UPF:_OFF_UPF + 1],
                        H, I, T, act_relu2=True, xT8=xT8, xsc=xsc)
        h_sb = nl.ndarray((T, I), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=h_sb, src=h_row.reshape((T, I)))
        hT8 = nl.ndarray((P, I // 1024, 8, TP), dtype=nl.float8_e4m3, buffer=nl.sbuf)
        hsc = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        _quant_fp8_rows(hT8, hsc, h_sb, T, I)
        _proj_x8_static(y_f, o5[0:1, _OFF_Y:_OFF_Y + 1], None, dn_f, o5[0:1, _OFF_DN:_OFF_DN + 1], dnfac_f,
                        o5[0:1, _OFF_DNF:_OFF_DNF + 1], I, H, T, act_relu2=False, xT8=hT8, xsc=hsc)

    nl.fori_loop(0, n_reg, body_e)
    return y


def routed_offsets(ids, up_rec, up_fac, dn_rec, dn_fac, T, H):
    """ids [NPROG, EH] -> offs i32 [NPROG, EH, 5] element offsets (torch, device-friendly)."""
    import torch

    up_stride = up_rec.shape[1] * up_rec.shape[2]
    dn_stride = dn_rec.shape[1] * dn_rec.shape[2]
    I = up_fac.shape[2]
    mul = torch.tensor([up_stride, I, dn_stride, H, T * H], dtype=torch.int32, device=ids.device)
    return (ids.to(torch.int32).unsqueeze(-1) * mul).contiguous()


def routed_slots(mask, nprog):
    """Like split_routed, plus the compact output slot of each entry: ids/slots i32 [nprog, EH], cnt [nprog, 1],
    order i32 [E] (expert id of slot s; routed first), n (routed count, 0-dim i32).
    Entry (p, i) computes expert ids[p, i] into slot i * nprog + p; slots >= n are padding (duplicates)."""
    import torch

    E = mask.shape[0]
    eh = (E + nprog - 1) // nprog
    order = torch.argsort((~mask).to(torch.int32), stable=True).to(torch.int32)
    pad = eh * nprog - E
    full = torch.cat([order, order[:1].expand(pad)]) if pad else order
    n = mask.to(torch.int32).sum()
    slot = torch.arange(eh * nprog, device=mask.device, dtype=torch.int32)
    full = torch.where(slot < n, full, order[:1].expand(eh * nprog))
    ids = full.reshape(eh, nprog).t().contiguous()
    slots = slot.reshape(eh, nprog).t().contiguous()
    per = (n + nprog - 1) // nprog
    cnt = per.reshape(1, 1).expand(nprog, 1).to(torch.int32).contiguous()
    return ids, slots, cnt, order, n


def routed_offsets_slots(ids, slots, up_rec, up_fac, dn_rec, dn_fac, T, H):
    """offs i32 [NPROG, EH, 5] with the y offset taken from the compact slot (not the expert id)."""
    import torch

    up_stride = up_rec.shape[1] * up_rec.shape[2]
    dn_stride = dn_rec.shape[1] * dn_rec.shape[2]
    I = up_fac.shape[2]
    e = ids.to(torch.int32)
    return torch.stack([e * up_stride, e * I, e * dn_stride, e * H, slots.to(torch.int32) * (T * H)], dim=-1).contiguous()


def routed_offsets_slots_hs(ids, slots, up_rec, up_fac, dn_rec, dn_fac, T, H, ns):
    """routed_offsets_slots for the H-split output of mx_moe_slots_hs_bf16: y offset = slot * T * H / ns."""
    import torch

    o = routed_offsets_slots(ids, slots, up_rec, up_fac, dn_rec, dn_fac, T, H)
    return torch.cat([o[..., :4], (slots.to(torch.int32) * (T * (H // ns))).unsqueeze(-1)], dim=-1).contiguous()


def ref_x8_moe_slots(x, up_rec, up_fac, dn_rec, dn_fac, ids, slots, cnt, rows):
    """Torch twin of mx_moe_slots_f32."""
    import torch

    y = torch.zeros(rows, x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
    for p in range(ids.shape[0]):
        for i in range(int(cnt[p, 0])):
            e = int(ids[p, i])
            y[int(slots[p, i])] = ref_x8_expert(x, up_rec[e], up_fac[e], dn_rec[e], dn_fac[e]).float()
    return y


# ----------------------------------------------------------------------------- gathered down projection (ReLU^2 rows)
#
# ReLU^2 leaves ~89 % of an expert's down-projection inputs at exactly 0 (Ergo decode, task 040). The down projection
# reads only the rows (input channels) that are nonzero for at least one of the expert's pair rows, compacted into
# 128-row passes. Weight format (host: repack_down_fp8): w8 float8_e5m2 [E, I, H] (row = input channel, natural order)
# and fac f32 [E, 1, H], W[i, n] = w8[i, n] * fac with ONE power of two per expert -- exact for Ergo's MXFP4 down
# weights (e2m1 x 2^k has <= 2 significant bits, span <= 14 binades; repack checks every value).

GD_NB = int(_os.environ.get("ERGO_GD_NB", "4"))  # 512-column chunks per PSUM group (banks live across the passes)
GD_STATIC_PASSES = int(_os.environ.get("ERGO_GD_STATIC", "2"))  # unrolled 128-row passes (<= 256 active rows)
# timing ablations (dev only; wrong results): noscan = static list 0..I-1 (no colsum / nonzero / list round trip),
# nogather = contiguous rows instead of the indirect gathers, noevict = no fac multiply / accumulate
GD_ABL = set(filter(None, _os.environ.get("ERGO_GD_ABL", "").split(",")))
# passes past the static ones: "if" = unrolled behind a runtime branch on the pass count; "all" = always run
# (correct: pad rows gather the zero hT row) -- a fallback if the branch misbehaves
GD_DYN_MODE = _os.environ.get("ERGO_GD_DYN", "loop")
# ERGO_GD_UNIFORM=1: equalize the per-expert pass count across the two LNC programs (core_barrier + max) before the
# runtime branches; the two programs of one logical core must take the same control flow
GD_UNIFORM = _os.environ.get("ERGO_GD_UNIFORM", "1") == "1"
_GD_NP = {}


def _down_gathered(acc_sb, h_sb, T, I, H, dn_rows, fac_f, fac_off, eI_b, hT_all, lst_all, pid, np_reg):
    """acc_sb [T, H] f32 += (h_sb [T, I] bf16) @ W_e restricted to the active rows of h_sb.

    dn_rows: w8 as [E * I, H]; fac_f [1, E * H] (fac_off: SBUF [1, 1] int32 = e * H); eI_b SBUF [P, 1] float32 = e * I
    on every partition. hT_all: HBM scratch [NPROG * (I + 1), T] bf16 (program pid's rows pid*(I+1) ..; its row I is
    zero); lst_all: HBM scratch [NPROG, I + 1] int32."""
    hb = pid * (I + 1) * T  # element base of this program's hT rows
    n_t = I // P
    # 1. h^T in natural channel order -> HBM scratch (rows 0..I-1; row I stays zero)
    for j in range(n_t):
        tp = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=h_sb[0:T, j * P:(j + 1) * P])
        tsb = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tsb, src=tp)
        nisa.dma_copy(dst=hT_all.ap(pattern=[[T, P], [1, T]], offset=hb + j * P * T), src=tsb)
    if "noscan" in GD_ABL:
        lidx = nl.ndarray((P, n_t), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(lidx, pattern=[[P, n_t]], offset=0, channel_multiplier=1)
        widx = nl.ndarray((P, n_t), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=widx, data=lidx, op0=nl.minimum, operand0=I - 1, op1=nl.add, operand1=eI_b)
        npass = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.memset(npass, n_t)
    else:
        lidx, widx, npass = _gd_scan(h_sb, T, I, eI_b, lst_all, pid, np_reg)
    _gd_passes(acc_sb, T, I, H, dn_rows, fac_f, fac_off, hT_all, hb, lidx, widx, npass, n_t)


def _gd_scan(h_sb, T, I, eI_b, lst_all, pid, np_reg):
    n_t = I // P
    # 2. active channels: column sums of h (h >= 0, so sum > 0 iff some row is nonzero)
    ones = nl.ndarray((P, 1), dtype=nl.bfloat16, buffer=nl.sbuf)[0:T, 0:1]
    nisa.memset(ones, 1.0)
    cs = nl.ndarray((1, I), dtype=nl.float32, buffer=nl.sbuf)
    for c in range(I // NCHUNK):
        ps1 = nl.ndarray((1, NCHUNK), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=ps1, stationary=ones, moving=h_sb[0:T, c * NCHUNK:(c + 1) * NCHUNK])
        nisa.tensor_copy(dst=cs[0:1, c * NCHUNK:(c + 1) * NCHUNK], src=ps1)
    lst = nl.ndarray((1, I + 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.nonzero_with_count(dst=lst, src=cs, index_offset=0, padding_val=I)
    # 3. the list onto partitions: lidx[p, c] = list[c * 128 + p] (through HBM), W row ids = e * I + min(idx, I - 1)
    nisa.dma_copy(dst=lst_all[pid:pid + 1, 0:I + 1], src=lst)
    lidx = nl.ndarray((P, n_t), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=lidx, src=lst_all.ap(pattern=[[1, P], [P, n_t]], offset=pid * (I + 1)))
    widx = nl.ndarray((P, n_t), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=widx, data=lidx, op0=nl.minimum, operand0=I - 1, op1=nl.add, operand1=eI_b)
    # passes = ceil(n / 128); pass 0 always runs (all-pad -> zero h rows), passes 1.. in a runtime loop
    npass = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=npass, data=lst[0:1, I:I + 1], op0=nl.add, operand0=P - 1)
    nisa.tensor_scalar(dst=npass, data=npass, op0=nl.right_shift, operand0=7)
    nisa.tensor_scalar(dst=npass, data=npass, op0=nl.minimum, operand0=n_t)  # never past the list (NaN h etc.)
    if GD_UNIFORM:
        # the LNC programs of a core must branch alike: take the max pass count of the two (through shared HBM)
        _gd_lnc_max(npass, pid)
    nisa.register_load(np_reg, npass)
    return lidx, widx, npass


def _gd_lnc_max(npass, pid):
    """npass [1, 1] int32 := max over the two LNC programs (shared HBM exchange + core_barrier)."""
    import nki.lnc as lnc

    nprog = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    if nprog == 1:
        return
    ex = nl.ndarray((2, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=ex[pid:pid + 1, 0:1], src=npass)
    lnc.core_barrier(ex, (0, 1))
    both = nl.ndarray((1, 2), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=both, src=ex.ap(pattern=[[1, 1], [1, 2]], offset=0))
    nisa.tensor_reduce(dst=npass, op=nl.maximum, data=both, axis=1)


def _gd_passes(acc_sb, T, I, H, dn_rows, fac_f, fac_off, hT_all, hb, lidx, widx, npass_sb, n_t):
    fs = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)[0:T, 0:1]  # the expert's scale fac[e, 0] on every row
    nisa.dma_copy(dst=fs, src=fac_f.ap(pattern=[[0, T], [1, 1]], offset=0, scalar_offset=fac_off, indirect_dim=1))
    def gather(p):
        """Pass p: the 128 listed W rows (all H columns, fp8) and the matching hT rows."""
        wcol = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        hcol = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        if isinstance(p, int):
            nisa.tensor_copy(dst=wcol, src=widx[0:P, p:p + 1])
            nisa.tensor_copy(dst=hcol, src=lidx[0:P, p:p + 1])
        else:
            nisa.tensor_copy(dst=wcol, src=widx.ap(pattern=[[n_t, P], [1, 1]], offset=0, scalar_offset=p, indirect_dim=1))
            nisa.tensor_copy(dst=hcol, src=lidx.ap(pattern=[[n_t, P], [1, 1]], offset=0, scalar_offset=p, indirect_dim=1))
        wg = nl.ndarray((P, H), dtype=nl.float8_e5m2, buffer=nl.sbuf)
        hg = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
        if "nogather" in GD_ABL:
            nisa.dma_copy(dst=wg, src=dn_rows[0:P, 0:H])
            nisa.dma_copy(dst=hg, src=hT_all.ap(pattern=[[T, P], [1, T]], offset=hb))
            return wg, hg
        nisa.dma_copy(dst=wg, src=dn_rows.ap(pattern=[[H, P], [1, H]], offset=0, vector_offset=wcol, indirect_dim=0))
        nisa.dma_copy(dst=hg, src=hT_all.ap(pattern=[[T, P], [1, T]], offset=hb, vector_offset=hcol, indirect_dim=0))
        return wg, hg

    NC = H // NCHUNK
    # Passes 0..S-1 are static (unrolled) and accumulate in PSUM; a pass past the active count gathers the zero row
    # of hT (index I), so it adds 0. Passes S.. (more than S * 128 active rows) run in a runtime loop: PSUM cannot be
    # live across one (NCC_IBIR092), so each of those passes is evicted and added into acc_sb on its own.
    S = GD_STATIC_PASSES
    gs = [gather(p) for p in range(S)]
    for c0 in range(0, NC, GD_NB):
        nb = min(GD_NB, NC - c0)
        ps = [nl.ndarray((T, NCHUNK), dtype=nl.float32, buffer=nl.psum) for _ in range(nb)]
        for p in range(S):
            wg, hg = gs[p]
            for cc in range(nb):
                c = c0 + cc
                nisa.nc_matmul(dst=ps[cc], stationary=hg, moving=wg[0:P, c * NCHUNK:(c + 1) * NCHUNK],
                               accumulate=(p > 0))
        for cc in range(nb):
            _evict_add(acc_sb, ps[cc], fs, c0 + cc, T)

    # Passes S..: "loop" (default) = one runtime loop up to the pass count, each pass evicted on its own (PSUM cannot be
    # live across a runtime loop, NCC_IBIR092); "if" = unrolled, each behind a runtime branch; "all" = always run.
    # The two LNC programs must take the same control flow (GD_UNIFORM equalizes the count), else the graph hangs.
    def body_p(p):
        wg2, hg2 = gather(p)
        for c2 in range(NC):
            ps2 = nl.ndarray((T, NCHUNK), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps2, stationary=hg2, moving=wg2[0:P, c2 * NCHUNK:(c2 + 1) * NCHUNK])
            _evict_add(acc_sb, ps2, fs, c2, T)

    if S >= n_t:
        return
    if GD_DYN_MODE == "loop":
        np_reg = nisa.register_alloc()
        nisa.register_load(np_reg, npass_sb)
        nl.fori_loop(S, np_reg, body_p)
        return
    for p in range(S, n_t):
        if GD_DYN_MODE == "if":
            nl.if_else(nisa.scalar_load(npass_sb) > p, lambda _p=p: body_p(_p))
        else:
            body_p(p)


def _evict_add(acc_sb, ps, fs, c, T):
    """acc_sb[:, chunk c] += ps * fs (fs [T, 1] f32: the expert's down scale), one Vector instruction from PSUM."""
    sl = acc_sb[0:T, c * NCHUNK:(c + 1) * NCHUNK]
    if "noevict" in GD_ABL:
        nisa.tensor_copy(dst=sl, src=ps)
        return
    nisa.scalar_tensor_tensor(dst=sl, data=ps, op0=nl.multiply, operand0=fs, op1=nl.add, operand1=sl)


def _moe_pairs_gd_impl(x, rowe, up_rec, up_fac, dn_w8, dn_fac, offs, cnt, n_hsplit):
    """As _moe_pairs_impl, with the gathered fp8 down projection (dn_w8 [E, I, H] float8_e5m2, dn_fac [E, 1, H])."""
    T, H = x.shape
    E_L = up_rec.shape[0]
    I = up_fac.shape[2]
    EH = offs.shape[1]
    NW = offs.shape[2]
    assert T <= P and H % (n_hsplit * NCHUNK) == 0 and I % 1024 == 0 and dn_w8.shape[1] == I
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    nprog = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    Hs = H // n_hsplit
    y = nl.ndarray((nprog, n_hsplit, T, Hs), dtype=nl.float32, buffer=nl.shared_hbm)
    h_all = nl.ndarray((nprog, T * I), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    hT_all = nl.ndarray((nprog * (I + 1), T), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    lst_all = nl.ndarray((nprog, I + 1), dtype=nl.int32, buffer=nl.shared_hbm)
    up_f = up_rec.reshape((1, E_L * up_rec.shape[1] * up_rec.shape[2]))
    dn_rows = dn_w8.reshape((E_L * I, H))
    upfac_f = up_fac.reshape((1, E_L * I))
    dnfac_f = dn_fac.reshape((1, E_L * H))
    y_flat = y.reshape((1, nprog * n_hsplit * T * Hs))
    acc_sb = nl.ndarray((P, H), dtype=nl.float32, buffer=nl.sbuf)[0:T, 0:H]
    nisa.memset(acc_sb, 0.0)

    x_sb = nl.ndarray((P, H), dtype=nl.bfloat16, buffer=nl.sbuf)[0:T, 0:H]
    nisa.dma_copy(dst=x_sb, src=x)
    xT = nl.ndarray((P, H // 1024, 8, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    _x_to_passT(xT, x_sb, T, H)
    re_sb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)[0:T, 0:1]
    nisa.dma_copy(dst=re_sb, src=rowe)
    offs_sb = nl.ndarray((1, EH * NW), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=offs_sb, src=offs.reshape((offs.shape[0], EH * NW))[pid:pid + 1, 0:EH * NW])
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=cnt[pid:pid + 1, 0:1])
    n_reg = nisa.register_alloc()
    nisa.register_load(n_reg, cnt_sb)
    np_reg = nisa.register_alloc()
    h_row = h_all[pid:pid + 1, 0:T * I]
    zrow = nl.ndarray((1, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(zrow, 0.0)
    r_z = pid * (I + 1) + I
    nisa.dma_copy(dst=hT_all[r_z:r_z + 1, 0:T], src=zrow)
    offs_f = offs.reshape((1, offs.shape[0] * EH * NW))

    def body_e(i):
        o6 = nl.ndarray((1, NW), dtype=nl.int32, buffer=nl.sbuf)
        offs3 = offs_sb.reshape((1, EH, NW))
        nisa.tensor_copy(dst=o6, src=offs3.ap(pattern=[[EH * NW, 1], [1, NW]], offset=0, scalar_offset=i, indirect_dim=1))
        i6 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=i6, data=o6[0:1, 4:5], op0=nl.add, operand0=0)
        efi = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)[0:T, 0:1]
        nisa.dma_copy(dst=efi, src=offs_f.ap(pattern=[[0, T], [1, 1]], offset=pid * EH * NW + 5, scalar_offset=i6,
                                             indirect_dim=1))
        efb = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)[0:T, 0:1]
        nisa.tensor_copy(dst=efb, src=efi)
        msk = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)[0:T, 0:1]
        nisa.tensor_tensor(dst=msk, data1=re_sb, data2=efb, op=nl.equal)
        eI_i = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)  # e * I on every partition (offs word 1)
        nisa.dma_copy(dst=eI_i, src=offs_f.ap(pattern=[[0, P], [1, 1]], offset=pid * EH * NW + _OFF_UPF, scalar_offset=i6,
                                              indirect_dim=1))
        eI_b = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)  # exact: e * I + i < 2^24
        nisa.tensor_copy(dst=eI_b, src=eI_i)
        _proj_x8_static(h_row, None, xT, up_f, o6[0:1, _OFF_UP:_OFF_UP + 1], upfac_f, o6[0:1, _OFF_UPF:_OFF_UPF + 1],
                        H, I, T, act_relu2=True, row_scale=msk)
        h_sb = nl.ndarray((P, I), dtype=nl.bfloat16, buffer=nl.sbuf)[0:T, 0:I]
        nisa.dma_copy(dst=h_sb, src=h_row.reshape((T, I)))
        _down_gathered(acc_sb, h_sb, T, I, H, dn_rows, dnfac_f, o6[0:1, _OFF_DNF:_OFF_DNF + 1], eI_b, hT_all, lst_all,
                       pid, np_reg)

    nl.fori_loop(0, n_reg, body_e)
    for c in range(H // NCHUNK):
        col = c * NCHUNK
        o_ = pid * n_hsplit * T * Hs + (col // Hs) * T * Hs + col % Hs
        nisa.dma_copy(dst=y_flat.ap(pattern=[[Hs, T], [1, NCHUNK]], offset=o_), src=acc_sb[0:T, col:col + NCHUNK])
    return y


@_jit
def mx_moe_pairs_gd_hs_f32(x, rowe, up_rec, up_fac, dn_w8, dn_fac, offs, cnt, hspec):
    """mx_moe_pairs_hs_f32 with the ReLU^2-gathered fp8 down projection. Same inputs except dn_w8 float8_e5m2
    [E, I, H] / dn_fac f32 [E, 1, H] (repack_down_fp8); offs from pair_offsets(ids, up_rec, up_fac, dn_w8, dn_fac, H)."""
    return _moe_pairs_gd_impl(x, rowe, up_rec, up_fac, dn_w8, dn_fac, offs, cnt, hspec.shape[0])


def repack_down_fp8(q, s):
    """Release down layout q u8 [..., H, I/2] (low nibble = even input), s u8 [..., H, I/32]
    -> (w8 float8_e5m2 [..., I, H], fac f32 [..., 1, H]) with W[i, n] = w8[i, n] * fac, fac ONE power of two per
    expert (replicated along H; the gathered kernel reads fac[e, 0]).
    Exact; raises if any value does not round-trip."""
    import torch

    e2m1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
    *lead, H, half = q.shape
    I = half * 2
    v = torch.stack([e2m1[(q & 15).long()], e2m1[(q >> 4).long()]], -1).reshape(*lead, H, I)
    v = v * torch.exp2(s.float() - 127.0).repeat_interleave(32, -1)  # [.., H, I]
    mx = v.abs().amax((-1, -2), keepdim=True)  # [.., 1, 1]: one scale per expert
    sh = torch.where(mx > 0, torch.ceil(torch.log2(mx / 57344.0)), torch.zeros_like(mx))
    fac = torch.exp2(sh).expand(*lead, H, 1).squeeze(-1)  # [.., H] (all equal per expert)
    wt = (v / fac.unsqueeze(-1)).transpose(-1, -2).contiguous()  # [.., I, H]
    w8 = wt.to(torch.float8_e5m2)
    if not bool(torch.equal(w8.float(), wt)):
        raise ValueError("down weights not exact in float8_e5m2 with a per-column power-of-two scale")
    return w8, fac.unsqueeze(-2).contiguous()


def ref_moe_pairs_gd(x, rowe, up_rec, up_fac, dn_w8, dn_fac, ids, cnt, ns, offs=None):
    """Torch twin of mx_moe_pairs_gd_hs_f32 (per-program partials)."""
    import torch

    T, H = x.shape
    nprog = ids.shape[0]
    y = torch.zeros(nprog, ns, T, H // ns, dtype=torch.float32, device=x.device)
    for p in range(nprog):
        acc = torch.zeros(T, H, dtype=torch.float32, device=x.device)
        for i in range(int(cnt[p, 0])):
            e = int(ids[p, i])
            mid = int(offs[p, i, 5]) if offs is not None else e
            m = (rowe.reshape(-1) == float(mid)).to(torch.float32).unsqueeze(1)
            h = torch.relu(x.float() @ _ref_deq_x8(up_rec[e], up_fac[e])) * m
            h = (h * h).to(torch.bfloat16).float()
            acc = acc + h @ (dn_w8[e].float() * dn_fac[e].float()[0, 0])
        y[p] = acc.view(T, ns, H // ns).permute(1, 0, 2)
    return y


def _down_fp8_dense(y_f, y_off, h_sb, T, I, H, dn_rows, fac_f, fac_off, e_I, out_hs):
    """Dense fp8 down projection of one block: y[:, :] (bf16, H-split, offset y_off) = h_sb [T, I] @ W_e * s_e.
    W rows e*I .. e*I + I - 1 read contiguously (scalar offset e_I = e * I * H elements); h^T by PE transposes."""
    n_t = I // P
    hT = nl.ndarray((P, n_t, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    for j in range(n_t):
        tp = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp, data=h_sb[0:T, j * P:(j + 1) * P])
        nisa.tensor_copy(dst=hT[0:P, j, 0:T], src=tp)
    fs = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=fs, src=fac_f.ap(pattern=[[0, T], [1, 1]], offset=0, scalar_offset=fac_off, indirect_dim=1))
    dn_flat = dn_rows.reshape((1, dn_rows.shape[0] * H))
    hs, shard_stride = out_hs
    NC = H // NCHUNK
    for c0 in range(0, NC, GD_NB):
        nb = min(GD_NB, NC - c0)
        ps = [nl.ndarray((T, NCHUNK), dtype=nl.float32, buffer=nl.psum) for _ in range(nb)]
        for j in range(n_t):
            wg = nl.ndarray((P, nb * NCHUNK), dtype=nl.float8_e5m2, buffer=nl.sbuf)
            nisa.dma_copy(dst=wg, src=dn_flat.ap(pattern=[[H, P], [1, nb * NCHUNK]], offset=j * P * H + c0 * NCHUNK,
                                                 scalar_offset=e_I, indirect_dim=1))
            for cc in range(nb):
                nisa.nc_matmul(dst=ps[cc], stationary=hT[0:P, j, 0:T], moving=wg[0:P, cc * NCHUNK:(cc + 1) * NCHUNK],
                               accumulate=(j > 0))
        for cc in range(nb):
            col = (c0 + cc) * NCHUNK
            o = nl.ndarray((T, NCHUNK), dtype=y_f.dtype, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=o, data=ps[cc], op0=nl.multiply, operand0=fs)
            nisa.dma_copy(dst=y_f.ap(pattern=[[hs, T], [1, NCHUNK]], offset=(col // hs) * shard_stride + col % hs,
                                     scalar_offset=y_off, indirect_dim=1), src=o)


def _moe_blocks_fp8_impl(xg, up_rec, up_fac, dn_w8, dn_fac, offs, cnt, n_blocks, n_hsplit):
    """As _moe_blocks_impl with the fp8 down weights (dn_w8 [E, I, H] float8_e5m2, dn_fac [E, 1, H]): prefill /
    token-grouped blocks, dense down (no row gather). offs from block_offsets_fp8 (word 2 = e * I * H elements)."""
    BT = P
    NBT, H = xg.shape
    E_L = up_rec.shape[0]
    I = up_fac.shape[2]
    EH = offs.shape[1]
    NW = offs.shape[2]
    assert NBT == n_blocks * BT and H % (n_hsplit * NCHUNK) == 0 and I % 1024 == 0
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    nprog = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    Hs = H // n_hsplit
    y = nl.ndarray((n_hsplit, n_blocks, BT, Hs), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    h_all = nl.ndarray((nprog, BT * I), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    up_f = up_rec.reshape((1, E_L * up_rec.shape[1] * up_rec.shape[2]))
    dn_rows = dn_w8.reshape((E_L * I, H))
    upfac_f = up_fac.reshape((1, E_L * I))
    dnfac_f = dn_fac.reshape((1, E_L * H))
    y_f = y.reshape((1, n_hsplit * n_blocks * BT * Hs))
    xg_f = xg.reshape((1, NBT * H))
    hs_arg = (Hs, n_blocks * BT * Hs)
    offs_sb = nl.ndarray((1, EH * NW), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=offs_sb, src=offs.reshape((offs.shape[0], EH * NW))[pid:pid + 1, 0:EH * NW])
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=cnt[pid:pid + 1, 0:1])
    n_reg = nisa.register_alloc()
    nisa.register_load(n_reg, cnt_sb)
    h_row = h_all[pid:pid + 1, 0:BT * I]

    def body_b(i):
        o6 = nl.ndarray((1, NW), dtype=nl.int32, buffer=nl.sbuf)
        offs3 = offs_sb.reshape((1, EH, NW))
        nisa.tensor_copy(dst=o6, src=offs3.ap(pattern=[[EH * NW, 1], [1, NW]], offset=0, scalar_offset=i, indirect_dim=1))
        x_sb = nl.ndarray((BT, H), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=x_sb, src=xg_f.ap(pattern=[[H, BT], [1, H]], offset=0, scalar_offset=o6[0:1, _OFF_X:_OFF_X + 1],
                                            indirect_dim=1))
        xT = nl.ndarray((P, H // 1024, 8, BT), dtype=nl.bfloat16, buffer=nl.sbuf)
        _x_to_passT(xT, x_sb, BT, H)
        _proj_x8_static(h_row, None, xT, up_f, o6[0:1, _OFF_UP:_OFF_UP + 1], upfac_f, o6[0:1, _OFF_UPF:_OFF_UPF + 1],
                        H, I, BT, act_relu2=True)
        h_sb = nl.ndarray((BT, I), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=h_sb, src=h_row.reshape((BT, I)))
        _down_fp8_dense(y_f, o6[0:1, _OFF_Y:_OFF_Y + 1], h_sb, BT, I, H, dn_rows, dnfac_f,
                        o6[0:1, _OFF_DNF:_OFF_DNF + 1], o6[0:1, _OFF_DN:_OFF_DN + 1], hs_arg)

    nl.fori_loop(0, n_reg, body_b)
    return y


@_jit
def mx_moe_blocks_fp8_hs_bf16(xg, up_rec, up_fac, dn_w8, dn_fac, offs, cnt, hspec):
    """mx_moe_blocks_hs_bf16 with fp8 down weights (repack_down_fp8); offs from block_offsets_fp8."""
    return _moe_blocks_fp8_impl(xg, up_rec, up_fac, dn_w8, dn_fac, offs, cnt, xg.shape[0] // P, hspec.shape[0])


def block_offsets_fp8(ids, blocks, up_rec, up_fac, dn_w8, dn_fac, H, ns):
    """block_offsets for mx_moe_blocks_fp8_hs_bf16 (word 2 = e * I * H: dn_w8's stride is shape[1] * shape[2])."""
    return block_offsets(ids, blocks, up_rec, up_fac, dn_w8, dn_fac, H, ns)


def ref_moe_blocks_fp8_hs(xg, up_rec, up_fac, dn_w8, dn_fac, ids, blocks, cnt, ns):
    """Torch twin of mx_moe_blocks_fp8_hs_bf16."""
    import torch

    NBT, H = xg.shape
    nb = NBT // P
    y = torch.zeros(ns, nb, P, H // ns, dtype=torch.bfloat16, device=xg.device)
    for p in range(ids.shape[0]):
        for i in range(int(cnt[p, 0])):
            e, b = int(ids[p, i]), int(blocks[p, i])
            xb = xg[b * P:(b + 1) * P]
            h = torch.relu(xb.float() @ _ref_deq_x8(up_rec[e], up_fac[e]))
            h = (h * h).to(torch.bfloat16).float()
            out = (h @ (dn_w8[e].float() * dn_fac[e].float()[0, 0])).to(torch.bfloat16)
            y[:, b] = out.view(P, ns, H // ns).permute(1, 0, 2)
    return y


# ----------------------------------------------------------------------------- gathered down, two-kernel form
#
# A runtime loop or branch NESTED in the expert loop hangs the full-model graph on device (task 040; even a zero-trip
# inner loop). So: kernel A (up + ReLU^2, one top-level expert loop) writes each entry's h^T; torch builds the
# (entry, 128-row pass) work items from the active channels (static shapes); kernel B runs ONE top-level loop over
# the items (gather 128 W rows + their h^T rows, 16 matmuls, fused evict-accumulate).


def _moe_pairs_up_impl(x, rowe, up_rec, up_fac, offs, cnt, rbase):
    """hT [NPROG * EH * (I + 1), T] bf16: entry (p, i)'s h^T at rows ((p * EH + i) * (I + 1)) + [0, I), row I = 0.
    Entries past cnt[p] are not written."""
    T, H = x.shape
    E_L = up_rec.shape[0]
    I = up_fac.shape[2]
    EH = offs.shape[1]
    NW = offs.shape[2]
    n_t = I // P
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    nprog = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    hT = nl.ndarray((nprog * EH * (I + 1), T), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    h_all = nl.ndarray((nprog, T * I), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    up_f = up_rec.reshape((1, E_L * up_rec.shape[1] * up_rec.shape[2]))
    upfac_f = up_fac.reshape((1, E_L * I))
    x_sb = nl.ndarray((T, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=x_sb, src=x)
    xT = nl.ndarray((P, H // 1024, 8, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    _x_to_passT(xT, x_sb, T, H)
    re_sb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=re_sb, src=rowe)
    offs_sb = nl.ndarray((1, EH * NW), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=offs_sb, src=offs.reshape((offs.shape[0], EH * NW))[pid:pid + 1, 0:EH * NW])
    cnt_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=cnt_sb, src=cnt[pid:pid + 1, 0:1])
    n_reg = nisa.register_alloc()
    nisa.register_load(n_reg, cnt_sb)
    h_row = h_all[pid:pid + 1, 0:T * I]
    offs_f = offs.reshape((1, offs.shape[0] * EH * NW))
    zrow = nl.ndarray((1, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(zrow, 0.0)
    for i in range(EH):  # zero row I of every entry block (static)
        r = (pid * EH + i) * (I + 1) + I
        nisa.dma_copy(dst=hT[r:r + 1, 0:T], src=zrow)
    # entry i's block row base, as an element offset: (pid * EH + i) * (I + 1) * T (host: gd_row_base)
    rb = nl.ndarray((1, EH), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=rb, src=rbase[pid:pid + 1, 0:EH])
    hT_f = hT.reshape((1, nprog * EH * (I + 1) * T))

    def body_e(i):
        o6 = nl.ndarray((1, NW), dtype=nl.int32, buffer=nl.sbuf)
        offs3 = offs_sb.reshape((1, EH, NW))
        nisa.tensor_copy(dst=o6, src=offs3.ap(pattern=[[EH * NW, 1], [1, NW]], offset=0, scalar_offset=i, indirect_dim=1))
        i6 = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=i6, data=o6[0:1, 4:5], op0=nl.add, operand0=0)
        efi = nl.ndarray((T, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=efi, src=offs_f.ap(pattern=[[0, T], [1, 1]], offset=pid * EH * NW + 5, scalar_offset=i6,
                                             indirect_dim=1))
        efb = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=efb, src=efi)
        msk = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=msk, data1=re_sb, data2=efb, op=nl.equal)
        _proj_x8_static(h_row, None, xT, up_f, o6[0:1, _OFF_UP:_OFF_UP + 1], upfac_f, o6[0:1, _OFF_UPF:_OFF_UPF + 1],
                        H, I, T, act_relu2=True, row_scale=msk)
        h_sb = nl.ndarray((T, I), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=h_sb, src=h_row.reshape((T, I)))
        base = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=base, src=rb.ap(pattern=[[EH, 1], [1, 1]], offset=0, scalar_offset=i, indirect_dim=1))
        for j in range(n_t):
            tp = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp, data=h_sb[0:T, j * P:(j + 1) * P])
            tsb = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=tsb, src=tp)
            nisa.dma_copy(dst=hT_f.ap(pattern=[[T, P], [1, T]], offset=j * P * T, scalar_offset=base, indirect_dim=1),
                          src=tsb)

    nl.fori_loop(0, n_reg, body_e)
    return hT


@_jit
def mx_moe_pairs_up_hT(x, rowe, up_rec, up_fac, offs, cnt, rbase):
    """Kernel A of the two-kernel gathered down: per routed entry, h = relu2(x @ up_e) * [rowe == e], written as h^T.
    rbase int32 [NPROG, EH] from gd_row_base."""
    return _moe_pairs_up_impl(x, rowe, up_rec, up_fac, offs, cnt, rbase)


def gd_row_base(nprog, EH, I, T, device=None):
    """int32 [nprog, EH]: element offset of entry (p, i)'s h^T block in kernel A's output."""
    import torch

    r = (torch.arange(nprog, dtype=torch.int32).unsqueeze(1) * EH + torch.arange(EH, dtype=torch.int32).unsqueeze(0))
    return (r * ((I + 1) * T)).to(device).contiguous()


def _moe_gd_items_impl(hT, dn_w8, dn_fac, witems, hitems, fitems, icnt, n_hsplit):
    """Kernel B: y f32 [NPROG, NS, T, Hs] per-program partials = sum over this program's items k < icnt[p] of
    hT[hitems[p, k]]^T @ dn_rows[witems[p, k]] * fac[fitems[p, k]] (128 rows per item)."""
    NR, T = hT.shape
    E_L, I, H = dn_w8.shape
    nprog_i, MI, _ = witems.shape
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    nprog = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    Hs = H // n_hsplit
    y = nl.ndarray((nprog, n_hsplit, T, Hs), dtype=nl.float32, buffer=nl.shared_hbm)
    y_flat = y.reshape((1, nprog * n_hsplit * T * Hs))
    dn_rows = dn_w8.reshape((E_L * I, H))
    dnfac_f = dn_fac.reshape((1, E_L * H))
    wit_f = witems.reshape((nprog_i * MI * P, 1))
    hit_f = hitems.reshape((nprog_i * MI * P, 1))
    acc_sb = nl.ndarray((T, H), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(acc_sb, 0.0)
    fit_sb = nl.ndarray((1, MI), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=fit_sb, src=fitems[pid:pid + 1, 0:MI])
    rowoff = nl.ndarray((1, MI), dtype=nl.int32, buffer=nl.sbuf)  # row offset of item k in w/hitems: (pid*MI + k)*P
    nisa.iota(rowoff, pattern=[[P, MI]], offset=pid * MI * P, channel_multiplier=0)
    c_sb = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=c_sb, src=icnt[pid:pid + 1, 0:1])
    n_reg = nisa.register_alloc()
    nisa.register_load(n_reg, c_sb)
    NC = H // NCHUNK

    def body_k(k):
        ro = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ro, src=rowoff.ap(pattern=[[MI, 1], [1, 1]], offset=0, scalar_offset=k, indirect_dim=1))
        fo = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=fo, src=fit_sb.ap(pattern=[[MI, 1], [1, 1]], offset=0, scalar_offset=k, indirect_dim=1))
        wcol = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=wcol, src=wit_f.ap(pattern=[[1, P], [1, 1]], offset=0, scalar_offset=ro, indirect_dim=0))
        hcol = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=hcol, src=hit_f.ap(pattern=[[1, P], [1, 1]], offset=0, scalar_offset=ro, indirect_dim=0))
        fs = nl.ndarray((T, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=fs, src=dnfac_f.ap(pattern=[[0, T], [1, 1]], offset=0, scalar_offset=fo, indirect_dim=1))
        wg = nl.ndarray((P, H), dtype=nl.float8_e5m2, buffer=nl.sbuf)
        nisa.dma_copy(dst=wg, src=dn_rows.ap(pattern=[[H, P], [1, H]], offset=0, vector_offset=wcol, indirect_dim=0))
        hg = nl.ndarray((P, T), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=hg, src=hT.ap(pattern=[[T, P], [1, T]], offset=0, vector_offset=hcol, indirect_dim=0))
        for c in range(NC):
            ps = nl.ndarray((T, NCHUNK), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ps, stationary=hg, moving=wg[0:P, c * NCHUNK:(c + 1) * NCHUNK])
            sl = acc_sb[0:T, c * NCHUNK:(c + 1) * NCHUNK]
            nisa.scalar_tensor_tensor(dst=sl, data=ps, op0=nl.multiply, operand0=fs, op1=nl.add, operand1=sl)

    nl.fori_loop(0, n_reg, body_k)
    for c in range(NC):
        col = c * NCHUNK
        o_ = pid * n_hsplit * T * Hs + (col // Hs) * T * Hs + col % Hs
        nisa.dma_copy(dst=y_flat.ap(pattern=[[Hs, T], [1, NCHUNK]], offset=o_), src=acc_sb[0:T, col:col + NCHUNK])
    return y


@_jit
def mx_moe_gd_items_hs_f32(hT, dn_w8, dn_fac, witems, hitems, fitems, icnt, hspec):
    """Kernel B of the two-kernel gathered down (see gd_items)."""
    return _moe_gd_items_impl(hT, dn_w8, dn_fac, witems, hitems, fitems, icnt, hspec.shape[0])


def gd_items(hT, ids, cnt, I, H, nprog):
    """Torch (static shapes, no host sync): the (entry, pass) work items of kernel B from kernel A's h^T.

    hT [nprog * EH * (I + 1), T]; ids [nprog, EH] local expert ids; cnt [nprog, 1] entries per program.
    Returns witems / hitems int32 [nprog, MI, 128] (W row ids e * I + c, hT row ids; pad -> the entry's zero row),
    fitems int32 [nprog, MI] (e * H), icnt int32 [nprog, 1]; MI = EH * I / 128."""
    import torch

    EH = ids.shape[1]
    T = hT.shape[1]
    dev = hT.device
    n_t = I // P
    h4 = hT.view(nprog, EH, I + 1, T)[:, :, :I]
    ent_ok = torch.arange(EH, device=dev).unsqueeze(0) < cnt.to(torch.long)  # [nprog, EH]
    act = (h4.float().abs().sum(-1) > 0) & ent_ok.unsqueeze(-1)  # [nprog, EH, I]
    a32 = act.to(torch.int32)
    pos = torch.cumsum(a32, -1) - 1  # slot of each active channel
    n_e = a32.sum(-1)  # [nprog, EH]
    chan = torch.arange(I, device=dev, dtype=torch.int32).expand(nprog, EH, I)
    slot = torch.where(act, pos, torch.full_like(pos, I))  # inactive -> dump slot I
    lst = torch.full((nprog, EH, I + 1), I, dtype=torch.int32, device=dev).scatter(-1, slot.to(torch.long), chan)[..., :I]
    npass = (n_e + (P - 1)) // P  # [nprog, EH]
    # items (p, i, q): valid iff q < npass[p, i]; compact per program in (i, q) order
    q = torch.arange(n_t, device=dev, dtype=torch.int32)
    valid = (q.view(1, 1, n_t) < npass.unsqueeze(-1)).reshape(nprog, EH * n_t)  # [nprog, EH * n_t]
    v32 = valid.to(torch.int32)
    ipos = torch.where(valid, torch.cumsum(v32, -1) - 1, torch.full_like(v32, EH * n_t))
    MI = EH * n_t
    # per (i, q) candidate: its 128 channels
    lst_q = lst.view(nprog, EH, n_t, P)  # [nprog, EH, n_t, 128]
    e = ids.to(torch.int32)
    w_c = torch.clamp(lst_q, max=I - 1) + (e * I).view(nprog, EH, 1, 1)
    blk = (torch.arange(nprog, device=dev, dtype=torch.int32).view(nprog, 1) * EH
           + torch.arange(EH, device=dev, dtype=torch.int32).view(1, EH)) * (I + 1)  # [nprog, EH]
    h_c = lst_q + blk.view(nprog, EH, 1, 1)
    f_c = (e * H).view(nprog, EH, 1).expand(nprog, EH, n_t)
    idx = ipos.to(torch.long).view(nprog, MI, 1).expand(nprog, MI, P)
    witems = torch.zeros(nprog, MI + 1, P, dtype=torch.int32, device=dev).scatter(
        1, idx, w_c.reshape(nprog, MI, P))[:, :MI]
    hitems = torch.zeros(nprog, MI + 1, P, dtype=torch.int32, device=dev).scatter(
        1, idx, h_c.reshape(nprog, MI, P))[:, :MI]
    fitems = torch.zeros(nprog, MI + 1, dtype=torch.int32, device=dev).scatter(
        1, ipos.to(torch.long), f_c.reshape(nprog, MI))[:, :MI]
    n_it = v32.sum(-1, keepdim=True).to(torch.int32)  # [nprog, 1]
    # EQUAL trip counts on every program (LNC programs of one core must run the same loop count, as split_routed):
    # pad each program to the max with zero items (hT zero row of its first entry block, W row 0, scale 0)
    icnt = n_it.amax(0, keepdim=True).expand(nprog, 1).contiguous()
    k = torch.arange(MI, device=dev, dtype=torch.int32).unsqueeze(0)
    pad = k >= n_it  # [nprog, MI]
    zrow = (torch.arange(nprog, device=dev, dtype=torch.int32) * EH * (I + 1) + I).view(nprog, 1, 1)
    hitems = torch.where(pad.unsqueeze(-1), zrow.expand(nprog, MI, P), hitems)
    witems = torch.where(pad.unsqueeze(-1), torch.zeros_like(witems), witems)
    fitems = torch.where(pad, torch.zeros_like(fitems), fitems)
    return witems.contiguous(), hitems.contiguous(), fitems.contiguous(), icnt


def ref_moe_pairs_up_hT(x, rowe, up_rec, up_fac, ids, cnt, offs):
    """Torch twin of mx_moe_pairs_up_hT (unwritten entries are zero here)."""
    import torch

    T, H = x.shape
    nprog, EH = ids.shape
    I = up_fac.shape[2]
    hT = torch.zeros(nprog * EH * (I + 1), T, dtype=torch.bfloat16, device=x.device)
    for p in range(nprog):
        for i in range(int(cnt[p, 0])):
            e = int(ids[p, i])
            m = (rowe.reshape(-1) == float(int(offs[p, i, 5]))).to(torch.float32).unsqueeze(1)
            h = torch.relu(x.float() @ _ref_deq_x8(up_rec[e], up_fac[e])) * m
            r0 = (p * EH + i) * (I + 1)
            hT[r0:r0 + I] = (h * h).to(torch.bfloat16).t()
    return hT


def ref_moe_gd_items(hT, dn_w8, dn_fac, witems, hitems, fitems, icnt, ns):
    """Torch twin of mx_moe_gd_items_hs_f32."""
    import torch

    E_L, I, H = dn_w8.shape
    T = hT.shape[1]
    nprog = witems.shape[0]
    rows = (dn_w8.float() * dn_fac.float()[:, :, 0:1]).reshape(E_L * I, H)
    y = torch.zeros(nprog, ns, T, H // ns, dtype=torch.float32, device=hT.device)
    for p in range(nprog):
        acc = torch.zeros(T, H, dtype=torch.float32, device=hT.device)
        for k in range(int(icnt[p, 0])):
            hg = hT[hitems[p, k].long()].float()  # [128, T]
            acc = acc + hg.t() @ rows[witems[p, k].long()]
        y[p] = acc.view(T, ns, H // ns).permute(1, 0, 2)
    return y
