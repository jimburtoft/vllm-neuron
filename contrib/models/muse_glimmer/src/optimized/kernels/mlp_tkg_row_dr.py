"""Decode (TKG) FP8 MLP, ROW-quantized weights, double_row matmuls, LNC=2 I-shard.

Adapted from nki-library tag 2.34 ``core/mlp/mlp_tkg/llama3_70b_high_batch.py``
(Apache-2.0). That kernel is a STATIC-FP8, T=256, H=8192, I=3584 specialization;
this one keeps its structure (I-shard across the two LNC cores, 16-deep gate/up
weight prefetch ring, double_row 3-D ``[K/2, 2, *]`` operand layout, cross-core
exchange of the down partials) and changes:

* Quantization is ROW: per-output-channel weight scales (``gate_w_scale`` /
  ``up_w_scale`` [128, I], ``down_w_scale`` [128, H], all rows identical) and
  DYNAMIC per-token activation quant (s_t = max(amax_t / 240, 1e-12),
  q = clamp(x * (1/s_t), +/-240) -> fp8 e4m3) for both the hidden and the
  intermediate. Both matmul operands are fp8, so every gate/up/down matmul runs
  in ``double_row`` perf mode (2x PE rate vs bf16 stationary x fp8 moving).
* T = B (decode, s_active 1) is 1..128: a single token block that BOTH cores
  need. Each core loads and quantizes the full [T, H] hidden itself (no hidden
  exchange). T is padded internally to Tp = next multiple of 16 (double_row
  needs stationary free size >= 16 and % 16 == 0); pad rows are zero, quantize
  to 0 and are never stored.
* I is sharded: core c owns I[c*I/2 : (c+1)*I/2] of gate/up (columns) and down
  (rows). The intermediate is quantized per token over the LOCAL I half; each
  core dequantizes its own down partial (psum * s_t(inter) * down_w_scale[h])
  BEFORE the cross-core add, so the two different per-core scales are exact.
* Down reduce-scatter: core c owns output columns H[c*H/2 : (c+1)*H/2]. Each
  core first computes the OTHER core's half of its partial (fp32), ships it with
  one ``sendrecv`` (overlapping its own-half matmuls), then adds the received
  partial into its own half, casts to bf16 and stores its half.
* Local I = 2496 is 19.5 x 128 (not a multiple of 256). The down contraction is
  split into 128-row K slices (the last one 64 rows) and padded to an even slice
  count with zero rows in BOTH operands (memset once, never overwritten), so all
  down matmuls are double_row (``_DOWN_TAIL_MODE = "pad"``). The alternative
  ``"plain"`` mode runs double_row on the full slice pairs and plain (perf_mode
  none) matmuls for the leftover slices, accumulating into the same PSUM tile.
  Gate/up I chunks are 512 wide with a short last chunk (2496 = 4*512 + 448).

No norm, no bias, SiLU, bf16 output. Inputs: hidden [1, T, H] (or [T, H]) bf16,
gate_w / up_w [H, I] float8_e4m3, down_w [I, H] float8_e4m3, scales fp32.
"""

import nki
import nki.isa as nisa
import nki.language as nl
import nki.lnc as lnc

from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import div_ceil, get_program_sharding_info

_P_MAX = 128
_FP8_MAX = 240.0
_SCALE_EPS = 1e-12
_I_CHUNK = 512  # gate/up moving free size (one fp32 PSUM bank)
_H_CHUNK = 512  # down moving free size (one fp32 PSUM bank)
# MUSE_GLIMMER_MLP_DR_DGE: "hwdge" puts the weight / scale DMAs on hardware DGE (the default leaves them on
# GpSimd software DGE, qGpSimdDynamic, which sets the DMA rate of this weight-streaming kernel).
# "none" = static DMA: the runtime builds the descriptors before execution (nkilib mlp_tkg / llama3_70b_high_batch
# use it for their weight loads).
_DGE = None
_DGE_ENV = __import__("os").environ.get("MUSE_GLIMMER_MLP_DR_DGE", "").strip().lower()
if _DGE_ENV == "hwdge":
    _DGE = nisa.dge_mode.hwdge
elif _DGE_ENV == "none":
    _DGE = nisa.dge_mode.none
_DGE_KW = {} if _DGE is None else {"dge_mode": _DGE}
_WRING = 16  # gate/up weight ring depth (H-pair slices)
_DRING = int(
    __import__("os").environ.get("MUSE_GLIMMER_MLP_DR_DRING", "4") or 4
)  # down ring depth (H chunks)
# MUSE_GLIMMER_MLP_DR_DOWN_Q=hwdge: put only the DOWN weight DMAs on hardware DGE (Sync queue), so they do not queue
# in order behind the gate/up ring descriptors on the GpSimd software queue.
_DOWN_DGE_KW = (
    {"dge_mode": nisa.dge_mode.hwdge}
    if __import__("os").environ.get("MUSE_GLIMMER_MLP_DR_DOWN_Q", "").strip().lower()
    == "hwdge"
    else _DGE_KW
)
# MUSE_GLIMMER_MLP_DR_DOWN_DMA=<cols> (default 1664 = H/4 at H 6656) / _DOWN_RING=<n> (default 3): load the down
# weights in DMA chunks of <cols> H columns into an n-deep ring; the 512-column matmuls run over sub-slices of the
# loaded chunk. Longer contiguous runs per partition -> larger descriptors: trn2 device time -7.8 % at T=128 vs the
# 512-column chunks (0 = one DMA per 512-column matmul chunk, 4-deep ring).
_DOWN_DMA = int(
    __import__("os").environ.get("MUSE_GLIMMER_MLP_DR_DOWN_DMA", "1664") or 0
)
_DOWN_TAIL = int(
    __import__("os").environ.get("MUSE_GLIMMER_MLP_DR_DOWN_TAIL", "0") or 0
)
# "pad": zero-pad the down K slices to an even count -> all double_row.
# "plain": double_row on full slice pairs, plain matmul for leftover slices.
_DOWN_TAIL_MODE = "pad"


# MUSE_GLIMMER_MLP_DR_SCALE_BCAST=1: load ONE row of each (row-identical) [128, N] scale slice and broadcast it to the
# Tp partitions on chip (nc_stream_shuffle), instead of DMAing Tp identical rows (~6 MB per core per call at T=128).
# "pe": TensorE broadcast instead (ones[1, Tp] x row[1, N] matmul into PSUM; exact for a 1-term contraction).
_SCALE_BCAST_MODE = (
    __import__("os").environ.get("MUSE_GLIMMER_MLP_DR_SCALE_BCAST", "0").strip().lower()
)
_SCALE_BCAST = _SCALE_BCAST_MODE in ("1", "pe")


def _load_scale_rows(dst, scale_hbm, row_len, offset, n_cols, Tp):
    """dst[0:Tp, 0:n_cols] = scale_hbm[0, offset:offset + n_cols] on every partition."""
    if not _SCALE_BCAST:
        nisa.dma_copy(
            dst=dst[0:Tp, 0:n_cols],
            src=scale_hbm.ap(pattern=[[row_len, Tp], [1, n_cols]], offset=offset),
            **_DGE_KW,
        )
        return
    row = nl.ndarray((1, n_cols), dtype=scale_hbm.dtype, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=row[0:1, 0:n_cols],
        src=scale_hbm.ap(pattern=[[row_len, 1], [1, n_cols]], offset=offset),
        **_DGE_KW,
    )
    if _SCALE_BCAST_MODE == "pe":
        ones = nl.ndarray((1, _P_MAX), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=ones[0:1, 0:Tp], value=1.0)
        for c0 in range(0, n_cols, 512):
            cw = min(512, n_cols - c0)
            bp = nl.ndarray((_P_MAX, 512), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(
                dst=bp[0:Tp, 0:cw],
                stationary=ones[0:1, 0:Tp],
                moving=row[0:1, c0 : c0 + cw],
            )
            nisa.tensor_copy(dst=dst[0:Tp, c0 : c0 + cw], src=bp[0:Tp, 0:cw])
        return
    for q in range(div_ceil(Tp, 32)):
        npar = min(32, Tp - q * 32)
        nisa.nc_stream_shuffle(
            src=row[0:1, 0:n_cols],
            dst=dst[q * 32 : q * 32 + npar, 0:n_cols],
            shuffle_mask=[0] * 32,
        )


def _quant_scale_rows(src, s_out, n_rows, n_cols, n_chunk):
    """Per-row dynamic fp8 quant scale: s = max(amax/240, eps); returns 1/s.

    The |src| row max is taken in ``n_chunk`` column chunks (small scratch tile,
    same dtype as ``src`` so the amax is exact), then reduced across chunks.
    ``s_out`` [n_rows, 1] fp32 receives the dequant scale s.
    """
    cw = div_ceil(n_cols, n_chunk)
    parts = nl.ndarray((_P_MAX, n_chunk), dtype=nl.float32, buffer=nl.sbuf)
    scratch = nl.ndarray((_P_MAX, cw), dtype=src.dtype, buffer=nl.sbuf)
    for c in range(n_chunk):
        cs = c * cw
        ce = min(cs + cw, n_cols)
        nisa.tensor_scalar_reduce(
            dst=scratch[0:n_rows, 0 : ce - cs],
            data=src[0:n_rows, cs:ce],
            op0=nl.abs,
            operand0=0.0,
            reduce_op=nl.maximum,
            reduce_res=parts[0:n_rows, c : c + 1],
        )
    amax = nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_reduce(
        dst=amax[0:n_rows, 0:1],
        op=nl.maximum,
        data=parts[0:n_rows, 0:n_chunk],
        axis=1,
        keepdims=True,
    )
    nisa.tensor_scalar(
        dst=s_out[0:n_rows, 0:1],
        data=amax[0:n_rows, 0:1],
        op0=nl.multiply,
        operand0=1.0 / _FP8_MAX,
        op1=nl.maximum,
        operand1=_SCALE_EPS,
    )
    inv = nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.reciprocal(dst=inv[0:n_rows, 0:1], data=s_out[0:n_rows, 0:1])
    return inv


@nki.jit
def mlp_tkg_row_dr(
    hidden, gate_w, up_w, down_w, gate_w_scale, up_w_scale, down_w_scale
):
    """@nki.jit entry: see ``mlp_tkg_row_dr_body``."""
    return mlp_tkg_row_dr_body(
        hidden, gate_w, up_w, down_w, gate_w_scale, up_w_scale, down_w_scale
    )


def mlp_tkg_row_dr_prefetch(gate_w, I: int, H: int, n_pre: int = _WRING - 1):
    """Allocate the gate/up weight ring and issue the first ``_WRING - 1`` gate slices.

    Called by a fused kernel BEFORE its attention part so the gate weights stream while attention
    runs; pass the result to ``mlp_tkg_row_dr_body(..., ring=...)``.
    """
    _, n_prgs, prg_id = get_program_sharding_info()
    H0 = _P_MAX
    I_local = I // n_prgs
    i_start = prg_id * I_local
    n_pair_h = (H // H0) // 2
    gw_pat = [[I, H0], [H0 * I, 2], [1, I_local]]
    w_ring = []
    for _s in range(_WRING):
        w_ring.append(nl.ndarray((H0, 2, I_local), dtype=gate_w.dtype, buffer=nl.sbuf))
    n_pre = min(n_pre, _WRING - 1, n_pair_h)
    for s in range(n_pre):
        nisa.dma_copy(
            dst=w_ring[s][0:H0, 0:2, 0:I_local],
            src=gate_w.ap(pattern=gw_pat, offset=s * 2 * H0 * I + i_start),
            **_DGE_KW,
        )
    return w_ring, n_pre


def mlp_tkg_row_dr_body(
    hidden, gate_w, up_w, down_w, gate_w_scale, up_w_scale, down_w_scale, ring=None
):
    """ROW-FP8 double_row decode MLP: out = (silu(x Wg) * (x Wu)) Wd, LNC=2 I-shard.

    Args:
        hidden: [1, T, H] or [T, H] bf16, T in 1..128.
        gate_w, up_w: [H, I] float8_e4m3 (per-output-channel quantized).
        down_w: [I, H] float8_e4m3.
        gate_w_scale, up_w_scale: [128, I] fp32 (identical rows).
        down_w_scale: [128, H] fp32 (identical rows).

    Returns:
        [1, T, H] bf16 output in shared HBM.
    """
    H = hidden.shape[-1]
    T = hidden.shape[-2]
    I = gate_w.shape[1]
    H0 = _P_MAX
    H1 = H // H0
    Tp = max(16, div_ceil(T, 16) * 16)

    _, n_prgs, prg_id = get_program_sharding_info()
    kernel_assert(n_prgs == 2, f"mlp_tkg_row_dr requires LNC=2 ({n_prgs=})")
    kernel_assert(1 <= T <= _P_MAX, f"T must be in 1..128 ({T=})")
    kernel_assert(H % H0 == 0 and H1 % 2 == 0, f"H must be a multiple of 256 ({H=})")
    kernel_assert(
        tuple(gate_w.shape) == (H, I) and tuple(up_w.shape) == (H, I),
        "gate/up must be [H, I]",
    )
    kernel_assert(tuple(down_w.shape) == (I, H), "down must be [I, H]")
    kernel_assert(I % (2 * 64) == 0, f"I must split into two 64-aligned halves ({I=})")
    kernel_assert(H % 2 == 0, f"H must be even ({H=})")

    output = nl.ndarray((1, T, H), dtype=nl.bfloat16, buffer=nl.shared_hbm)

    I_local = I // n_prgs
    i_start = prg_id * I_local
    other = 1 - prg_id
    n_pair_h = H1 // 2
    n_ic = div_ceil(I_local, _I_CHUNK)

    # down K slicing of the local I rows: n_full 128-row slices + optional tail
    n_full = I_local // _P_MAX
    k_tail = I_local - n_full * _P_MAX
    n_sl = n_full + (1 if k_tail > 0 else 0)
    n_sl_pad = n_sl + (n_sl % 2)  # even slice count for "pad" mode

    # ---------------- gate weight ring: kick off prefetch first ----------------
    gw_pat = [[I, H0], [H0 * I, 2], [1, I_local]]
    WLEAD = _WRING - 1  # strictly < ring depth (see template note)
    if ring is not None:
        w_ring, n_done = (
            ring  # first n_done gate slices already issued (mlp_tkg_row_dr_prefetch)
        )
        for s in range(n_done, min(WLEAD, n_pair_h)):
            nisa.dma_copy(
                dst=w_ring[s][0:H0, 0:2, 0:I_local],
                src=gate_w.ap(pattern=gw_pat, offset=s * 2 * H0 * I + i_start),
                **_DGE_KW,
            )
    else:
        w_ring = []
        for _s in range(_WRING):
            w_ring.append(
                nl.ndarray((H0, 2, I_local), dtype=gate_w.dtype, buffer=nl.sbuf)
            )
        for s in range(min(WLEAD, n_pair_h)):
            nisa.dma_copy(
                dst=w_ring[s][0:H0, 0:2, 0:I_local],
                src=gate_w.ap(pattern=gw_pat, offset=s * 2 * H0 * I + i_start),
                **_DGE_KW,
            )

    # ---------------- hidden: load, per-token fp8 quant, transpose ----------------
    ht = nl.ndarray((_P_MAX, H), dtype=nl.bfloat16, buffer=nl.sbuf)
    if Tp > T:
        nisa.memset(dst=ht[0:Tp, 0:H], value=0.0)
    nisa.dma_copy(
        dst=ht[0:T, 0:H], src=hidden.ap(pattern=[[H, T], [1, H]], offset=0), **_DGE_KW
    )
    s_hid = nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    inv_hid = _quant_scale_rows(ht, s_hid, Tp, H, 4)
    qhid = ht  # quantized in place (bf16 holds every fp8 value exactly)

    # hidden_sb[h0, h1, t] = fp8 q(x)[t, h1*128 + h0]
    hidden_sb = nl.ndarray((H0, H1, Tp), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    QG = 4  # h1 slices per quant chunk (quant chunk c+1 overlaps transposes of c)
    for c0 in range(0, H1, QG):
        c1 = min(c0 + QG, H1)
        cs = c0 * H0
        ce = c1 * H0
        nisa.tensor_scalar(
            dst=qhid[0:Tp, cs:ce],
            data=ht[0:Tp, cs:ce],
            op0=nl.multiply,
            operand0=inv_hid[0:Tp, 0:1],
            op1=nl.minimum,
            operand1=_FP8_MAX,
            engine=nisa.engine.vector,
        )
        nisa.tensor_scalar(
            dst=qhid[0:Tp, cs:ce],
            data=qhid[0:Tp, cs:ce],
            op0=nl.maximum,
            operand0=-_FP8_MAX,
            engine=nisa.engine.vector,
        )
        for h1 in range(c0, c1):
            hs = h1 * H0
            tp = nl.ndarray((H0, _P_MAX), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_transpose(dst=tp[0:H0, 0:Tp], data=qhid[0:Tp, hs : hs + H0])
            nisa.tensor_copy(dst=hidden_sb[0:H0, h1, 0:Tp], src=tp[0:H0, 0:Tp])

    # ---------------- down weight ring (allocated now, prefetched during up) ----------------
    # chunk order: the OTHER core's H half first (it is sent), then my own half.
    Hh = H // 2
    # DMA chunks (dchunks): (hb, width); matmul chunks (chunks): (hb, h_sz, is_own, dma_idx, col_in_dma)
    # a chunk width that does not divide this core's H half falls back to 512-column chunks
    DW = _DOWN_DMA if (_DOWN_DMA > 0 and Hh % _DOWN_DMA == 0) else _H_CHUNK
    ring_n = (
        int(__import__("os").environ.get("MUSE_GLIMMER_MLP_DR_DOWN_RING", "3") or 3)
        if DW != _H_CHUNK
        else _DRING
    )
    dchunks = []
    chunks = []
    for half in (other, prg_id):
        # MUSE_GLIMMER_MLP_DR_DOWN_TAIL=<cols>: the last <cols> columns of my own half get their own (small) DMA chunk,
        # so the matmuls left after the last weight DMA lands are few (shorter kernel tail).
        widths = []
        main = Hh - (_DOWN_TAIL if (half == prg_id and 0 < _DOWN_TAIL < Hh) else 0)
        for db in range(0, main, DW):
            widths.append(min(DW, main - db))
        if main < Hh:
            widths.append(Hh - main)
        db = half * Hh
        for dw_w in widths:
            di = len(dchunks)
            dchunks.append((db, dw_w))
            for hb in range(db, db + dw_w, _H_CHUNK):
                chunks.append(
                    (hb, min(_H_CHUNK, db + dw_w - hb), half == prg_id, di, hb - db)
                )
            db += dw_w
    n_chunks = len(chunks)
    n_dchunks = len(dchunks)
    d_ring = []
    for _d in range(ring_n):
        d_ring.append(
            nl.ndarray((_P_MAX, n_sl_pad, DW), dtype=down_w.dtype, buffer=nl.sbuf)
        )
    if _DOWN_TAIL_MODE == "pad":
        # zero the padded K rows once; the per-chunk DMAs never touch them
        for d in range(ring_n):
            if k_tail > 0:
                nisa.memset(
                    dst=d_ring[d][k_tail:_P_MAX, n_full : n_full + 1, 0:DW],
                    value=0.0,
                )
            if n_sl_pad > n_sl:
                nisa.memset(dst=d_ring[d][0:_P_MAX, n_sl:n_sl_pad, 0:DW], value=0.0)

    DLEAD = ring_n - 1

    def _load_down_chunk(c):
        hb, h_sz = dchunks[c]
        dw = d_ring[c % ring_n]
        if n_full > 0:
            nisa.dma_copy(
                dst=dw[0:_P_MAX, 0:n_full, 0:h_sz],
                src=down_w.ap(
                    pattern=[[H, _P_MAX], [_P_MAX * H, n_full], [1, h_sz]],
                    offset=i_start * H + hb,
                ),
                **_DOWN_DGE_KW,
            )
        if k_tail > 0:
            nisa.dma_copy(
                dst=dw[0:k_tail, n_full : n_full + 1, 0:h_sz],
                src=down_w.ap(
                    pattern=[[H, k_tail], [H, 1], [1, h_sz]],
                    offset=(i_start + n_full * _P_MAX) * H + hb,
                ),
                **_DOWN_DGE_KW,
            )

    # ---------------- gate / up projections ----------------
    # gate pass: act_sb = silu(psum * s_t * wg[i]) * wu[i]
    # up pass:   act_sb = (psum * s_t) * act_sb           (= inter, fp32)
    act_sb = nl.ndarray((_P_MAX, I_local), dtype=nl.float32, buffer=nl.sbuf)
    for pass_id in range(2):
        w_tensor = gate_w if pass_id == 0 else up_w
        if pass_id == 1:
            for s in range(min(WLEAD, n_pair_h)):
                nisa.dma_copy(
                    dst=w_ring[s][0:H0, 0:2, 0:I_local],
                    src=w_tensor.ap(pattern=gw_pat, offset=s * 2 * H0 * I + i_start),
                    **_DGE_KW,
                )
            # down weights stream behind the up weights
            for c in range(min(DLEAD, n_dchunks)):
                _load_down_chunk(c)
        # one PSUM tile (bank) per I chunk: each is its own accumulation group
        ps = []
        for _ic in range(n_ic):
            ps.append(nl.ndarray((_P_MAX, _I_CHUNK), dtype=nl.float32, buffer=nl.psum))
        for j in range(n_pair_h):
            gwh = w_ring[j % _WRING]
            nxt = j + WLEAD
            if nxt < n_pair_h:
                nisa.dma_copy(
                    dst=w_ring[nxt % _WRING][0:H0, 0:2, 0:I_local],
                    src=w_tensor.ap(pattern=gw_pat, offset=nxt * 2 * H0 * I + i_start),
                    **_DGE_KW,
                )
            for ic in range(n_ic):
                ic0 = ic * _I_CHUNK
                ic_sz = min(_I_CHUNK, I_local - ic0)
                nisa.nc_matmul(
                    dst=ps[ic][0:Tp, 0:ic_sz],
                    stationary=hidden_sb[0:H0, 2 * j : 2 * j + 2, 0:Tp],
                    moving=gwh[0:H0, 0:2, ic0 : ic0 + ic_sz],
                    accumulate=(j > 0),
                    perf_mode=nisa.matmul_perf_mode.double_row,
                )
        if pass_id == 0:
            for ic in range(n_ic):
                ic0 = ic * _I_CHUNK
                ic_sz = min(_I_CHUNK, I_local - ic0)
                # [Tp, ic_sz] slices of the (row-identical) [128, I] scale tensors
                wsg = nl.ndarray(
                    (_P_MAX, _I_CHUNK), dtype=gate_w_scale.dtype, buffer=nl.sbuf
                )
                wsu = nl.ndarray(
                    (_P_MAX, _I_CHUNK), dtype=up_w_scale.dtype, buffer=nl.sbuf
                )
                _load_scale_rows(wsg, gate_w_scale, I, i_start + ic0, ic_sz, Tp)
                _load_scale_rows(wsu, up_w_scale, I, i_start + ic0, ic_sz, Tp)
                a = act_sb[0:Tp, ic0 : ic0 + ic_sz]
                nisa.scalar_tensor_tensor(
                    dst=a,
                    data=ps[ic][0:Tp, 0:ic_sz],
                    op0=nl.multiply,
                    operand0=s_hid[0:Tp, 0:1],
                    op1=nl.multiply,
                    operand1=wsg[0:Tp, 0:ic_sz],
                )
                nisa.activation(dst=a, op=nl.silu, data=a)
                nisa.tensor_tensor(
                    dst=a, data1=a, data2=wsu[0:Tp, 0:ic_sz], op=nl.multiply
                )
        else:
            for ic in range(n_ic):
                ic0 = ic * _I_CHUNK
                ic_sz = min(_I_CHUNK, I_local - ic0)
                a = act_sb[0:Tp, ic0 : ic0 + ic_sz]
                nisa.scalar_tensor_tensor(
                    dst=a,
                    data=ps[ic][0:Tp, 0:ic_sz],
                    op0=nl.multiply,
                    operand0=s_hid[0:Tp, 0:1],
                    op1=nl.multiply,
                    operand1=a,
                )

    # ---------------- inter: per-token fp8 quant over the local I half, transpose ----------------
    qint = nl.ndarray((_P_MAX, I_local), dtype=nl.bfloat16, buffer=nl.sbuf)
    s_int = nl.ndarray((_P_MAX, 1), dtype=nl.float32, buffer=nl.sbuf)
    inv_int = _quant_scale_rows(act_sb, s_int, Tp, I_local, n_ic)
    nisa.tensor_scalar(
        dst=qint[0:Tp, 0:I_local],
        data=act_sb[0:Tp, 0:I_local],
        op0=nl.multiply,
        operand0=inv_int[0:Tp, 0:1],
        op1=nl.minimum,
        operand1=_FP8_MAX,
    )
    nisa.tensor_scalar(
        dst=qint[0:Tp, 0:I_local],
        data=qint[0:Tp, 0:I_local],
        op0=nl.maximum,
        operand0=-_FP8_MAX,
    )

    # inter_sb[k0, slice, t] = fp8 q(inter)[t, slice*128 + k0]
    inter_sb = nl.ndarray((_P_MAX, n_sl_pad, Tp), dtype=nl.float8_e4m3, buffer=nl.sbuf)
    if _DOWN_TAIL_MODE == "pad":
        if k_tail > 0:
            nisa.memset(
                dst=inter_sb[k_tail:_P_MAX, n_full : n_full + 1, 0:Tp], value=0.0
            )
        if n_sl_pad > n_sl:
            nisa.memset(dst=inter_sb[0:_P_MAX, n_sl:n_sl_pad, 0:Tp], value=0.0)
    for it in range(n_sl):
        s0 = it * _P_MAX
        k_sz = min(_P_MAX, I_local - s0)
        tp = nl.ndarray((_P_MAX, _P_MAX), dtype=nl.bfloat16, buffer=nl.psum)
        nisa.nc_transpose(dst=tp[0:k_sz, 0:Tp], data=qint[0:Tp, s0 : s0 + k_sz])
        nisa.tensor_copy(dst=inter_sb[0:k_sz, it, 0:Tp], src=tp[0:k_sz, 0:Tp])

    # down matmul schedule: list of (slice_lo, n_slices(1|2), k_rows, double_row)
    mm_sched = []
    if _DOWN_TAIL_MODE == "pad":
        for jj in range(n_sl_pad // 2):
            mm_sched.append((2 * jj, 2, _P_MAX, True))
    else:
        for jj in range(n_full // 2):
            mm_sched.append((2 * jj, 2, _P_MAX, True))
        if n_full % 2 == 1:
            mm_sched.append((n_full - 1, 1, _P_MAX, False))
        if k_tail > 0:
            mm_sched.append((n_full, 1, k_tail, False))

    # ---------------- down projection, partial exchange, store ----------------
    send_buf = nl.ndarray((_P_MAX, Hh), dtype=nl.float32, buffer=nl.sbuf)
    recv_buf = nl.ndarray((_P_MAX, Hh), dtype=nl.float32, buffer=nl.sbuf)
    for c in range(n_chunks):
        hb, h_sz, own, di, col0 = chunks[c]
        if col0 == 0:
            nxt = di + DLEAD
            if nxt < n_dchunks:
                _load_down_chunk(nxt)
        dw = d_ring[di % ring_n].slice(dim=2, start=col0, end=col0 + h_sz)
        dsc = nl.ndarray((_P_MAX, _H_CHUNK), dtype=down_w_scale.dtype, buffer=nl.sbuf)
        _load_scale_rows(dsc, down_w_scale, H, hb, h_sz, Tp)
        dps = nl.ndarray((_P_MAX, _H_CHUNK), dtype=nl.float32, buffer=nl.psum)
        for m, (lo, ns, k_rows, dr) in enumerate(mm_sched):
            if dr:
                nisa.nc_matmul(
                    dst=dps[0:Tp, 0:h_sz],
                    stationary=inter_sb[0:_P_MAX, lo : lo + 2, 0:Tp],
                    moving=dw[0:_P_MAX, lo : lo + 2, 0:h_sz],
                    accumulate=(m > 0),
                    perf_mode=nisa.matmul_perf_mode.double_row,
                )
            else:
                nisa.nc_matmul(
                    dst=dps[0:Tp, 0:h_sz],
                    stationary=inter_sb[0:k_rows, lo, 0:Tp],
                    moving=dw[0:k_rows, lo, 0:h_sz],
                    accumulate=(m > 0),
                )
        loc = hb - (prg_id if own else other) * Hh
        if not own:
            # partial for the other core's columns: dequant with MY scales, send later
            nisa.scalar_tensor_tensor(
                dst=send_buf[0:Tp, loc : loc + h_sz],
                data=dps[0:Tp, 0:h_sz],
                op0=nl.multiply,
                operand0=s_int[0:Tp, 0:1],
                op1=nl.multiply,
                operand1=dsc[0:Tp, 0:h_sz],
            )
            if c + 1 < n_chunks and chunks[c + 1][2]:
                # last other-half chunk done: exchange (overlaps own-half matmuls)
                lnc.sendrecv(
                    src=send_buf[0:Tp, 0:Hh],
                    dst=recv_buf[0:Tp, 0:Hh],
                    send_to_rank=other,
                    recv_from_rank=other,
                )
        else:
            mine = nl.ndarray((_P_MAX, _H_CHUNK), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(
                dst=mine[0:Tp, 0:h_sz],
                data=dps[0:Tp, 0:h_sz],
                op0=nl.multiply,
                operand0=s_int[0:Tp, 0:1],
                op1=nl.multiply,
                operand1=dsc[0:Tp, 0:h_sz],
            )
            out_t = nl.ndarray((_P_MAX, _H_CHUNK), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(
                dst=out_t[0:Tp, 0:h_sz],
                data1=mine[0:Tp, 0:h_sz],
                data2=recv_buf[0:Tp, loc : loc + h_sz],
                op=nl.add,
            )
            nisa.dma_copy(
                dst=output.ap(pattern=[[H, T], [1, h_sz]], offset=hb),
                src=out_t[0:T, 0:h_sz],
                **_DGE_KW,
            )

    return output
