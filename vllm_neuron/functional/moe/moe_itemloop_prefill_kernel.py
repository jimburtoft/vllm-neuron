# SPDX-License-Identifier: Apache-2.0
"""Item-loop MoE prefill kernel for one TP rank (Trn2, BF16).

Inputs (HBM):
    x      [T, H]                      bf16, the post-norm tokens.
    meta   [NPR + 1, 2, G, 128, 2]     int32: for trip 2 j + s and lane l, the
                                       token of each slot (T = empty) and the
                                       weight index of the item (the expert;
                                       >= E: the lane keeps its weights).
    wts    [NPR + 1, 2, G, 128, 1]     fp32, the routing weight of each slot.
    nloop  [1, 2]                      int32, (trips // 2, trips % 2).
    Wgu    [E, H, 2I]                  bf16, gate in the first I columns.
    Wd     [E, I, H]                   bf16.
Output:
    out    [T, HV]                     fp32 (or bf16), the partial sum of this
                                       rank over the first HV columns.

G = 2 NC lanes. Core p runs lane p (role A) and lane NC + p (role B). Each
role has its own weight, token and output buffers. One trip runs one item in
each role:

    sub(trip i):   (on entry: A's item i is loaded or in flight, B's meta is loaded)
        B: load weights (if the expert changes), gather x rows, routing weights
        A: compute, scatter-add into my partial
        A: load the meta of trip i + 1, then its weights, x rows and weights
        B: compute, scatter-add into my partial
        B: load the meta of trip i + 1

The B loads run under the A compute and the next A loads under the B
compute. A dynamic loop runs two trips per iteration (its back edge drains
all engines and waits for the DMAs in flight), then a 0 / 1-iteration tail
loop runs the last trip when the trip count is odd. Both cores run the same
trip counts (the tables pad with no-op items: tokens T, weight index >= E, so
every DMA of such an item is skipped out of bounds).

K-major gate_up: K tile kt holds the hidden rows h = p * KT + kt (p = the
partition), so the weights of one partition are one contiguous run of
KT * 2I elements (16.9 KB at the Gemma4 rank shape). The x^T tiles are
transposes of the strided column views x[:, kt::KT].

Rows of a slot that a gather skips hold stale data. The transposes and the
matmuls do not mix slots, and the scatter of such a slot is skipped, so the
data stays in its own slot.

LNC2: each core adds into its own partial. After core barriers, each core
adds the two partials for half of the 128-row token tiles.
"""

import nki
import nki.isa as nisa
import nki.language as nl

F32, BF, I32 = nl.float32, nl.bfloat16, nl.int32

_SBUF_BUDGET_BYTES = 140 * 1024
# nroles > 2 plan (checked on device for determinism before use).
_SBUF_BUDGET_BYTES_NROLES = 168 * 1024
_GATE_UP_SPLIT = 2
_ACTIVATIONS = {"silu": nl.silu, "gelu_tanh": nl.gelu_apprx_tanh}


def _sb(shape, dt=F32):
    return nl.ndarray(shape, dtype=dt, buffer=nl.sbuf)


def sbuf_plan(H, I, out_bf16=False, h_valid=None, nroles=2, slots=128, ring=False, wbytes=2, pair=False):
    """Return the planned SBUF bytes per partition (asserted <= the budget).

    With nroles > 2 the roles share one x^T buffer, and the partials are zeroed
    from a 512-column tile.
    """
    HV = H if h_valid is None else h_valid
    KT = H // 128
    n_it = -(-I // 128)
    ob = 2 if out_bf16 else 4
    xt = KT * slots * 2
    role = (
        KT * 2 * I * wbytes  # gate_up weights
        + n_it * HV * wbytes  # down weights
        + (2 * I * 4 * 2 + 4 if wbytes == 1 else 0)  # FP8: gate_up scales and the scaled gate_up
        + H * 2  # gathered x rows (S partitions)
        + (xt if nroles <= 2 else 0)  # x^T
        + HV * ob  # weighted output rows
        + 2 * I * 2 + n_it * slots * 2  # gelu, h, h^T
        + 64  # meta, token column, routing weights
    )
    if nroles <= 2:
        total = 2 * role + HV * ob + 256  # two roles, the zero tile, the loop counts
        budget = _SBUF_BUDGET_BYTES
        if ring:
            # A second input set per role: weights, gathered x rows, meta, routing weights.
            total += 2 * (KT * 2 * I * 2 + n_it * HV * 2 + H * 2 + 64)
            budget = _SBUF_BUDGET_BYTES_NROLES
        if pair:
            # A second weight set per role (the second half-item's expert).
            total += 2 * (KT * 2 * I * wbytes + n_it * HV * wbytes)
            budget = _SBUF_BUDGET_BYTES_NROLES
    else:
        total = nroles * role + xt + 512 * ob + 256
        budget = _SBUF_BUDGET_BYTES_NROLES
    assert total <= budget, f"SBUF plan {total} B > {budget} B (H={H}, I={I}, nroles={nroles})"
    return total


def moe_itemloop_prefill_kernel(x, meta, wts, nloop, Wgu, Wd, activation="gelu_tanh", h_valid=0,
                                out_bf16=False, gu_split=_GATE_UP_SPLIT, b_queue_act=False, early_meta=False,
                                nroles=2, split_queues=False, scale_h=False, gather_t=False, pre_t=False,
                                x_moving=False, no_fold=False, two_partials=False, meta_sbuf=False,
                                tail_dyn=False, col_tile_gu=False, weight_ring=False, ring_no_cross=False,
                                row_pairs=False, gu_scale=None, d_scale=None, fp8_act=False, pair=False):
    """Return out [T, h_valid]. See the module docstring.

    gu_scale [E, 2I] fp32 and d_scale [E, 1] fp32 (with float8_e4m3 Wgu / Wd):
    FP8 expert weights. The gate_up output is multiplied by gu_scale[e], and
    d_scale[e] is folded into the routing weight.
    """
    FP8 = gu_scale is not None
    WDT = Wgu.dtype
    # fp8_act (with FP8 weights): x arrives pre-scaled per token by a power of 2
    # (|x| <= 240), with the scale in the last (zero-weight pad) column H-1. The
    # kernel rounds x^T to e4m3 when it evicts the transposes, runs gate_up as
    # FP8 x FP8 double_row matmuls (two K tiles per instruction), and multiplies
    # the gate_up rows by the token scale.
    A8 = bool(fp8_act)
    # pair: an item is two half-items of S/2 slots, each with its own expert
    # (meta[:, 1] differs per half), with a second weight set per role.
    PR = bool(pair)
    act_op = _ACTIVATIONS[activation]
    T, H = x.shape
    E, _, I2 = Wgu.shape
    I = I2 // 2
    HV = int(h_valid) if h_valid else H
    NC = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    NRL = int(nroles)
    G = NRL * NC
    NR, U, G_, S, _ = meta.shape  # S: token slots per item (128, 64 or 32)
    assert G_ == G, (G_, G)
    assert S in (32, 64, 128), S
    assert S == 128 or not (gather_t or x_moving), "S < 128 is supported on the default path only"
    assert U >= 2, U
    assert T % 128 == 0 and H % 128 == 0 and HV <= H
    TT = T // 128
    KT = H // 128
    # gate_up DMA pieces: K-tile ranges (k0, k1), as equal as possible (KT need
    # not be a multiple of gu_split: 22 K tiles in 4 pieces -> 6, 6, 5, 5).
    GU_PIECES = [((c * KT) // gu_split, ((c + 1) * KT) // gu_split) for c in range(gu_split)]
    I_TILES = [(o, min(128, I - o)) for o in range(0, I, 128)]
    HCH = [(c, min(512, HV - c)) for c in range(0, HV, 512)]
    ring = bool(weight_ring)
    assert not ring_no_cross or (ring and tail_dyn), "ring_no_cross needs weight_ring and tail_dyn"
    assert not row_pairs or (meta_sbuf and NRL == 2 and not weight_ring and U & (U - 1) == 0), \
        "row_pairs needs meta_sbuf, 2 roles, no weight ring and a power-of-2 unroll"
    assert not ring or (meta_sbuf and NRL == 2 and U % 2 == 0 and not (gather_t or x_moving or early_meta)), \
        "weight_ring needs meta_sbuf, 2 roles, an even unroll and the default compute path"
    assert not FP8 or not (gather_t or x_moving or ring or NRL != 2), \
        "FP8 weights: default 2-role compute path only"
    assert not A8 or (FP8 and not col_tile_gu and KT % 2 == 0 and HV < H and I % 2 == 0 and I // 2 <= 128 and not scale_h), \
        "fp8_act needs FP8 weights, no column tiling, an even K tile count, a pad column and I/2 <= 128"
    assert not PR or (meta_sbuf and NRL == 2 and not (col_tile_gu or x_moving or gather_t or ring or A8 or scale_h)
                      and S in (64, 128)), "pair needs meta_sbuf, 2 roles and the default compute path"
    sbuf_plan(H, I, out_bf16, HV, NRL, S, ring, wbytes=1 if FP8 else 2, pair=PR)
    ODT = BF if out_bf16 else F32
    MS = S * 2  # meta elements per item
    TRS = G * MS  # meta elements per trip
    WTS = G * S  # weight elements per trip
    hw = nisa.dge_mode.hwdge
    sw = nisa.dge_mode.swdge
    skip = nisa.oob_mode.skip
    weng = nisa.engine.sync
    # The hardware DMA queue of each role's loads. With b_queue_act, role B uses the
    # Activation queue, so the loads of the two roles can be in flight together.
    beng = nisa.engine.scalar if b_queue_act else weng
    # early_meta: the small meta and routing-weight loads go on the Activation
    # queue, so they do not wait behind the weight loads of the Sync queue, and
    # each role loads its next meta as soon as its current item is issued.
    meng = nisa.engine.scalar if early_meta else None

    out = nl.ndarray((T, HV), dtype=ODT, buffer=nl.shared_hbm)
    if NC == 1:
        part = None
        mine = out
    else:
        part = (nl.ndarray((T, HV), dtype=ODT, buffer=nl.shared_hbm),
                nl.ndarray((T, HV), dtype=ODT, buffer=nl.shared_hbm))
        mine = part[pid]
    # two_partials: role B scatter-adds into its own partial, so the RMW of the
    # two roles do not serialize on one buffer; the partials are added at the end.
    mine_b = nl.ndarray((T, HV), dtype=ODT, buffer=nl.private_hbm) if two_partials else None

    # ---- zero my partial ----
    if NRL <= 2:
        zt = _sb((128, HV), ODT)
        nisa.memset(dst=zt, value=0.0)
        for tt in range(TT):
            # meta_sbuf: the zero fill goes on the GpSimd queue, off the Sync /
            # Activation queues that issue the first item's weights.
            nisa.dma_copy(dst=mine[tt * 128:(tt + 1) * 128, :], src=zt,
                          **({"dge_mode": sw} if meta_sbuf else {}))
            if two_partials:
                nisa.dma_copy(dst=mine_b[tt * 128:(tt + 1) * 128, :], src=zt)
    else:
        zt = _sb((128, 512), ODT)
        nisa.memset(dst=zt, value=0.0)
        for tt in range(TT):
            for (c0, cw) in HCH:
                nisa.dma_copy(dst=mine[tt * 128:(tt + 1) * 128, c0:c0 + cw], src=zt[:, 0:cw])

    xk = None
    if gather_t:
        # K-major copy of x in HBM: xk[t, kt * 128 + p] = x[t, p * KT + kt].
        # Each core writes its own copy of all token tiles (no core barrier).
        # Row T is zero: empty slots (token T) gather it. On trn2 a gather-
        # transpose with an out-of-bounds index does not skip, it stops the core.
        xk = nl.ndarray((T + 1, H), dtype=x.dtype, buffer=nl.private_hbm)
        z1 = _sb((1, H), BF)
        nisa.memset(dst=z1, value=0.0)
        nisa.dma_copy(dst=xk[T:T + 1, :], src=z1)
        for tt in range(TT):
            xs_ = _sb((128, H), BF)
            nisa.dma_copy(dst=xs_, src=x[tt * 128:(tt + 1) * 128, :])
            xp_ = _sb((128, H), BF)
            for kt in range(KT):
                nisa.tensor_copy(dst=xp_[:, kt * 128:(kt + 1) * 128], src=xs_[:, kt:H:KT])
            nisa.dma_copy(dst=xk[tt * 128:(tt + 1) * 128, :], src=xp_)

    nls = nl.ndarray((1, U), dtype=I32, buffer=nl.sbuf)
    nisa.dma_copy(dst=nls, src=nloop)

    # ---- per-role buffers (all defined before the loops: DCE / spill traps) ----
    def role(lane, eng):
        r = {"lane": lane, "eng": eng}
        wgu = _sb((128, KT * I2), WDT)
        nisa.memset(dst=wgu, value=0.0)
        r["wgu"] = wgu
        wd = []
        if A8:
            t_ = nl.ndarray((I // 2, 2, HV), dtype=WDT, buffer=nl.sbuf)
            nisa.memset(dst=t_, value=0.0)
            wd.append(t_)
        else:
            for (_, n) in I_TILES:
                t_ = _sb((n, HV), WDT)
                nisa.memset(dst=t_, value=0.0)
                wd.append(t_)
        r["wd"] = wd
        if PR:
            m2 = nl.ndarray((S // 2, 2), dtype=I32, buffer=nl.sbuf)
            nisa.memset(dst=m2, value=0)
            r["meta2"] = m2
            t2 = nl.ndarray((S // 2, 1), dtype=I32, buffer=nl.sbuf)
            nisa.memset(dst=t2, value=T)
            r["tokc2"] = t2
            r["y2"] = _sb((S // 2, HV), ODT)
            wgu2 = _sb((128, KT * I2), WDT)
            nisa.memset(dst=wgu2, value=0.0)
            r["wgu2"] = wgu2
            wd2 = []
            for (_, n) in I_TILES:
                t_ = _sb((n, HV), WDT)
                nisa.memset(dst=t_, value=0.0)
                wd2.append(t_)
            r["wd2"] = wd2
        if A8:
            r["h8"] = nl.ndarray((I // 2, 2, S), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            r["hsc"] = _sb((S, 1))
        if FP8:
            gsc = _sb((S, I2))
            nisa.memset(dst=gsc, value=0.0)
            r["gsc"] = gsc
            dsc = _sb((S, 1))
            nisa.memset(dst=dsc, value=0.0)
            r["dsc"] = dsc
        xr = _sb((S, H), BF)
        nisa.memset(dst=xr, value=0.0)
        r["xr"] = xr
        r["xT"] = shared_xT if shared_xT is not None else _sb((128, KT, S), BF)
        if A8:
            r["xT8"] = nl.ndarray((128, KT, S), dtype=nl.float8_e4m3, buffer=nl.sbuf)
            r["xsc"] = _sb((S, 1))
        mt = nl.ndarray((S, 2), dtype=I32, buffer=nl.sbuf)
        nisa.memset(dst=mt, value=0)
        r["meta"] = mt
        tc = nl.ndarray((S, 1), dtype=I32, buffer=nl.sbuf)
        nisa.memset(dst=tc, value=T)
        r["tokc"] = tc
        if gather_t:
            tu = nl.ndarray((128, 1), dtype=nl.uint32, buffer=nl.sbuf)
            nisa.memset(dst=tu, value=T)
            r["toku"] = tu
            # The x^T of a role (gather_t gives every role its own).
            xt_ = _sb((128, KT, 128), BF)
            nisa.memset(dst=xt_, value=0.0)
            r["xT"] = xt_
        w = _sb((S, 1))
        nisa.memset(dst=w, value=0.0)
        r["w"] = w
        r["y"] = _sb((S, HV), ODT)
        return r

    shared_xT = _sb((128, KT, S), BF) if NRL > 2 else None
    if NRL <= 2:
        RA, RB = role(pid, weng), role(NC + pid, beng)
        RA["part"] = mine
        RB["part"] = mine_b if two_partials else mine
        ROLES = [RA, RB]
    else:
        ROLES = [role(r * NC + pid, weng) for r in range(NRL)]
        for R_ in ROLES:
            R_["part"] = mine

    # meta_sbuf: every item's meta and routing weights of a lane, preloaded into
    # SBUF once (slot on partitions, item on the free axis). The per-item loads
    # become on-chip copies instead of HBM DMAs queued behind the weight loads.
    NRU = NR * U
    if meta_sbuf:
        for R_ in ROLES:
            # [S, NR, 2U]: dim 1 (the table row) is what the loop index selects.
            msb = nl.ndarray((S, NR, 2 * U), dtype=I32, buffer=nl.sbuf)
            nisa.dma_copy(dst=msb.ap(pattern=[[NRU * 2, S], [2, NRU], [1, 2]]),
                          src=meta.ap(pattern=[[2, S], [G * S * 2, NRU], [1, 2]], offset=R_["lane"] * S * 2),
                          dge_mode=hw, engine=R_["eng"])
            wsb = nl.ndarray((S, NR, U), dtype=F32, buffer=nl.sbuf)
            nisa.dma_copy(dst=wsb.ap(pattern=[[NRU, S], [1, NRU], [1, 1]]),
                          src=wts.ap(pattern=[[1, S], [G * S, NRU], [1, 1]], offset=R_["lane"] * S),
                          dge_mode=hw, engine=R_["eng"])
            R_["msb"], R_["wsb"] = msb, wsb

    # weight_ring: two input sets per role (weights, x rows, meta, routing
    # weights). Trip t computes from set t % 2 while trip t + 1 loads into the
    # other set, so the next weights stream during this trip's compute.
    def in_set():
        d = {}
        wgu = _sb((128, KT * I2), BF)
        nisa.memset(dst=wgu, value=0.0)
        d["wgu"] = wgu
        wd = []
        for (_, n) in I_TILES:
            t_ = _sb((n, HV), BF)
            nisa.memset(dst=t_, value=0.0)
            wd.append(t_)
        d["wd"] = wd
        xr = _sb((S, H), BF)
        nisa.memset(dst=xr, value=0.0)
        d["xr"] = xr
        mt = nl.ndarray((S, 2), dtype=I32, buffer=nl.sbuf)
        nisa.memset(dst=mt, value=0)
        d["meta"] = mt
        w = _sb((S, 1))
        nisa.memset(dst=w, value=0.0)
        d["w"] = w
        return d

    if ring:
        for R_ in ROLES:
            R_["ring"] = [{k: R_[k] for k in ("wgu", "wd", "xr", "meta", "w")}, in_set()]

    def slot(R, p):
        return {**R, **R["ring"][p]}

    def meta_src(R, row_off, s_, j):
        """Meta of lane R for table row (j + row_off), sub-trip s_ (j: loop index, an SBUF [1, 1] or None)."""
        off = row_off * U * TRS + s_ * TRS + R["lane"] * MS
        if j is None:
            return meta.ap(pattern=[[2, S], [1, 2]], offset=off)
        return meta.ap(pattern=[[2, S], [1, 2]], offset=off, scalar_offset=j, indirect_dim=0)

    def w_src(R, row_off, s_, j):
        off = row_off * U * WTS + s_ * WTS + R["lane"] * S
        if j is None:
            return wts.ap(pattern=[[1, S], [1, 1]], offset=off)
        return wts.ap(pattern=[[1, S], [1, 1]], offset=off, scalar_offset=j, indirect_dim=0)

    def load_meta(R, row_off, s_, j):
        if meta_sbuf:
            it = row_off * U + s_
            if j is None:
                src = R["msb"].ap(pattern=[[NRU * 2, S], [1, 2]], offset=it * 2)
            else:
                src = R["msb"].ap(pattern=[[NRU * 2, S], [1, 2]], offset=it * 2,
                                  scalar_offset=j, indirect_dim=1)
            nisa.tensor_copy(dst=R["meta"], src=src)
            return
        nisa.dma_copy(dst=R["meta"], src=meta_src(R, row_off, s_, j), dge_mode=hw, engine=meng or R["eng"])

    def load_w(R, row_off, s_, j):
        if meta_sbuf and isinstance(j, tuple):
            src = R["wsb"].reshape((S, NRU)).ap(pattern=[[NRU, S], [1, 1]], offset=0, scalar_offset=j[1], indirect_dim=1)
            nisa.tensor_copy(dst=R["w"], src=src)
            return
        if meta_sbuf:
            it = row_off * U + s_
            if j is None:
                src = R["wsb"].ap(pattern=[[NRU, S], [1, 1]], offset=it)
            else:
                src = R["wsb"].ap(pattern=[[NRU, S], [1, 1]], offset=it, scalar_offset=j, indirect_dim=1)
            nisa.tensor_copy(dst=R["w"], src=src)
            return
        nisa.dma_copy(dst=R["w"], src=w_src(R, row_off, s_, j), dge_mode=hw, engine=meng or R["eng"])

    def load_weights2(R):
        """pair: the second half-item's weights (expert index at slot S/2)."""
        # Indirect DMA index operands must start at partition 0: copy the second
        # half's meta down first.
        nisa.tensor_copy(dst=R["meta2"], src=R["meta"][S // 2:S, :])
        ld2 = R["meta2"][0:1, 1:2]
        for c in range(gu_split):
            nisa.dma_copy(
                dst=R["wgu2"][:, GU_PIECES[c][0] * I2:GU_PIECES[c][1] * I2],
                src=Wgu.ap(pattern=[[KT * I2, 128], [1, (GU_PIECES[c][1] - GU_PIECES[c][0]) * I2]],
                           offset=GU_PIECES[c][0] * I2, scalar_offset=ld2, indirect_dim=0),
                oob_mode=skip, dge_mode=hw, engine=R["eng"])
        for ti, (o, n) in enumerate(I_TILES):
            nisa.dma_copy(dst=R["wd2"][ti], src=Wd.ap(pattern=[[H, n], [1, HV]], offset=o * H,
                                                       scalar_offset=ld2, indirect_dim=0),
                          oob_mode=skip, dge_mode=hw, engine=R["eng"])

    def load_item(R, row_off, s_, j):
        """Weights (skipped when the index is >= E), x rows and routing weights of R's item."""
        ld = R["meta"][0:1, 1:2]
        for c in range(gu_split):
            # split_queues: the gate_up pieces alternate between the Sync and the
            # Activation hardware DMA queues, so two pieces are in flight at once.
            qeng = (weng if c % 2 == 0 else nisa.engine.scalar) if split_queues else R["eng"]
            nisa.dma_copy(
                dst=R["wgu"][:, GU_PIECES[c][0] * I2:GU_PIECES[c][1] * I2],
                src=Wgu.ap(pattern=[[KT * I2, 128], [1, (GU_PIECES[c][1] - GU_PIECES[c][0]) * I2]],
                           offset=GU_PIECES[c][0] * I2,
                           scalar_offset=ld, indirect_dim=0),
                oob_mode=skip, dge_mode=hw, engine=qeng)
        if gather_t:
            # x^T from HBM: xT[p, kt, r] = xk[tok[r], kt * 128 + p] with xk the
            # K-major copy of x (xk[t, kt * 128 + p] = x[t, p * KT + kt]), so each
            # K tile is a gather-transpose of 128 contiguous columns.
            nisa.tensor_copy(dst=R["toku"], src=R["meta"][:, 0:1])
            for kt in range(KT):
                nisa.dma_transpose(
                    dst=R["xT"][:, kt, :],
                    src=xk.ap(pattern=[[H, 128], [1, 128]], offset=kt * 128, vector_offset=R["toku"], indirect_dim=0))
        else:
            nisa.dma_copy(dst=R["xr"], src=x.ap(pattern=[[H, S], [1, H]], offset=0,
                                                 vector_offset=R["meta"][:, 0:1], indirect_dim=0),
                          oob_mode=skip, dge_mode=sw)
        load_w(R, row_off, s_, j)
        if early_meta:
            nisa.tensor_copy(dst=R["tokc"], src=R["meta"][:, 0:1])
        if A8:
            # [I/2, 2, HV]: down row i = j * (I/2) + p at partition p, pair j.
            nisa.dma_copy(dst=R["wd"][0], src=Wd.ap(pattern=[[H, I // 2], [(I // 2) * H, 2], [1, HV]], offset=0,
                                                     scalar_offset=ld, indirect_dim=0),
                          oob_mode=skip, dge_mode=hw, engine=R["eng"])
        for ti, (o, n) in (enumerate(I_TILES) if not A8 else ()):
            qeng = (nisa.engine.scalar if ti % 2 == 0 else weng) if split_queues else R["eng"]
            nisa.dma_copy(dst=R["wd"][ti], src=Wd.ap(pattern=[[H, n], [1, HV]], offset=o * H,
                                                      scalar_offset=ld, indirect_dim=0),
                          oob_mode=skip, dge_mode=hw, engine=qeng)
        if PR:
            load_weights2(R)
        if FP8:
            # Scales of the item's expert, broadcast to the S slots (skipped, like
            # the weights, when the item keeps the previous expert: index >= E).
            # pair: each half gets the scales of its own expert.
            halves = ((0, S, ld),) if not PR else ((0, S // 2, ld), (S // 2, S, R["meta2"][0:1, 1:2]))
            for (r0, r1, ldh) in halves:
                nisa.dma_copy(dst=R["gsc"][r0:r1, :], src=gu_scale.ap(pattern=[[0, r1 - r0], [1, I2]], offset=0,
                                                                     scalar_offset=ldh, indirect_dim=0),
                              oob_mode=skip, dge_mode=hw, engine=R["eng"])
                nisa.dma_copy(dst=R["dsc"][r0:r1, :], src=d_scale.ap(pattern=[[0, r1 - r0], [1, 1]], offset=0,
                                                                    scalar_offset=ldh, indirect_dim=0),
                              oob_mode=skip, dge_mode=hw, engine=R["eng"])

    def compute(R):
        """y = w * (act(x Wg) * (x Wu)) Wd for the 128 slots; scatter-add into my partial."""
        if not early_meta:
            nisa.tensor_copy(dst=R["tokc"], src=R["meta"][:, 0:1])
        xr, xT, wgu = R["xr"], R["xT"], R["wgu"]
        if A8:
            # Token scales from the pad column H - 1, then clear the column (its
            # weights are 0) so a scale above the e4m3 range cannot become inf * 0.
            nisa.tensor_copy(dst=R["xsc"], src=xr[:, H - 1:H])
            nisa.memset(dst=xr[:, H - 1:H], value=0.0)
        for k0 in (range(0, KT, 8) if not gather_t else ()):
            nk = min(8, KT - k0)
            pt = nl.ndarray((128, 8, S), dtype=BF, buffer=nl.psum)
            for kk in range(nk):
                kt = k0 + kk
                nisa.nc_transpose(dst=pt[:, kk, :], data=xr[:, kt:H:KT])
            nisa.tensor_copy(dst=(R["xT8"] if A8 else xT)[:, k0:k0 + nk, :], src=pt[:, 0:nk, :])

        if x_moving:
            # Weights stationary, x^T moving: (gate|up)^T[i, r] in PSUM per I tile,
            # so h^T comes straight out of the gate_up matmuls (no h transposes).
            hT = []
            for (o, n) in I_TILES:
                pg = nl.ndarray((n, 128), dtype=F32, buffer=nl.psum)
                pu = nl.ndarray((n, 128), dtype=F32, buffer=nl.psum)
                for kt in range(KT):
                    nisa.nc_matmul(dst=pg, stationary=wgu[:, kt * I2 + o:kt * I2 + o + n], moving=xT[:, kt, :],
                                   accumulate=(kt > 0))
                for kt in range(KT):
                    nisa.nc_matmul(dst=pu, stationary=wgu[:, kt * I2 + I + o:kt * I2 + I + o + n],
                                   moving=xT[:, kt, :], accumulate=(kt > 0))
                gt_ = _sb((n, 128), BF)
                nisa.activation(dst=gt_, op=act_op, data=pg)
                hs = _sb((n, 128), BF)
                nisa.tensor_tensor(dst=hs, data1=gt_, data2=pu, op=nl.multiply)
                hT.append(hs)
            y = R["y"]
            for (h0, w_) in HCH:
                py = nl.ndarray((128, 512), dtype=F32, buffer=nl.psum)
                for ti in range(len(I_TILES)):
                    nisa.nc_matmul(dst=py[:, 0:w_], stationary=hT[ti], moving=R["wd"][ti][:, h0:h0 + w_],
                                   accumulate=(ti > 0))
                nisa.tensor_scalar(dst=y[:, h0:h0 + w_], data=py[:, 0:w_], op0=nl.multiply, operand0=R["w"])
            dst = mine.ap(pattern=[[HV, 128], [1, HV]], offset=0, vector_offset=R["tokc"], indirect_dim=0)
            nisa.dma_compute(dst=dst, srcs=[dst, y], reduce_op=nl.add, oob_mode=skip)
            return
        if col_tile_gu:
            # 2x column tiling (S = 64 stationary columns): even K tiles in column
            # tile 0 (PSUM partitions 0..63), odd K tiles in column tile 1 (64..127),
            # so two matmuls run at once; the two partial sums are added after.
            pg2 = nl.ndarray((2 * S, I2), dtype=F32, buffer=nl.psum)
            for kt in range(KT):
                c = kt % 2
                nisa.nc_matmul(dst=pg2[c * S:(c + 1) * S, :], stationary=xT[:, kt, :],
                               moving=wgu[:, kt * I2:(kt + 1) * I2], accumulate=(kt > 1),
                               tile_position=(0, c * S), tile_size=(128, S))
            pgu = _sb((S, I2), F32)
            nisa.activation(dst=pgu, op=nl.copy, data=pg2[0:S, :])
            nisa.tensor_tensor(dst=pgu, data1=pg2[S:2 * S, :], data2=pgu, op=nl.add)
        elif A8:
            xT8 = R["xT8"]
            pgu = nl.ndarray((S, I2), dtype=F32, buffer=nl.psum)
            for kt2 in range(KT // 2):
                nisa.nc_matmul(dst=pgu, stationary=xT8[:, 2 * kt2:2 * kt2 + 2, :],
                               moving=wgu[:, 2 * kt2 * I2:(2 * kt2 + 2) * I2].reshape((128, 2, I2)),
                               accumulate=(kt2 > 0), perf_mode=nisa.matmul_perf_mode.double_row)
        elif PR:
            # Two half-items: slots [0, S/2) against this role's first weight set,
            # [S/2, S) against the second (separate PSUM partition ranges).
            pgu = nl.ndarray((S, I2), dtype=F32, buffer=nl.psum)
            SH = S // 2
            for (h0, wg) in ((0, wgu), (SH, R["wgu2"])):
                for kt in range(KT):
                    nisa.nc_matmul(dst=pgu[h0:h0 + SH, :], stationary=xT[:, kt, h0:h0 + SH],
                                   moving=wg[:, kt * I2:(kt + 1) * I2], accumulate=(kt > 0))
        else:
            pgu = nl.ndarray((S, I2), dtype=F32, buffer=nl.psum)
            for kt in range(KT):
                nisa.nc_matmul(dst=pgu, stationary=xT[:, kt, :], moving=wgu[:, kt * I2:(kt + 1) * I2],
                               accumulate=(kt > 0))
        if FP8:
            gus = _sb((S, I2))
            if A8:
                gx = _sb((S, I2))
                nisa.tensor_scalar(dst=gx, data=pgu, op0=nl.multiply, operand0=R["xsc"])
                nisa.tensor_tensor(dst=gus, data1=gx, data2=R["gsc"], op=nl.multiply)
            else:
                nisa.tensor_tensor(dst=gus, data1=pgu, data2=R["gsc"], op=nl.multiply)
            pgu = gus
            wsd = _sb((S, 1))
            nisa.tensor_tensor(dst=wsd, data1=R["w"], data2=R["dsc"], op=nl.multiply)
            R = {**R, "w": wsd}
        g = _sb((S, I), BF)
        nisa.activation(dst=g, op=act_op, data=pgu[:, 0:I])
        hr = _sb((S, I), BF)
        if scale_h:
            # The routing weight scales h (I columns), not y (HV columns): the
            # down projection is linear, so w * (h Wd) = (w * h) Wd.
            hf = _sb((S, I), F32)
            nisa.tensor_tensor(dst=hf, data1=g, data2=pgu[:, I:I2], op=nl.multiply)
            nisa.tensor_scalar(dst=hr, data=hf, op0=nl.multiply, operand0=R["w"])
        else:
            nisa.tensor_tensor(dst=hr, data1=g, data2=pgu[:, I:I2], op=nl.multiply)
        y = R["y"]
        if A8:
            # h to e4m3 with a per-slot power-of-2 scale (|h| <= 240), transposed into
            # [I/2, 2, S] (pair j = h columns j*I/2 .. (j+1)*I/2); the down projection is
            # one FP8 double_row matmul per 512 output columns; the slot scale is
            # folded into the routing weight.
            hf = _sb((S, I), F32)
            nisa.tensor_copy(dst=hf, src=hr)
            ha = _sb((S, 1))
            habs = _sb((S, I))
            nisa.activation(dst=habs, op=nl.abs, data=hf)
            nisa.tensor_reduce(dst=ha, op=nl.maximum, data=habs, axis=1, keepdims=True)
            # Per-slot scale sc = amax / 224 (inv = 1 / sc), so |h * inv| <= 224 < 240.
            # The scale is applied back exactly (y * sc), so it need not be a power of 2.
            nisa.tensor_scalar(dst=ha, data=ha, op0=nl.maximum, operand0=1e-30)
            sc = _sb((S, 1))
            nisa.tensor_scalar(dst=sc, data=ha, op0=nl.multiply, operand0=1.0 / 224.0)
            inv = _sb((S, 1))
            nisa.reciprocal(dst=inv, data=sc)
            hq = _sb((S, I), BF)
            nisa.tensor_scalar(dst=hq, data=hf, op0=nl.multiply, operand0=inv)
            for j in range(2):
                ph = nl.ndarray((I // 2, S), dtype=BF, buffer=nl.psum)
                nisa.nc_transpose(dst=ph, data=hq[:, j * (I // 2):(j + 1) * (I // 2)])
                nisa.tensor_copy(dst=R["h8"][:, j, :], src=ph)
            wsc = _sb((S, 1))
            nisa.tensor_tensor(dst=wsc, data1=R["w"], data2=sc, op=nl.multiply)
            for (h0, w_) in HCH:
                py = nl.ndarray((S, 512), dtype=F32, buffer=nl.psum)
                nisa.nc_matmul(dst=py[:, 0:w_], stationary=R["h8"], moving=R["wd"][0][:, :, h0:h0 + w_],
                               perf_mode=nisa.matmul_perf_mode.double_row)
                nisa.tensor_scalar(dst=y[:, h0:h0 + w_], data=py[:, 0:w_], op0=nl.multiply, operand0=wsc)
            dst = R["part"].ap(pattern=[[HV, S], [1, HV]], offset=0, vector_offset=R["tokc"], indirect_dim=0)
            nisa.dma_compute(dst=dst, srcs=[dst, y], reduce_op=nl.add, oob_mode=skip)
            return
        hT = []
        for (o, n) in I_TILES:
            ph = nl.ndarray((n, S), dtype=BF, buffer=nl.psum)
            nisa.nc_transpose(dst=ph, data=hr[:, o:o + n])
            hs = _sb((n, S), BF)
            nisa.tensor_copy(dst=hs, src=ph)
            hT.append(hs)
        for (h0, w_) in HCH:
            py = nl.ndarray((S, 512), dtype=F32, buffer=nl.psum)
            if PR:
                SH = S // 2
                for (r0, wdl) in ((0, R["wd"]), (SH, R["wd2"])):
                    for ti in range(len(I_TILES)):
                        nisa.nc_matmul(dst=py[r0:r0 + SH, 0:w_], stationary=hT[ti][:, r0:r0 + SH],
                                       moving=wdl[ti][:, h0:h0 + w_], accumulate=(ti > 0))
            else:
                for ti in range(len(I_TILES)):
                    nisa.nc_matmul(dst=py[:, 0:w_], stationary=hT[ti], moving=R["wd"][ti][:, h0:h0 + w_],
                                   accumulate=(ti > 0))
            if scale_h:
                nisa.tensor_copy(dst=y[:, h0:h0 + w_], src=py[:, 0:w_])
            else:
                nisa.tensor_scalar(dst=y[:, h0:h0 + w_], data=py[:, 0:w_], op0=nl.multiply, operand0=R["w"])
        if PR:
            # A token can sit in both halves (it routes to both experts), so one
            # scatter-add would hold a duplicate row; add each half on its own.
            SH = S // 2
            nisa.tensor_copy(dst=R["tokc2"], src=R["tokc"][SH:S, :])
            nisa.tensor_copy(dst=R["y2"], src=y[SH:S, :])
            for (tc_, yy) in ((R["tokc"], y), (R["tokc2"], R["y2"])):
                dst = R["part"].ap(pattern=[[HV, SH], [1, HV]], offset=0, vector_offset=tc_[0:SH, :], indirect_dim=0)
                nisa.dma_compute(dst=dst, srcs=[dst, yy[0:SH, :]], reduce_op=nl.add, oob_mode=skip)
            return
        dst = R["part"].ap(pattern=[[HV, S], [1, HV]], offset=0, vector_offset=R["tokc"], indirect_dim=0)
        nisa.dma_compute(dst=dst, srcs=[dst, y], reduce_op=nl.add, oob_mode=skip)

    # ---- trip 0 ----
    if ring and ring_no_cross:
        pass  # each row (and the tail) loads its own first trip
    elif ring:
        for R_ in (RA, RB):
            load_meta(R_, 0, 0, None)
            load_item(R_, 0, 0, None)
    elif NRL <= 2:
        # meta of both roles, A's item
        load_meta(RA, 0, 0, None)
        load_meta(RB, 0, 0, None)
        load_item(RA, 0, 0, None)
    else:
        # meta and item of every role
        for R_ in ROLES:
            load_meta(R_, 0, 0, None)
            load_item(R_, 0, 0, None)
    n_iter = nisa.scalar_load(nls[0:1, 0:1])

    def sub_n(j, cur_row, cur_s, nxt_row, nxt_s):
        """One trip of NRL roles. Role r computes its item, then loads its item
        of the next trip, NRL - 1 computes ahead of its use."""
        for R_ in ROLES:
            compute(R_)
            load_meta(R_, nxt_row, nxt_s, j)
            load_item(R_, nxt_row, nxt_s, j)

    def sub(j, cur_row, cur_s, nxt_row, nxt_s):
        if NRL > 2:
            sub_n(j, cur_row, cur_s, nxt_row, nxt_s)
            return
        """One trip. (cur_row, cur_s): the table row offset and sub-trip of this
        trip, (nxt_row, nxt_s) those of the next trip; rows are offsets to j."""
        if early_meta:
            load_item(RB, cur_row, cur_s, j)
            load_meta(RB, nxt_row, nxt_s, j)
            load_meta(RA, nxt_row, nxt_s, j)
            compute(RA)
            load_item(RA, nxt_row, nxt_s, j)
            compute(RB)
            return
        load_item(RB, cur_row, cur_s, j)
        compute(RA)
        load_meta(RA, nxt_row, nxt_s, j)
        load_item(RA, nxt_row, nxt_s, j)
        compute(RB)
        load_meta(RB, nxt_row, nxt_s, j)

    def load_meta_i(R, ti):
        # [S, NRU, 2] view: dim 1 steps one item (2 elements).
        src = R["msb"].reshape((S, NRU, 2)).ap(pattern=[[NRU * 2, S], [1, 2]], offset=0, scalar_offset=ti, indirect_dim=1)
        nisa.tensor_copy(dst=R["meta"], src=src)

    def subi(ti, ti1):
        """One trip at absolute item column ti (next: ti1); needs meta_sbuf."""
        load_item(RB, None, None, ("abs", ti))
        compute(RA)
        load_meta_i(RA, ti1)
        load_item(RA, None, None, ("abs", ti1))
        compute(RB)
        load_meta_i(RB, ti1)

    def trip_ring(p, nxt_row, nxt_s, j):
        """Ring trip of parity p: load the next trip into set 1 - p, compute set p."""
        for R_ in (RA, RB):
            Rq = slot(R_, 1 - p)
            load_meta(Rq, nxt_row, nxt_s, j)
            load_item(Rq, nxt_row, nxt_s, j)
        compute(slot(RA, p))
        compute(slot(RB, p))

    def trip_ring_abs(p, ti1):
        for R_ in (RA, RB):
            Rq = slot(R_, 1 - p)
            load_meta_i(Rq, ti1)
            load_item(Rq, None, None, ("abs", ti1))
        compute(slot(RA, p))
        compute(slot(RB, p))

    def compute_only(p):
        compute(slot(RA, p))
        compute(slot(RB, p))

    def unit(j):
        """U trips: the trips of table row j."""
        if ring and ring_no_cross:
            # No prefetch across the back edge: the row loads its first trip, and
            # its last trip only computes, so the edge drain has no load to wait on.
            for R_ in (RA, RB):
                Rq = slot(R_, 0)
                load_meta(Rq, 0, 0, j)
                load_item(Rq, 0, 0, j)
            for s_ in range(U - 1):
                trip_ring(s_ % 2, 0, s_ + 1, j)
            compute_only((U - 1) % 2)
            return
        for s_ in range(U):
            if ring:
                if s_ < U - 1:
                    trip_ring(s_ % 2, 0, s_ + 1, j)
                else:
                    trip_ring(s_ % 2, 1, 0, j)
            elif s_ < U - 1:
                sub(j, 0, s_, 0, s_ + 1)
            else:
                sub(j, 0, s_, 1, 0)

    if row_pairs:
        # nloop = [row pairs, odd row, one bit per tail chunk of U/2, ..., 1 trips].
        # Every chunk continues the 2-role schedule (role A's item and both metas
        # of the next trip are loaded at the end of each trip), so the chunks chain.
        n_pair = nisa.scalar_load(nls[0:1, 0:1])
        n_odd = nisa.scalar_load(nls[0:1, 1:2])

        def pair(k):
            unit(k * 2)
            unit(k * 2 + 1)

        nl.fori_loop(0, n_pair, pair)
        n_row = n_pair * 2

        def odd_row(_):
            unit(n_row)

        nl.fori_loop(0, n_odd, odd_row)
        off = (n_row + n_odd) * U
        c, col = U // 2, 2
        while c >= 1:
            b = nisa.scalar_load(nls[0:1, col:col + 1])

            def chunk(_, off=off, c=c):
                for t in range(c):
                    subi(off + t, off + t + 1)

            nl.fori_loop(0, b, chunk)
            off = off + b * c
            c, col = c // 2, col + 1
    else:
        nl.fori_loop(0, n_iter, unit)

    # The last trips % U trips: sub-trip s of row n_iter runs when nloop[0, 1 + s] == 1.
    jr = nls[0:1, 0:1]
    if row_pairs:
        n_loops = 0
    elif ring and tail_dyn:
        # Tail trips in pairs (parities 0, 1), then one more trip when the count
        # is odd. Trip s of the tail runs when flag s (nloop column 1 + s) is 1;
        # the flags are a prefix of ones, so the pair count is the sum of the
        # odd-trip flags (columns 2, 4, ...).
        tnum = nl.ndarray((1, 1), dtype=I32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=tnum, data=nls[0:1, 1:U], op=nl.add, axis=1)
        tpair = nl.ndarray((1, 1), dtype=I32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=tpair, data=nls[0:1, 2:U:2], op=nl.add, axis=1)
        tp2 = nl.ndarray((1, 1), dtype=I32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=tp2, data1=tpair, data2=tpair, op=nl.add)
        todd = nl.ndarray((1, 1), dtype=I32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=todd, data1=tnum, data2=tp2, op=nl.subtract)
        n_pair = nisa.scalar_load(tpair)
        n_odd = nisa.scalar_load(todd)
        base = nisa.scalar_load(nls[0:1, 0:1]) * U
        if ring_no_cross:
            # The tail's first trip (column base; a no-op item when there is no tail).
            for R_ in (RA, RB):
                Rq = slot(R_, 0)
                load_meta_i(Rq, base)
                load_item(Rq, None, None, ("abs", base))

        def tail_pair(k):
            t0 = base + k * 2
            trip_ring_abs(0, t0 + 1)
            trip_ring_abs(1, t0 + 2)

        nl.fori_loop(0, n_pair, tail_pair)
        last = base + n_pair * 2

        def tail_odd(_):
            trip_ring_abs(0, last + 1)

        nl.fori_loop(0, n_odd, tail_odd)
        n_loops = 0
    elif ring:
        n_loops = U - 1
    elif tail_dyn and meta_sbuf and NRL <= 2:
        # One loop over the tail trips (count = sum of the flags), trip index from
        # the induction variable: the item column is row n_iter * U + t of the
        # SBUF tables, so loop edges cost only the trips that run.
        tnum = nl.ndarray((1, 1), dtype=I32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=tnum, data=nls[0:1, 1:U], op=nl.add, axis=1)
        n_t = nisa.scalar_load(tnum)
        base = nisa.scalar_load(nls[0:1, 0:1]) * U

        def tail_t(t):
            ti = base + t
            subi(ti, ti + 1)

        nl.fori_loop(0, n_t, tail_t)
        n_loops = 0
    else:
        n_loops = U - 1
    for s_ in range(n_loops):
        n_s = nisa.scalar_load(nls[0:1, 1 + s_:2 + s_])

        def tail(_, s_=s_):
            if ring:
                trip_ring(s_ % 2, 0, s_ + 1, jr)
            else:
                sub(jr, 0, s_, 0, s_ + 1)

        nl.fori_loop(0, n_s, tail)

    if two_partials:
        # mine += mine_b (my two role partials), 128-row tiles.
        for tt in range(TT):
            r0, r1 = tt * 128, (tt + 1) * 128
            nisa.dma_compute(dst=mine[r0:r1, :], srcs=[mine[r0:r1, :], mine_b[r0:r1, :]], reduce_op=nl.add)
    if NC == 1:
        return out
    if no_fold:
        # The caller adds the two core partials (out is left unwritten).
        return out, part[0], part[1]
    # ---- LNC2: add the two partials ----
    nisa.core_barrier(data=part[0], cores=(0, 1))
    nisa.core_barrier(data=part[1], cores=(0, 1))
    for tt in range(pid, TT, 2):
        r0, r1 = tt * 128, (tt + 1) * 128
        nisa.dma_compute(dst=out[r0:r1, :], srcs=[part[0][r0:r1, :], part[1][r0:r1, :]], reduce_op=nl.add)
    return out, part[0], part[1]
