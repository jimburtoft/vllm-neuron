"""On-chip part of ``item_tables_r`` (moe_itemloop_prefill.py): per-expert token counts,
item starts, token ranks and the (slot, weight) of every (token, k) pair, in one NKI call.

Replaces the torch [T, E] count / prefix / rank ops and the two [T, K] gathers (about 5 ms
of separate graph ops and their gaps per 512 prefill). Exact: every value is an integer
below 2^24 held in fp32, or a copied routing weight.

Inputs:  aff [T, E] fp32 (0 off the top-k), esel [T, K] int32 (the router's expert ids).
Outputs: dest [T, K] int32 (slot of the pair, or the dump slot NS + t*K + k when the
         weight is 0), wv [T, K] fp32 (weight, 0 when invalid), end [1, E] fp32 (item end
         offsets per expert, for the item->expert bucketize).
"""

import nki.isa as nisa
import nki.language as nl

F32 = nl.float32
I32 = nl.int32
BF = nl.bfloat16


def item_tables_kernel(aff, esel, SL: int, NS: int):
    T, E = aff.shape
    K = esel.shape[1]
    TT = T // 128
    NC = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    dest_o = nl.ndarray((T, K), dtype=I32, buffer=nl.shared_hbm)
    wv_o = nl.ndarray((T, K), dtype=F32, buffer=nl.shared_hbm)
    end_o = nl.ndarray((1, E), dtype=F32, buffer=nl.shared_hbm)

    ones = nl.ndarray((128, 1), dtype=F32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    # strictly lower triangular L[p, q] = 1 where q < p (tokens before p in the tile):
    # rank_in_tile[p, e] = sum_q L[p, q] keep[q, e]; as matmul stationary = L^T [q, p].
    LT = nl.ndarray((128, 128), dtype=F32, buffer=nl.sbuf)
    nisa.iota(dst=LT, pattern=[[1, 128]], offset=0, channel_multiplier=-1)  # LT[q, p] = p - q
    nisa.tensor_scalar(dst=LT, data=LT, op0=nl.greater, operand0=0.0)       # 1 where p > q
    # strictly upper triangular over experts: start[e] = sum_{e' < e} nb[e'].
    UE = nl.ndarray((E, E), dtype=F32, buffer=nl.sbuf)
    nisa.iota(dst=UE, pattern=[[1, E]], offset=0, channel_multiplier=-1)   # UE[e', e] = e - e'
    nisa.tensor_scalar(dst=UE, data=UE, op0=nl.greater, operand0=0.0)
    eid = nl.ndarray((128, K, E), dtype=F32, buffer=nl.sbuf)
    nisa.iota(dst=eid, pattern=[[0, K], [1, E]], offset=0, channel_multiplier=0)

    # pass 1: keep per tile (resident), column counts
    keep = nl.ndarray((128, TT, E), dtype=F32, buffer=nl.sbuf)
    a_sb = nl.ndarray((128, TT, E), dtype=F32, buffer=nl.sbuf)
    for tt in range(TT):
        nisa.dma_copy(dst=a_sb[:, tt, :], src=aff[tt * 128:(tt + 1) * 128, :])
        nisa.tensor_scalar(dst=keep[:, tt, :], data=a_sb[:, tt, :], op0=nl.not_equal, operand0=0.0)
    pc = nl.ndarray((1, E), dtype=F32, buffer=nl.psum)
    for tt in range(TT):
        nisa.nc_matmul(dst=pc, stationary=ones, moving=keep[:, tt, :], accumulate=(tt > 0))
    cnt = nl.ndarray((1, E), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=cnt, src=pc)
    # nb = ceil(cnt / SL) = floor((cnt + SL - 1) / SL), exact for integer cnt: (cnt + SL - 1) // SL
    # SL is a power of 2, so x * (1 / SL) is exact; floor by an exact integer count:
    # floor(y) = sum_{j=1..JMAX} [y >= j] (y <= T / SL + 1, a few compares at most).
    assert SL & (SL - 1) == 0
    nbv = nl.ndarray((1, E), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=nbv, data=cnt, op0=nl.add, operand0=float(SL - 1), op1=nl.multiply, operand1=1.0 / SL)
    fl = nl.ndarray((1, E), dtype=F32, buffer=nl.sbuf)
    nisa.memset(dst=fl, value=0.0)
    ge = nl.ndarray((1, E), dtype=F32, buffer=nl.sbuf)
    for jj in range(1, (T + SL - 1) // SL + 2):
        nisa.tensor_scalar(dst=ge, data=nbv, op0=nl.greater_equal, operand0=float(jj))
        nisa.tensor_tensor(dst=fl, data1=fl, data2=ge, op=nl.add)
    nbv = fl
    # start (exclusive cumsum) and end: column vector nb^T [E, 1] times UE -> [1, E]
    pnt = nl.ndarray((E, 1), dtype=F32, buffer=nl.psum)
    nisa.nc_transpose(dst=pnt, data=nbv)
    nbt = nl.ndarray((E, 1), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=nbt, src=pnt)
    ps = nl.ndarray((1, E), dtype=F32, buffer=nl.psum)
    nisa.nc_matmul(dst=ps, stationary=nbt, moving=UE)
    start = nl.ndarray((1, E), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=start, src=ps)
    endv = nl.ndarray((1, E), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=endv, data1=start, data2=nbv, op=nl.add)
    if pid == 0:
        nisa.dma_copy(dst=end_o, src=endv)
    # base[e] = SL * start[e], broadcast to 128 partitions with a ones matmul
    base1 = nl.ndarray((1, E), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=base1, data=start, op0=nl.multiply, operand0=float(SL))
    one_row = nl.ndarray((1, 128), dtype=F32, buffer=nl.sbuf)
    nisa.memset(dst=one_row, value=1.0)
    # pass 2: per tile, slot_te = base + prefix(before tile) + rank in tile; select the K pairs
    pre = nl.ndarray((1, E), dtype=F32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=pre, src=base1)
    for tt in range(TT):
        pr = nl.ndarray((128, E), dtype=F32, buffer=nl.psum)
        nisa.nc_matmul(dst=pr, stationary=LT, moving=keep[:, tt, :], accumulate=False)  # rank within tile
        nisa.nc_matmul(dst=pr, stationary=one_row, moving=pre, accumulate=True)         # + base + earlier tiles
        slot_te = nl.ndarray((128, E), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=slot_te, src=pr)
        # pre += column counts of this tile
        pcc = nl.ndarray((1, E), dtype=F32, buffer=nl.psum)
        nisa.nc_matmul(dst=pcc, stationary=ones, moving=keep[:, tt, :])
        tcnt = nl.ndarray((1, E), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tcnt, src=pcc)
        nisa.tensor_tensor(dst=pre, data1=pre, data2=tcnt, op=nl.add)
        # one-hot select of the K chosen experts
        es_i = nl.ndarray((128, K), dtype=I32, buffer=nl.sbuf)
        nisa.dma_copy(dst=es_i, src=esel[tt * 128:(tt + 1) * 128, :])
        es = nl.ndarray((128, K), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=es, src=es_i)
        oh = nl.ndarray((128, K, E), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=oh, data1=eid, data2=es.ap(pattern=[[K, 128], [1, K], [0, E]], offset=0), op=nl.equal)
        prod = nl.ndarray((128, K, E), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=prod, data1=oh, data2=a_sb.ap(pattern=[[TT * E, 128], [0, K], [1, E]], offset=tt * E), op=nl.multiply)
        wsel = nl.ndarray((128, K), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=wsel, op=nl.add, data=prod, axis=2)
        nisa.tensor_tensor(dst=prod, data1=oh, data2=slot_te.ap(pattern=[[E, 128], [0, K], [1, E]], offset=0), op=nl.multiply)
        slot = nl.ndarray((128, K), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=slot, op=nl.add, data=prod, axis=2)
        # dest = valid ? slot : NS + t*K + k
        valid = nl.ndarray((128, K), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=valid, data=wsel, op0=nl.not_equal, operand0=0.0)
        dump = nl.ndarray((128, K), dtype=F32, buffer=nl.sbuf)
        nisa.iota(dst=dump, pattern=[[1, K]], offset=NS + tt * 128 * K, channel_multiplier=K)
        diff = nl.ndarray((128, K), dtype=F32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=diff, data1=slot, data2=dump, op=nl.subtract)
        nisa.tensor_tensor(dst=diff, data1=diff, data2=valid, op=nl.multiply)
        nisa.tensor_tensor(dst=diff, data1=diff, data2=dump, op=nl.add)
        di = nl.ndarray((128, K), dtype=I32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=di, src=diff)
        nisa.tensor_tensor(dst=wsel, data1=wsel, data2=valid, op=nl.multiply)
        if NC == 1 or tt % NC == pid:  # LNC2: each core writes every other token tile
            nisa.dma_copy(dst=dest_o[tt * 128:(tt + 1) * 128, :], src=di)
            nisa.dma_copy(dst=wv_o[tt * 128:(tt + 1) * 128, :], src=wsel)
    return dest_o, wv_o, end_o
