"""Reconstructed from merged.ttir for gc039.

Specialized to spec.json and physical grid (128, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 976e6dbd33369d0fa4465ade2609eab543dbe86e31d29ebb52241188e637f324
"""
import triton
import triton.language as tl


@triton.jit
def token_shift_fwd_kernel_long(
    x,
    y,
    cu_seqlens,
    chunk_indices,
    cache,
    cache_out,
    T,
    D: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
    NB: tl.constexpr,
    ND: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
):
    c1_i32 = tl.full((), 1, tl.int32)
    cst = tl.full((64,), 0.000000e+00, tl.float32)
    cst_0 = tl.full((64,), 64, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    v0 = tl.program_id(0)
    yPhysical = tl.program_id(1)
    yFactor = tl.full((), 8, tl.int32)
    v1 = yPhysical * yFactor
    v2 = v1 * T
    t_start = v0 * c64_i32
    t_end = t_start + c64_i32
    t_end_1 = tl.minimum(t_end, T)
    o_d = tl.arange(0, 64)
    m_d = o_d < cst_0
    b_x = tl.broadcast_to(x, (8, 64))
    v3 = tl.broadcast_to(y, (8, 64))
    batchLanes = tl.arange(0, 8)
    batchStride = T * c64_i32
    batchWidth = tl.broadcast_to(batchStride, (8,))
    batchStep = batchLanes * batchWidth
    batchStep1 = tl.expand_dims(batchStep, 1)
    batchDelta = tl.broadcast_to(batchStep1, (8, 64))
    batchMask1 = tl.expand_dims(m_d, 0)
    batchMask = tl.broadcast_to(batchMask1, (8, 64))
    batchZero1 = tl.expand_dims(cst, 0)
    batchZero = tl.broadcast_to(batchZero1, (8, 64))
    batchHop1 = tl.expand_dims(cst_0, 0)
    batchHop = tl.broadcast_to(batchHop1, (8, 64))
    for t in tl.range(t_start, t_end_1, c1_i32):
        global_t = v2 + t
        offset = global_t * c64_i32
        offset_2 = tl.broadcast_to(offset, (64,))
        offset_3 = offset_2 + o_d
        batchOffset1 = tl.expand_dims(offset_3, 0)
        batchOffsetB = tl.broadcast_to(batchOffset1, (8, 64))
        batchOffset = batchOffsetB + batchDelta
        b_x_4 = (b_x + batchOffset)
        b_x_5 = tl.load(b_x_4, mask=batchMask, other=batchZero)
        is_first = global_t == v2
        if is_first:
            delta = batchZero - b_x_5
            v4 = delta
        else:
            prev_off = batchOffset - batchHop
            b_prev = (b_x + prev_off)
            b_prev_6 = tl.load(b_prev, mask=batchMask, other=batchZero)
            delta__r1 = b_prev_6 - b_x_5
            v4 = delta__r1
        v5 = (v3 + batchOffset)
        tl.store(v5, v4, mask=batchMask)
    return
