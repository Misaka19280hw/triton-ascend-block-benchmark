"""Reconstructed from merged.ttir for gc041.

Specialized to spec.json and physical grid (128, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 41b7f6e1b2b5f301add47024715fb1ede408e125a82bc26b094a9ccbee37745f
"""
import triton
import triton.language as tl


@triton.jit
def token_shift_bwd_kernel_long(
    dx,
    dy,
    cu_seqlens,
    chunk_indices,
    grad_cache_in,
    grad_cache_out,
    T,
    D: tl.constexpr,
    BD: tl.constexpr,
    BT: tl.constexpr,
    NB: tl.constexpr,
    ND: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    HAS_DCACHE: tl.constexpr,
):
    cst = tl.full((64,), 0.000000e+00, tl.float32)
    cst_0 = tl.full((64,), 64, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    v0 = tl.program_id(0)
    yPhysical = tl.program_id(1)
    yFactor = tl.full((), 8, tl.int32)
    v1 = yPhysical * yFactor
    v2 = v1 * T
    v3 = v1 + c1_i32
    v4 = v3 * T
    t_start = v0 * c64_i32
    t_end = t_start + c64_i32
    t_end_1 = tl.minimum(t_end, T)
    o_d = tl.arange(0, 64)
    m_d = o_d < cst_0
    b_dy = tl.broadcast_to(dy, (8, 64))
    v5 = v4 - c1_i32
    v6 = tl.broadcast_to(dx, (8, 64))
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
        b_dy_4 = (b_dy + batchOffset)
        b_dy_5 = tl.load(b_dy_4, mask=batchMask, other=batchZero)
        v7 = global_t == v5
        if v7:
            b_dx = batchZero - b_dy_5
            v8 = b_dx
        else:
            next_off = batchOffset + batchHop
            b_dx__r1 = batchZero - b_dy_5
            b_dx_6 = (b_dy + next_off)
            b_dx_7 = tl.load(b_dx_6, mask=batchMask, other=batchZero)
            b_dx_8 = b_dx__r1 + b_dx_7
            v8 = b_dx_8
        v9 = (v6 + batchOffset)
        tl.store(v9, v8, mask=batchMask)
    return
