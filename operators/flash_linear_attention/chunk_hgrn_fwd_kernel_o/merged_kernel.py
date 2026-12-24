"""Reconstructed from merged.ttir for fl093.

Specialized to spec.json and physical grid (1, 112, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 1997ebd6991fa95532f8e561c09bb7af6caa0bec31b26bcbea448dcff4c10f9b
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_hgrn_fwd_kernel_o(
    gc,
    o,
    s_b,
    s_t,
    s_d,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    c127_i32 = tl.full((), 127, tl.int32)
    cst = tl.full((8, 2), 0.000000e+00, tl.float32)
    c_neg2_i32 = tl.full((), -2, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c2_i64 = tl.full((), 2, tl.int64)
    c128_i32 = tl.full((), 128, tl.int32)
    mask = tl.full((8, 2), 2, tl.int32)
    c2_i32 = tl.full((), 2, tl.int32)
    v0 = tl.program_id(0)
    physical = tl.program_id(1)
    lanes = tl.full((), 8, tl.int32)
    batches = tl.full((), 8, tl.int64)
    first = tl.full((), 0, tl.int32)
    v1 = physical * lanes
    o_d = v0 * c2_i32
    cols = tl.arange(0, 2)
    oneRow = tl.expand_dims(cols, 0)
    o_d_0 = tl.broadcast_to(oneRow, (8, 2))
    o_d_1 = tl.broadcast_to(o_d, (8, 2))
    o_d_2 = o_d_1 + o_d_0
    mask_3 = o_d_2 < mask
    v2 = T + c127_i32
    v3 = v2 // c128_i32
    p_gc = v1 * s_b
    p_gc_4 = (gc + p_gc)
    p_gc_5 = T.to(tl.int64)
    p_gc_6 = s_t.to(tl.int64)
    p_o = (o + p_gc)
    b_h0 = v1 * T
    b_h0_7 = b_h0 * c2_i32
    b_h0_8 = (o + b_h0_7)
    for i_t in tl.range(c1_i32, v3, c1_i32):
        p_gc_9 = i_t * c128_i32
        pitch0 = s_b.to(tl.int64)
        p_gc_10 = tl.make_block_ptr(base=p_gc_4, shape=(batches, p_gc_5, c2_i64), strides=(pitch0, p_gc_6, c1_i64), offsets=(first, p_gc_9, o_d), block_shape=(8, 128, 2), order=(2, 1, 0))
        pitch1 = s_b.to(tl.int64)
        p_o_11 = tl.make_block_ptr(base=p_o, shape=(batches, p_gc_5, c2_i64), strides=(pitch1, p_gc_6, c1_i64), offsets=(first, p_gc_9, o_d), block_shape=(8, 128, 2), order=(2, 1, 0))
        b_h0_12 = i_t * c256_i32
        b_h0_13 = (b_h0_8 + b_h0_12)
        b_h0_14 = (b_h0_13 + c_neg2_i32)
        b_h0_15 = tl.broadcast_to(b_h0_14, (8, 2))
        batchRange = tl.arange(0, 8)
        batchStride = tl.broadcast_to(s_b, (8,))
        carryOffsets = batchRange * batchStride
        offsetCol = tl.expand_dims(carryOffsets, 1)
        offsets = tl.broadcast_to(offsetCol, (8, 2))
        carryIndex = offsets + o_d_2
        b_h0_16 = (b_h0_15 + carryIndex)
        b_h0_17 = tl.load(b_h0_16, mask=mask_3, other=cst)
        b_gc = tl.load(p_gc_10, boundary_check=(1, 2), padding_option='zero')
        b_o = tl.load(p_o_11, boundary_check=(1, 2), padding_option='zero')
        b_o_18 = tl.exp(b_gc)
        b_o_19 = tl.expand_dims(b_h0_17, 1)
        b_o_20 = tl.broadcast_to(b_o_19, (8, 128, 2))
        b_o_21 = b_o_18 * b_o_20
        b_o_22 = b_o + b_o_21
        tl.store(p_o_11, b_o_22, boundary_check=(1, 2))
    return
