"""Reconstructed from merged.ttir for fl095.

Specialized to spec.json and physical grid (1, 56, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 7222e47fd035dfcccc59e788e0a42500d107b61e81c0a80a535a1b58623f9358
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_hgrn_bwd_kernel_o(
    g,
    gc,
    o,
    dx,
    dg,
    s_b,
    s_t,
    s_d,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    c127_i32 = tl.full((), 127, tl.int32)
    cst = tl.full((16, 1), 0.000000e+00, tl.float32)
    c_neg1_i32 = tl.full((), -1, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c128_i32 = tl.full((), 128, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    v0 = tl.program_id(0)
    physical = tl.program_id(1)
    lanes = tl.full((), 16, tl.int32)
    batches = tl.full((), 16, tl.int64)
    first = tl.full((), 0, tl.int32)
    v1 = physical * lanes
    mask = v0 < c1_i32
    v2 = T + c127_i32
    v3 = v2 // c128_i32
    v4 = v3 - c1_i32
    p_g = v1 * s_b
    p_g_0 = (g + p_g)
    p_g_1 = T.to(tl.int64)
    p_gc = (gc + p_g)
    p_o = (o + p_g)
    p_dx = (dx + p_g)
    p_dg = (dg + p_g)
    b_ht = v1 * T
    b_ht_2 = (dx + b_ht)
    for arg7 in tl.range(c_neg1_i32, v4, c1_i32):
        v5 = v4 - arg7
        i_t = v5 + c_neg1_i32
        p_g_3 = i_t * c128_i32
        pitch0 = s_b.to(tl.int64)
        p_g_4 = tl.make_block_ptr(base=p_g_0, shape=(batches, p_g_1, c1_i64), strides=(pitch0, c1_i64, c1_i64), offsets=(first, p_g_3, v0), block_shape=(16, 128, 1), order=(2, 1, 0))
        pitch1 = s_b.to(tl.int64)
        p_gc_5 = tl.make_block_ptr(base=p_gc, shape=(batches, p_g_1, c1_i64), strides=(pitch1, c1_i64, c1_i64), offsets=(first, p_g_3, v0), block_shape=(16, 128, 1), order=(2, 1, 0))
        p_o_6 = p_g_3 - c1_i32
        pitch2 = s_b.to(tl.int64)
        p_o_7 = tl.make_block_ptr(base=p_o, shape=(batches, p_g_1, c1_i64), strides=(pitch2, c1_i64, c1_i64), offsets=(first, p_o_6, v0), block_shape=(16, 128, 1), order=(2, 1, 0))
        pitch3 = s_b.to(tl.int64)
        p_dx_8 = tl.make_block_ptr(base=p_dx, shape=(batches, p_g_1, c1_i64), strides=(pitch3, c1_i64, c1_i64), offsets=(first, p_g_3, v0), block_shape=(16, 128, 1), order=(2, 1, 0))
        pitch4 = s_b.to(tl.int64)
        p_dg_9 = tl.make_block_ptr(base=p_dg, shape=(batches, p_g_1, c1_i64), strides=(pitch4, c1_i64, c1_i64), offsets=(first, p_g_3, v0), block_shape=(16, 128, 1), order=(2, 1, 0))
        mask_t = v5 * c128_i32
        mask_t_10 = mask_t < T
        mask_t_11 = mask & mask_t_10
        mask_t_12 = tl.broadcast_to(mask_t_11, (16, 1))
        b_ht_13 = (b_ht_2 + mask_t)
        b_ht_14 = (b_ht_13 + v0)
        carryBase = tl.broadcast_to(b_ht_14, (16, 1))
        batchRange = tl.arange(0, 16)
        batchStride = tl.broadcast_to(s_b, (16,))
        carryOffsets = batchRange * batchStride
        offsetCol = tl.expand_dims(carryOffsets, 1)
        b_ht_15 = (carryBase + offsetCol)
        b_ht_16 = tl.load(b_ht_15, mask=mask_t_12, other=cst)
        b_g = tl.load(p_g_4, boundary_check=(1, 2), padding_option='zero')
        b_gc = tl.load(p_gc_5, boundary_check=(1, 2), padding_option='zero')
        b_o = tl.load(p_o_7, boundary_check=(1, 2), padding_option='zero')
        b_dx = tl.load(p_dx_8, boundary_check=(1, 2), padding_option='zero')
        b_dx_17 = tl.exp(b_gc)
        b_dx_18 = tl.expand_dims(b_ht_16, 1)
        b_dx_19 = tl.broadcast_to(b_dx_18, (16, 128, 1))
        b_dx_20 = b_dx_17 * b_dx_19
        b_dx_21 = b_dx + b_dx_20
        b_dg = b_o * b_dx_21
        b_dg_22 = tl.exp(b_g)
        b_dg_23 = b_dg * b_dg_22
        tl.store(p_dx_8, b_dx_21, boundary_check=(1, 2))
        tl.store(p_dg_9, b_dg_23, boundary_check=(1, 2))
    return
