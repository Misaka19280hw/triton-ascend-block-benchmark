"""Reconstructed from merged.ttir for gc068.

Specialized to spec.json and physical grid (1, 1, 224).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 16423e8fde8e15217e1ad96580a058163e19c623f4262a1372797b40c70230c5
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_bwd_kernel_dh_reduction(
    g,
    gk,
    gv,
    dhs,
    dhr,
    dh0,
    cu_seqlens,
    split_offsets,
    T,
    S: tl.constexpr,
    H: tl.constexpr,
    HQ: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NG: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_GV: tl.constexpr,
    STORE_INITIAL_STATE_GRADIENT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    c63_i32 = tl.full((), 63, tl.int32)
    b_dh = tl.full((192, 32), 0.000000e+00, tl.float32)
    NS = tl.full((), 255, tl.int32)
    c6144_i32 = tl.full((), 6144, tl.int32)
    c_neg1_i32 = tl.full((), -1, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c32_i64 = tl.full((), 32, tl.int64)
    c192_i64 = tl.full((), 192, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c32_i32 = tl.full((), 32, tl.int32)
    c2_i32 = tl.full((), 2, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    physicalx = tl.program_id(0)
    groupx = tl.full((), 3, tl.int32)
    v0 = physicalx * groupx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    v5 = v3 * T
    NS_0 = T + NS
    NS_1 = NS_0 // c256_i32
    boh = v3 * NS_1
    v6 = NS_1 - c2_i32
    p_dhs = v0 * c64_i32
    p_dhs_2 = v1 * c32_i32
    b_dh_4 = b_dh
    for arg4 in tl.range(c_neg1_i32, v6, c1_i32):
        v7 = v6 - arg4
        i_s = v7 + c_neg1_i32
        p_dhs_5 = boh + i_s
        p_dhs_6 = p_dhs_5 + c1_i32
        p_dhs_7 = p_dhs_6 * c4_i32
        p_dhs_8 = p_dhs_7 + v4
        p_dhs_9 = p_dhs_8 * c6144_i32
        p_dhs_10 = (dhs + p_dhs_9)
        p_dhs_11 = tl.make_block_ptr(base=p_dhs_10, shape=(c192_i64, c32_i64), strides=(c32_i64, c1_i64), offsets=(p_dhs, p_dhs_2), block_shape=(192, 32), order=(1, 0))
        p_dhr = p_dhs_5 * c4_i32
        p_dhr_12 = p_dhr + v4
        p_dhr_13 = p_dhr_12 * c6144_i32
        p_dhr_14 = (dhr + p_dhr_13)
        p_dhr_15 = tl.make_block_ptr(base=p_dhr_14, shape=(c192_i64, c32_i64), strides=(c32_i64, c1_i64), offsets=(p_dhs, p_dhs_2), block_shape=(192, 32), order=(1, 0))
        b_dh_16 = tl.load(p_dhs_11, boundary_check=(0, 1), padding_option='zero')
        b_dh_17 = b_dh_4 + b_dh_16
        tl.store(p_dhr_15, b_dh_17, boundary_check=(0, 1))
        v8 = i_s * c256_i32
        v9 = v8 + c256_i32
        v10 = tl.minimum(v9, T)
        v11 = v10 + c63_i32
        v12 = v11 // c64_i32
        v13 = v12 - c1_i32
        v14 = v8 + c63_i32
        v15 = v14 // c64_i32
        v16 = v15 - c1_i32
        b_dh_19 = b_dh_17
        for arg6 in tl.range(v16, v13, c1_i32):
            last_idx = v13 - arg6
            i_t = last_idx + v16
            last_idx_20 = i_t * c64_i32
            last_idx_21 = last_idx_20 + c64_i32
            last_idx_22 = tl.minimum(last_idx_21, T)
            last_idx_23 = last_idx_22 - c1_i32
            b_g_last = v5 + last_idx_23
            b_g_last_24 = b_g_last * c4_i32
            b_g_last_25 = (g + b_g_last_24)
            b_g_last_26 = (b_g_last_25 + v4)
            b_g_last_27 = tl.load(b_g_last_26)
            b_dh_28 = tl.exp(b_g_last_27)
            b_dh_29 = tl.broadcast_to(b_dh_28, (192, 32))
            b_dh_30 = b_dh_19 * b_dh_29
            b_dh_19 = b_dh_30
        b_dh_18 = b_dh_19
        b_dh_4 = b_dh_18
    b_dh_3 = b_dh_4
    return
