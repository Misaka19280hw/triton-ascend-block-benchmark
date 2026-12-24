"""Reconstructed from merged.ttir for gc066.

Specialized to spec.json and physical grid (1, 1, 224).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 381d7c9a78d27fdf61a1cac85a821d50a240a53b2ca056f50b47611269cbcf33
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_fwd_kernel_h_reduction(
    g,
    gk,
    gv,
    hs,
    hr,
    ht,
    cu_seqlens,
    split_offsets,
    T,
    S: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_GV: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    c63_i32 = tl.full((), 63, tl.int32)
    b_h = tl.full((192, 32), 0.000000e+00, tl.float32)
    NS = tl.full((), 255, tl.int32)
    c6144_i32 = tl.full((), 6144, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c32_i64 = tl.full((), 32, tl.int64)
    c192_i64 = tl.full((), 192, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c32_i32 = tl.full((), 32, tl.int32)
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
    p_hs = v0 * c64_i32
    p_hs_2 = v1 * c32_i32
    b_g_last = v5 * c4_i32
    b_g_last_3 = (g + b_g_last)
    b_h_5 = b_h
    for i_s in tl.range(c1_i32, NS_1, c1_i32):
        p_hs_6 = boh + i_s
        p_hs_7 = p_hs_6 - c1_i32
        p_hs_8 = p_hs_7 * c4_i32
        p_hs_9 = p_hs_8 + v4
        p_hs_10 = p_hs_9 * c6144_i32
        p_hs_11 = (hs + p_hs_10)
        p_hs_12 = tl.make_block_ptr(base=p_hs_11, shape=(c192_i64, c32_i64), strides=(c32_i64, c1_i64), offsets=(p_hs, p_hs_2), block_shape=(192, 32), order=(1, 0))
        p_hr = p_hs_6 * c4_i32
        p_hr_13 = p_hr + v4
        p_hr_14 = p_hr_13 * c6144_i32
        p_hr_15 = (hr + p_hr_14)
        p_hr_16 = tl.make_block_ptr(base=p_hr_15, shape=(c192_i64, c32_i64), strides=(c32_i64, c1_i64), offsets=(p_hs, p_hs_2), block_shape=(192, 32), order=(1, 0))
        b_h_17 = tl.load(p_hs_12, boundary_check=(0, 1), padding_option='zero')
        b_h_18 = b_h_5 + b_h_17
        tl.store(p_hr_16, b_h_18, boundary_check=(0, 1))
        v6 = i_s * c256_i32
        v7 = v6 + c63_i32
        v8 = v7 // c64_i32
        v9 = v6 + c256_i32
        v10 = tl.minimum(v9, T)
        v11 = v10 + c63_i32
        v12 = v11 // c64_i32
        b_h_20 = b_h_18
        for i_t in tl.range(v8, v12, c1_i32):
            last_idx = i_t * c64_i32
            last_idx_21 = last_idx + c64_i32
            last_idx_22 = tl.minimum(last_idx_21, T)
            last_idx_23 = last_idx_22 - c1_i32
            b_g_last_24 = last_idx_23 * c4_i32
            b_g_last_25 = (b_g_last_3 + b_g_last_24)
            b_g_last_26 = (b_g_last_25 + v4)
            b_g_last_27 = tl.load(b_g_last_26)
            b_h_28 = tl.exp(b_g_last_27)
            b_h_29 = tl.broadcast_to(b_h_28, (192, 32))
            b_h_30 = b_h_20 * b_h_29
            b_h_20 = b_h_30
        b_h_19 = b_h_20
        b_h_5 = b_h_19
    b_h_4 = b_h_5
    return
