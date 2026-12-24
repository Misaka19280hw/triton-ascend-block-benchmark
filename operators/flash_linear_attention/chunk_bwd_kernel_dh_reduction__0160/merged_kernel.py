"""Reconstructed from merged.ttir for gc064.

Specialized to spec.json and physical grid (1, 1, 56).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 2ffa8d7f10f37b5a7a070575d10225243a550faf6ea2a83e76da0df5e6dd9874
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_bwd_kernel_dh_reduction(
    g,
    gk,
    gv,
    dh,
    doq0,
    dh0,
    cu_seqlens,
    chunk_offsets,
    T,
    HQ: tl.constexpr,
    H: tl.constexpr,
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
    b_dh = tl.full((32, 512), 0.000000e+00, tl.float32)
    NT = tl.full((), 63, tl.int32)
    c4096_i32 = tl.full((), 4096, tl.int32)
    c_neg1_i32 = tl.full((), -1, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c512_i64 = tl.full((), 512, tl.int64)
    c8_i64 = tl.full((), 8, tl.int64)
    c128_i32 = tl.full((), 128, tl.int32)
    c32_i32 = tl.full((), 32, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    v0 = tl.program_id(0)
    physicaly = tl.program_id(1)
    groupy = tl.full((), 4, tl.int32)
    v1 = physicaly * groupy
    v2 = tl.program_id(2)
    v3 = v2 // c8_i32
    v4 = v2 % c8_i32
    v5 = v3 * T
    NT_0 = T + NT
    NT_1 = NT_0 // c64_i32
    boh = v3 * NT_1
    v6 = NT_1 - c1_i32
    p_dh = v0 * c32_i32
    p_dh_2 = v1 * c128_i32
    b_dh_4 = b_dh
    for arg3 in tl.range(c_neg1_i32, v6, c1_i32):
        v7 = v6 - arg3
        i_t = v7 + c_neg1_i32
        p_dh_5 = boh + i_t
        p_dh_6 = p_dh_5 * c8_i32
        p_dh_7 = p_dh_6 + v4
        p_dh_8 = p_dh_7 * c4096_i32
        p_dh_9 = (dh + p_dh_8)
        p_dh_10 = tl.make_block_ptr(base=p_dh_9, shape=(c8_i64, c512_i64), strides=(c512_i64, c1_i64), offsets=(p_dh, p_dh_2), block_shape=(32, 512), order=(1, 0))
        b_dh_11 = tl.load(p_dh_10, boundary_check=(0, 1), padding_option='zero')
        b_dh_12 = b_dh_4 + b_dh_11
        v8 = i_t < v6
        if v8:
            tl.store(p_dh_10, b_dh_12, boundary_check=(0, 1))
        last_idx = i_t * c64_i32
        last_idx_13 = last_idx + c64_i32
        last_idx_14 = tl.minimum(last_idx_13, T)
        last_idx_15 = last_idx_14 - c1_i32
        b_g_last = v5 + last_idx_15
        b_g_last_16 = b_g_last * c8_i32
        b_g_last_17 = (g + b_g_last_16)
        b_g_last_18 = (b_g_last_17 + v4)
        b_g_last_19 = tl.load(b_g_last_18)
        b_dh_20 = tl.exp(b_g_last_19)
        b_dh_21 = tl.broadcast_to(b_dh_20, (32, 512))
        b_dh_22 = b_dh_12 * b_dh_21
        b_dh_4 = b_dh_22
    b_dh_3 = b_dh_4
    return
