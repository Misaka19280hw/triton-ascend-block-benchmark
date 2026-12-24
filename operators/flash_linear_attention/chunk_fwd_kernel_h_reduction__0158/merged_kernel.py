"""Reconstructed from merged.ttir for fl023.

Specialized to spec.json and physical grid (1, 1, 56).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 78dbd0e43fb4a3358cdd49aff8e5543d6e70b04c7488737dcf003bd0e3ebd575
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_fwd_kernel_h_reduction(
    h,
    g,
    gk,
    gv,
    kvt,
    ht,
    cu_seqlens,
    chunk_offsets,
    T,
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
    b_h = tl.full((32, 512), 0.000000e+00, tl.float32)
    NT = tl.full((), 63, tl.int32)
    c4096_i32 = tl.full((), 4096, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c512_i64 = tl.full((), 512, tl.int64)
    c8_i64 = tl.full((), 8, tl.int64)
    c128_i32 = tl.full((), 128, tl.int32)
    c32_i32 = tl.full((), 32, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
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
    p_h = v0 * c32_i32
    p_h_2 = v1 * c128_i32
    b_g_last = v5 * c8_i32
    b_g_last_3 = (g + b_g_last)
    b_h_5 = b_h
    for i_t in tl.range(c0_i32, NT_1, c1_i32):
        p_h_6 = boh + i_t
        p_h_7 = p_h_6 * c8_i32
        p_h_8 = p_h_7 + v4
        p_h_9 = p_h_8 * c4096_i32
        p_h_10 = (h + p_h_9)
        p_h_11 = tl.make_block_ptr(base=p_h_10, shape=(c8_i64, c512_i64), strides=(c512_i64, c1_i64), offsets=(p_h, p_h_2), block_shape=(32, 512), order=(1, 0))
        b_h_12 = tl.load(p_h_11, boundary_check=(0, 1), padding_option='zero')
        b_h_13 = b_h_5 + b_h_12
        v6 = i_t > c0_i32
        if v6:
            tl.store(p_h_11, b_h_13, boundary_check=(0, 1))
        last_idx = i_t * c64_i32
        last_idx_14 = last_idx + c64_i32
        last_idx_15 = tl.minimum(last_idx_14, T)
        last_idx_16 = last_idx_15 - c1_i32
        b_g_last_17 = last_idx_16 * c8_i32
        b_g_last_18 = (b_g_last_3 + b_g_last_17)
        b_g_last_19 = (b_g_last_18 + v4)
        b_g_last_20 = tl.load(b_g_last_19)
        b_h_21 = tl.exp(b_g_last_20)
        b_h_22 = tl.broadcast_to(b_h_21, (32, 512))
        b_h_23 = b_h_13 * b_h_22
        b_h_5 = b_h_23
    b_h_4 = b_h_5
    return
