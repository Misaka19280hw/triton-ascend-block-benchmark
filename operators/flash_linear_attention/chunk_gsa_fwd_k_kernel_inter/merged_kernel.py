"""Reconstructed from merged.ttir for fl087.

Specialized to spec.json and physical grid (2, 2, 56).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 54a8c91dae9c458e09e8a9d8894447ff6ad31159389d873421106eaa173e7000
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_gsa_fwd_k_kernel_inter(
    q,
    k,
    h,
    g,
    o,
    A,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    HQ: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    c8_i32 = tl.full((), 8, tl.int32)
    NT = tl.full((), 63, tl.int32)
    c196608_i32 = tl.full((), 196608, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    p_A = tl.full((), 64, tl.int64)
    c3072_i64 = tl.full((), 3072, tl.int64)
    cst = tl.full((64, 64), 0.000000e+00, tl.float32)
    zWide = tl.full((64, 384), 0.000000e+00, tl.float32)
    c768_i64 = tl.full((), 768, tl.int64)
    c768_i32 = tl.full((), 768, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    c32_i32 = tl.full((), 32, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 6, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    NT_0 = T + NT
    NT_1 = NT_0 // c64_i32
    i_tg = v3 * NT_1
    i_tg_2 = i_tg + v1
    v5 = v3 * T
    o_i = tl.arange(0, 64)
    m_s = tl.expand_dims(o_i, 1)
    m_s_3 = tl.expand_dims(o_i, 0)
    m_s_4 = tl.broadcast_to(m_s, (64, 64))
    m_s_5 = tl.broadcast_to(m_s_3, (64, 64))
    m_s_6 = m_s_4 >= m_s_5
    p_q = v5 * c4_i32
    p_q_7 = p_q + v4
    p_q_8 = p_q_7 * c256_i32
    p_q_9 = (q + p_q_8)
    p_q_10 = v1 * c64_i32
    p_q_11 = T.to(tl.int64)
    p_k = (k + p_q_8)
    p_h = i_tg_2 * c4_i32
    p_h_12 = p_h + v4
    p_h_13 = p_h_12 * c196608_i32
    p_h_14 = (h + p_h_13)
    p_h_15 = v0 * c64_i32
    b_q = tl.broadcast_to(scale, (64, 32))
    b_o_29, b_A_30 = zWide, cst
    for i_k in tl.range(c0_i32, c8_i32, c1_i32):
        p_q_31 = i_k * c32_i32
        p_q_32 = tl.make_block_ptr(base=p_q_9, shape=(p_q_11, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_q_10, p_q_31), block_shape=(64, 32), order=(1, 0))
        p_k_33 = tl.make_block_ptr(base=p_k, shape=(c256_i64, p_q_11), strides=(c1_i64, c1024_i64), offsets=(p_q_31, p_q_10), block_shape=(32, 64), order=(0, 1))
        p_h_34 = tl.make_block_ptr(base=p_h_14, shape=(c256_i64, c768_i64), strides=(c768_i64, c1_i64), offsets=(p_q_31, p_h_15), block_shape=(32, 384), order=(1, 0))
        b_q_35 = tl.load(p_q_32, boundary_check=(0, 1), padding_option='zero')
        b_q_36 = b_q_35.to(tl.float32)
        b_q_37 = b_q_36 * b_q
        b_q_38 = b_q_37.to(tl.float16)
        b_k = tl.load(p_k_33, boundary_check=(0, 1), padding_option='zero')
        b_h = tl.load(p_h_34, boundary_check=(0, 1), padding_option='zero')
        b_o_39 = tl.dot(b_q_38, b_h, acc=b_o_29, input_precision="ieee", out_dtype=tl.float32)
        b_A_40 = tl.dot(b_q_38, b_k, acc=b_A_30, input_precision="ieee", out_dtype=tl.float32)
        b_o_29, b_A_30 = b_o_39, b_A_40
    b_A_result0, b_A_result1 = b_o_29, b_A_30
    p_g = v5 * c4_i32
    p_g_16 = p_g + v4
    p_g_17 = p_g_16 * c768_i32
    p_g_18 = (g + p_g_17)
    p_g_19 = v1 * c64_i32
    p_g_20 = v0 * c64_i32
    p_g_21 = T.to(tl.int64)
    p_g_22 = tl.make_block_ptr(base=p_g_18, shape=(p_g_21, c768_i64), strides=(c3072_i64, c1_i64), offsets=(p_g_19, p_g_20), block_shape=(64, 384), order=(1, 0))
    p_o = (o + p_g_17)
    p_o_23 = tl.make_block_ptr(base=p_o, shape=(p_g_21, c768_i64), strides=(c3072_i64, c1_i64), offsets=(p_g_19, p_g_20), block_shape=(64, 384), order=(1, 0))
    p_A_24 = p_g_16 * c64_i32
    p_A_25 = (A + p_A_24)
    p_A_26 = tl.make_block_ptr(base=p_A_25, shape=(p_g_21, p_A), strides=(c256_i64, c1_i64), offsets=(p_g_19, c0_i32), block_shape=(64, 64), order=(1, 0))
    b_g = tl.load(p_g_22, boundary_check=(0, 1), padding_option='zero')
    b_o = tl.exp2(b_g)
    b_o_27 = b_A_result0 * b_o
    v6 = b_o_27.to(tl.float16)
    tl.store(p_o_23, v6, boundary_check=(0, 1))
    b_A_28 = tl.where(m_s_6, b_A_result1, cst)
    v7 = v0 == c0_i32
    if v7:
        v8 = b_A_28.to(tl.float16)
        tl.store(p_A_26, v8, boundary_check=(0, 1))
    return
