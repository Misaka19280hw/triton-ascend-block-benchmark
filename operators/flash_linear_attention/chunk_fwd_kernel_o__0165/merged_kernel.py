"""Reconstructed from merged.ttir for fl025.

Specialized to spec.json and physical grid (1, 1, 56).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 e36e9ee6835d6be4a6b180dc652c097111e26ef67d187c6bce7e09e7ec72d32f
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_fwd_kernel_o(
    q,
    k,
    v,
    h,
    g,
    g_gamma,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    NT = tl.full((), 15, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    h_0 = tl.full((), 98304, tl.int64)
    c768_i64 = tl.full((), 768, tl.int64)
    p_g = tl.full((), 2, tl.int64)
    cst = tl.full((16, 16), 0.000000e+00, tl.float32)
    cst_1 = tl.full((16, 384), 0.000000e+00, tl.float32)
    c1_i64 = tl.full((), 1, tl.int64)
    c512_i64 = tl.full((), 512, tl.int64)
    c128_i32 = tl.full((), 128, tl.int32)
    c16_i32 = tl.full((), 16, tl.int32)
    c384_i64 = tl.full((), 384, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    c384_i32 = tl.full((), 384, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    c2_i32 = tl.full((), 2, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 3, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c2_i32
    v4 = v2 % c2_i32
    NT_2 = T + NT
    NT_3 = NT_2 // c16_i32
    i_tg = v3 * NT_3
    i_tg_4 = i_tg + v1
    v5 = v3 * T
    q_5 = v5 * c2_i32
    q_6 = q_5 + v4
    q_7 = q_6 * c256_i32
    q_8 = (q + q_7)
    k_9 = (k + q_7)
    v_10 = q_6 * c384_i32
    v_11 = (v + v_10)
    o_12 = (o + v_10)
    h_13 = i_tg_4 * c2_i32
    h_14 = h_13 + v4
    h_15 = h_14.to(tl.int64)
    h_16 = h_15 * h_0
    h_17 = (h + h_16)
    p_q = v1 * c16_i32
    p_q_18 = T.to(tl.int64)
    p_h = v0 * c128_i32
    b_o_54, b_A_55 = cst_1, cst
    for i_k in tl.range(c0_i32, c2_i32, c1_i32):
        p_q_56 = i_k * c128_i32
        p_q_57 = tl.make_block_ptr(base=q_8, shape=(p_q_18, c256_i64), strides=(c512_i64, c1_i64), offsets=(p_q, p_q_56), block_shape=(16, 128), order=(1, 0))
        p_k = tl.make_block_ptr(base=k_9, shape=(c256_i64, p_q_18), strides=(c1_i64, c512_i64), offsets=(p_q_56, p_q), block_shape=(128, 16), order=(0, 1))
        p_h_58 = tl.make_block_ptr(base=h_17, shape=(c256_i64, c384_i64), strides=(c384_i64, c1_i64), offsets=(p_q_56, p_h), block_shape=(128, 384), order=(1, 0))
        b_q = tl.load(p_q_57, boundary_check=(0, 1), padding_option='zero')
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option='zero')
        b_h = tl.load(p_h_58, boundary_check=(0, 1), padding_option='zero')
        b_o_59 = tl.dot(b_q, b_h, acc=b_o_54, input_precision="ieee", out_dtype=tl.float32)
        b_A_60 = tl.dot(b_q, b_k, acc=b_A_55, input_precision="ieee", out_dtype=tl.float32)
        b_o_54, b_A_55 = b_o_59, b_A_60
    b_A_result0, b_A_result1 = b_o_54, b_A_55
    g_19 = (g + q_6)
    p_g_20 = v1 * c16_i32
    p_g_21 = T.to(tl.int64)
    p_g_22 = tl.make_block_ptr(base=g_19, shape=(p_g_21,), strides=(p_g,), offsets=(p_g_20,), block_shape=(16,), order=(0,))
    b_g = tl.load(p_g_22, boundary_check=(0,), padding_option='zero')
    b_o = tl.exp2(b_g)
    b_o_23 = tl.expand_dims(b_o, 1)
    b_o_24 = tl.broadcast_to(b_o_23, (16, 384))
    b_o_25 = b_A_result0 * b_o_24
    b_A_26 = tl.expand_dims(b_g, 1)
    b_A_27 = tl.expand_dims(b_g, 0)
    b_A_28 = tl.broadcast_to(b_A_26, (16, 16))
    b_A_29 = tl.broadcast_to(b_A_27, (16, 16))
    b_A_30 = b_A_28 - b_A_29
    b_A_31 = tl.exp2(b_A_30)
    b_A_32 = b_A_result1 * b_A_31
    o_t = tl.arange(0, 16)
    o_t_33 = tl.broadcast_to(p_g_20, (16,))
    o_t_34 = o_t_33 + o_t
    m_t = tl.broadcast_to(T, (16,))
    m_t_35 = o_t_34 < m_t
    m_A = tl.expand_dims(o_t_34, 1)
    m_A_36 = tl.expand_dims(o_t_34, 0)
    m_A_37 = tl.broadcast_to(m_A, (16, 16))
    m_A_38 = tl.broadcast_to(m_A_36, (16, 16))
    m_A_39 = m_A_37 >= m_A_38
    m_A_40 = tl.expand_dims(m_t_35, 1)
    m_A_41 = tl.expand_dims(m_t_35, 0)
    m_A_42 = tl.broadcast_to(m_A_40, (16, 16))
    m_A_43 = tl.broadcast_to(m_A_41, (16, 16))
    m_A_44 = m_A_42 & m_A_43
    m_A_45 = m_A_39 & m_A_44
    b_A_46 = tl.where(m_A_45, b_A_32, cst)
    p_v = v0 * c128_i32
    p_v_47 = tl.make_block_ptr(base=v_11, shape=(p_g_21, c384_i64), strides=(c768_i64, c1_i64), offsets=(p_g_20, p_v), block_shape=(16, 384), order=(1, 0))
    p_o = tl.make_block_ptr(base=o_12, shape=(p_g_21, c384_i64), strides=(c768_i64, c1_i64), offsets=(p_g_20, p_v), block_shape=(16, 384), order=(1, 0))
    b_v = tl.load(p_v_47, boundary_check=(0, 1), padding_option='zero')
    b_o_48 = tl.broadcast_to(scale, (16, 384))
    b_o_49 = b_o_25 * b_o_48
    b_o_50 = b_A_46.to(tl.float16)
    b_o_51 = tl.dot(b_o_50, b_v, acc=cst_1, input_precision="ieee", out_dtype=tl.float32)
    b_o_52 = b_o_51 * b_o_48
    b_o_53 = b_o_49 + b_o_52
    v6 = b_o_53.to(tl.float16)
    tl.store(p_o, v6, boundary_check=(0, 1))
    return
