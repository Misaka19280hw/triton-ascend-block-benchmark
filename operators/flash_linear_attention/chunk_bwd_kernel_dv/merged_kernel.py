"""Reconstructed from merged.ttir for fl027.

Specialized to spec.json and physical grid (1, 2, 12).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 97737b46534143b0bc96879856d641addeffc66352ab05536e914a23d94d602b
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_bwd_kernel_dv(
    q,
    k,
    g,
    g_gamma,
    do,
    dv,
    dh,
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
    IS_VARLEN: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
):
    c2_i32 = tl.full((), 2, tl.int32)
    NT = tl.full((), 63, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    dh_0 = tl.full((), 8192, tl.int64)
    c512_i64 = tl.full((), 512, tl.int64)
    cst = tl.full((64,), 0.000000e+00, tl.float32)
    p_g = tl.full((), 4, tl.int64)
    cst_1 = tl.full((64, 128), 0.000000e+00, tl.float32)
    cst_2 = tl.full((64, 64), 0.000000e+00, tl.float32)
    c1_i64 = tl.full((), 1, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    c32_i32 = tl.full((), 32, tl.int32)
    c128_i64 = tl.full((), 128, tl.int64)
    c64_i64 = tl.full((), 64, tl.int64)
    c128_i32 = tl.full((), 128, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 4, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    NT_3 = T + NT
    NT_4 = NT_3 // c64_i32
    i_tg = v3 * NT_4
    i_tg_5 = i_tg + v1
    v5 = v3 * T
    q_6 = v5 * c4_i32
    q_7 = q_6 + v4
    q_8 = q_7 * c64_i32
    q_9 = (q + q_8)
    k_10 = (k + q_8)
    do_11 = q_7 * c128_i32
    do_12 = (do + do_11)
    dv_13 = (dv + do_11)
    dh_14 = i_tg_5 * c4_i32
    dh_15 = dh_14 + v4
    dh_16 = dh_15.to(tl.int64)
    dh_17 = dh_16 * dh_0
    dh_18 = (dh + dh_17)
    p_k = v1 * c64_i32
    p_k_19 = T.to(tl.int64)
    p_dh = v0 * c32_i32
    b_dv_62, b_A_63 = cst_1, cst_2
    for i_k in tl.range(c0_i32, c2_i32, c1_i32):
        p_k_64 = i_k * c32_i32
        p_k_65 = tl.make_block_ptr(base=k_10, shape=(p_k_19, c64_i64), strides=(c256_i64, c1_i64), offsets=(p_k, p_k_64), block_shape=(64, 32), order=(1, 0))
        p_q = tl.make_block_ptr(base=q_9, shape=(c64_i64, p_k_19), strides=(c1_i64, c256_i64), offsets=(p_k_64, p_k), block_shape=(32, 64), order=(0, 1))
        b_q = tl.load(p_q, boundary_check=(0, 1), padding_option='zero')
        b_k = tl.load(p_k_65, boundary_check=(0, 1), padding_option='zero')
        b_A_66 = tl.dot(b_k, b_q, acc=b_A_63, input_precision="ieee", out_dtype=tl.float32)
        p_dh_67 = tl.make_block_ptr(base=dh_18, shape=(c64_i64, c128_i64), strides=(c128_i64, c1_i64), offsets=(p_k_64, p_dh), block_shape=(32, 128), order=(1, 0))
        b_dh = tl.load(p_dh_67, boundary_check=(0, 1), padding_option='zero')
        b_dv_68 = tl.dot(b_k, b_dh, acc=b_dv_62, input_precision="ieee", out_dtype=tl.float32)
        b_dv_62, b_A_63 = b_dv_68, b_A_66
    b_A_result0, b_A_result1 = b_dv_62, b_A_63
    o_t = v1 * c64_i32
    o_t_20 = tl.arange(0, 64)
    o_t_21 = tl.broadcast_to(o_t, (64,))
    o_t_22 = o_t_21 + o_t_20
    m_t = tl.broadcast_to(T, (64,))
    m_t_23 = o_t_22 < m_t
    g_24 = (g + q_7)
    p_g_25 = T.to(tl.int64)
    p_g_26 = tl.make_block_ptr(base=g_24, shape=(p_g_25,), strides=(p_g,), offsets=(o_t,), block_shape=(64,), order=(0,))
    b_g = tl.load(p_g_26, boundary_check=(0,), padding_option='zero')
    b_g_last = o_t + c64_i32
    b_g_last_27 = tl.minimum(b_g_last, T)
    b_g_last_28 = b_g_last_27 - c1_i32
    b_g_last_29 = b_g_last_28 * c4_i32
    b_g_last_30 = (g_24 + b_g_last_29)
    b_g_last_31 = tl.load(b_g_last_30)
    m_A = tl.expand_dims(o_t_22, 1)
    m_A_32 = tl.expand_dims(o_t_22, 0)
    m_A_33 = tl.broadcast_to(m_A, (64, 64))
    m_A_34 = tl.broadcast_to(m_A_32, (64, 64))
    m_A_35 = m_A_33 <= m_A_34
    m_A_36 = tl.expand_dims(m_t_23, 1)
    m_A_37 = tl.expand_dims(m_t_23, 0)
    m_A_38 = tl.broadcast_to(m_A_36, (64, 64))
    m_A_39 = tl.broadcast_to(m_A_37, (64, 64))
    m_A_40 = m_A_38 & m_A_39
    m_A_41 = m_A_35 & m_A_40
    b_A_42 = tl.expand_dims(b_g, 0)
    b_A_43 = tl.expand_dims(b_g, 1)
    b_A_44 = tl.broadcast_to(b_A_42, (64, 64))
    b_A_45 = tl.broadcast_to(b_A_43, (64, 64))
    b_A_46 = b_A_44 - b_A_45
    b_A_47 = tl.exp2(b_A_46)
    b_A_48 = b_A_result1 * b_A_47
    b_A_49 = tl.broadcast_to(scale, (64, 64))
    b_A_50 = b_A_48 * b_A_49
    b_A_51 = tl.where(m_A_41, b_A_50, cst_2)
    b_A_52 = b_A_51.to(tl.float16)
    b_dv = cst - b_g
    b_dv_53 = tl.broadcast_to(b_g_last_31, (64,))
    b_dv_54 = b_dv + b_dv_53
    b_dv_55 = tl.exp2(b_dv_54)
    b_dv_56 = tl.where(m_t_23, b_dv_55, cst)
    b_dv_57 = tl.expand_dims(b_dv_56, 1)
    b_dv_58 = tl.broadcast_to(b_dv_57, (64, 128))
    b_dv_59 = b_A_result0 * b_dv_58
    p_do = v0 * c32_i32
    p_do_60 = tl.make_block_ptr(base=do_12, shape=(p_g_25, c128_i64), strides=(c512_i64, c1_i64), offsets=(o_t, p_do), block_shape=(64, 128), order=(1, 0))
    p_dv = tl.make_block_ptr(base=dv_13, shape=(p_g_25, c128_i64), strides=(c512_i64, c1_i64), offsets=(o_t, p_do), block_shape=(64, 128), order=(1, 0))
    b_do = tl.load(p_do_60, boundary_check=(0, 1), padding_option='zero')
    b_dv_61 = tl.dot(b_A_52, b_do, acc=b_dv_59, input_precision="ieee", out_dtype=tl.float32)
    v6 = b_dv_61.to(tl.float16)
    tl.store(p_dv, v6, boundary_check=(0, 1))
    return
