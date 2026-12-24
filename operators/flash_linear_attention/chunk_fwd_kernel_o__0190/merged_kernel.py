"""Reconstructed from merged.ttir for fl044.

Specialized to spec.json and physical grid (2, 1, 28).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 83cc1e409c7890e7c43cbc423e4b136a5f58c9cecd120ccabec8fa2afac935cc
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
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    num_householder: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    NT = tl.full((), 63, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    h_0 = tl.full((), 65536, tl.int64)
    p_g = tl.full((), 4, tl.int64)
    cst = tl.full((64, 64), 0.000000e+00, tl.float32)
    zWide = tl.full((64, 128), 0.000000e+00, tl.float32)
    c1_i64 = tl.full((), 1, tl.int64)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c256_i64 = tl.full((), 256, tl.int64)
    c256_i32 = tl.full((), 256, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 2, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    NT_1 = T + NT
    NT_2 = NT_1 // c64_i32
    i_tg = v3 * NT_2
    i_tg_3 = i_tg + v1
    v5 = v3 * T
    q_4 = v5 * c4_i32
    q_5 = q_4 + v4
    q_6 = q_5 * c256_i32
    q_7 = (q + q_6)
    k_8 = (k + q_6)
    v_9 = (v + q_6)
    o_10 = (o + q_6)
    h_11 = i_tg_3 * c4_i32
    h_12 = h_11 + v4
    h_13 = h_12.to(tl.int64)
    h_14 = h_13 * h_0
    h_15 = (h + h_14)
    p_q = v1 * c64_i32
    p_q_16 = T.to(tl.int64)
    p_h = v0 * c64_i32
    b_o_50 = zWide
    for i_k in tl.range(c0_i32, c4_i32, c1_i32):
        p_q_51 = i_k * c64_i32
        p_q_52 = tl.make_block_ptr(base=q_7, shape=(p_q_16, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_q, p_q_51), block_shape=(64, 64), order=(1, 0))
        p_h_53 = tl.make_block_ptr(base=h_15, shape=(c256_i64, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_q_51, p_h), block_shape=(64, 128), order=(1, 0))
        b_q = tl.load(p_q_52, boundary_check=(0, 1), padding_option='zero')
        b_h = tl.load(p_h_53, boundary_check=(0, 1), padding_option='zero')
        b_o_54 = tl.dot(b_q, b_h, acc=b_o_50, input_precision="ieee", out_dtype=tl.float32)
        b_o_50 = b_o_54
    b_o = b_o_50
    o_t = v1 * c64_i32
    o_t_17 = tl.arange(0, 64)
    o_t_18 = tl.broadcast_to(o_t, (64,))
    o_t_19 = o_t_18 + o_t_17
    m_t = tl.broadcast_to(T, (64,))
    m_t_20 = o_t_19 < m_t
    g_21 = (g + q_5)
    p_g_22 = T.to(tl.int64)
    p_g_23 = tl.make_block_ptr(base=g_21, shape=(p_g_22,), strides=(p_g,), offsets=(o_t,), block_shape=(64,), order=(0,))
    b_g = tl.load(p_g_23, boundary_check=(0,), padding_option='zero')
    m_A = tl.expand_dims(o_t_19, 1)
    m_A_24 = tl.expand_dims(o_t_19, 0)
    m_A_25 = tl.broadcast_to(m_A, (64, 64))
    m_A_26 = tl.broadcast_to(m_A_24, (64, 64))
    m_A_27 = m_A_25 >= m_A_26
    m_A_28 = tl.expand_dims(m_t_20, 1)
    m_A_29 = tl.expand_dims(m_t_20, 0)
    m_A_30 = tl.broadcast_to(m_A_28, (64, 64))
    m_A_31 = tl.broadcast_to(m_A_29, (64, 64))
    m_A_32 = m_A_30 & m_A_31
    m_A_33 = m_A_27 & m_A_32
    b_m = tl.expand_dims(b_g, 1)
    b_m_34 = tl.expand_dims(b_g, 0)
    b_m_35 = tl.broadcast_to(b_m, (64, 64))
    b_m_36 = tl.broadcast_to(b_m_34, (64, 64))
    b_m_37 = b_m_35 - b_m_36
    b_m_38 = tl.exp2(b_m_37)
    b_m_39 = tl.where(m_A_33, b_m_38, cst)
    b_o_40 = tl.exp2(b_g)
    b_o_41 = tl.expand_dims(b_o_40, 1)
    b_o_42 = tl.broadcast_to(b_o_41, (64, 128))
    b_o_43 = b_o * b_o_42
    b_A_50 = cst
    for i_k__r1 in tl.range(c0_i32, c4_i32, c1_i32):
        p_q_51__r1 = i_k__r1 * c64_i32
        p_q_52__r1 = tl.make_block_ptr(base=q_7, shape=(p_g_22, c256_i64), strides=(c1024_i64, c1_i64), offsets=(o_t, p_q_51__r1), block_shape=(64, 64), order=(1, 0))
        p_k = tl.make_block_ptr(base=k_8, shape=(c256_i64, p_g_22), strides=(c1_i64, c1024_i64), offsets=(p_q_51__r1, o_t), block_shape=(64, 64), order=(0, 1))
        b_q__r1 = tl.load(p_q_52__r1, boundary_check=(0, 1), padding_option='zero')
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option='zero')
        b_A_53 = tl.dot(b_q__r1, b_k, acc=b_A_50, input_precision="ieee", out_dtype=tl.float32)
        b_A_50 = b_A_53
    b_A = b_A_50
    b_A_44 = b_A * b_m_39
    p_v = v0 * c64_i32
    p_v_45 = tl.make_block_ptr(base=v_9, shape=(p_g_22, c256_i64), strides=(c1024_i64, c1_i64), offsets=(o_t, p_v), block_shape=(64, 128), order=(1, 0))
    b_v = tl.load(p_v_45, boundary_check=(0, 1), padding_option='zero')
    b_o_46 = b_A_44.to(tl.float16)
    b_o_47 = tl.dot(b_o_46, b_v, acc=b_o_43, input_precision="ieee", out_dtype=tl.float32)
    b_o_48 = tl.broadcast_to(scale, (64, 128))
    b_o_49 = b_o_47 * b_o_48
    p_o = tl.make_block_ptr(base=o_10, shape=(p_g_22, c256_i64), strides=(c1024_i64, c1_i64), offsets=(o_t, p_v), block_shape=(64, 128), order=(1, 0))
    v6 = b_o_49.to(tl.float16)
    tl.store(p_o, v6, boundary_check=(0, 1))
    return
