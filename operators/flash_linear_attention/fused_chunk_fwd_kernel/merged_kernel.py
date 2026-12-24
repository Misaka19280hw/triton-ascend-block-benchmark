"""Reconstructed from merged.ttir for fl029.

Specialized to spec.json and physical grid (2, 1, 28).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 b58fb5aef42c3996f38a96647a6a73bc4ea03c0bfcf450e56a72a261f0ef1d90
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def fused_chunk_fwd_kernel(
    q,
    k,
    v,
    g,
    g_gamma,
    o,
    h0,
    ht,
    cu_seqlens,
    scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    NT = tl.full((), 63, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst = tl.full((32, 128), 0.000000e+00, tl.float32)
    cst_0 = tl.full((64,), 0.000000e+00, tl.float32)
    cst_1 = tl.full((64,), 4, tl.int32)
    cst_2 = tl.full((64, 64), 0.000000e+00, tl.float32)
    zWide = tl.full((64, 128), 0.000000e+00, tl.float32)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c1_i64 = tl.full((), 1, tl.int64)
    c128_i64 = tl.full((), 128, tl.int64)
    c32_i64 = tl.full((), 32, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c256_i64 = tl.full((), 256, tl.int64)
    c256_i32 = tl.full((), 256, tl.int32)
    c32_i32 = tl.full((), 32, tl.int32)
    c7_i32 = tl.full((), 7, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 2, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    all = T * c7_i32
    v5 = v3 * T
    NT_3 = T + NT
    NT_4 = NT_3 // c64_i32
    o_i = tl.arange(0, 64)
    m_s = tl.expand_dims(o_i, 1)
    m_s_5 = tl.expand_dims(o_i, 0)
    m_s_6 = tl.broadcast_to(m_s, (64, 64))
    m_s_7 = tl.broadcast_to(m_s_5, (64, 64))
    m_s_8 = m_s_6 >= m_s_7
    q_9 = v5 * c4_i32
    q_10 = q_9 + v4
    q_11 = q_10 * c32_i32
    q_12 = (q + q_11)
    k_13 = (k + q_11)
    v_14 = q_10 * c256_i32
    v_15 = (v + v_14)
    o_16 = v1 * all
    o_17 = o_16 + v5
    o_18 = o_17.to(tl.int64)
    o_19 = o_18 * c1024_i64
    o_20 = (o + o_19)
    o_21 = v4 * c256_i32
    o_22 = (o_20 + o_21)
    p_q = v1 * c32_i32
    p_q_23 = T.to(tl.int64)
    p_v = v0 * c64_i32
    m_t = tl.broadcast_to(T, (64,))
    b_q = tl.broadcast_to(scale, (64, 32))
    p_g = tl.broadcast_to(v5, (64,))
    p_g_24 = tl.broadcast_to(g, (64,))
    p_g_25 = tl.broadcast_to(v4, (64,))
    b_h_26 = cst
    for i_t in tl.range(c0_i32, NT_4, c1_i32):
        p_q_27 = i_t * c64_i32
        p_q_28 = tl.make_block_ptr(base=q_12, shape=(p_q_23, c32_i64), strides=(c128_i64, c1_i64), offsets=(p_q_27, p_q), block_shape=(64, 32), order=(1, 0))
        p_k = tl.make_block_ptr(base=k_13, shape=(c32_i64, p_q_23), strides=(c1_i64, c128_i64), offsets=(p_q, p_q_27), block_shape=(32, 64), order=(0, 1))
        p_v_29 = tl.make_block_ptr(base=v_15, shape=(p_q_23, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_q_27, p_v), block_shape=(64, 128), order=(1, 0))
        p_o = tl.make_block_ptr(base=o_22, shape=(p_q_23, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_q_27, p_v), block_shape=(64, 128), order=(1, 0))
        o_t = tl.broadcast_to(p_q_27, (64,))
        o_t_30 = o_t + o_i
        m_t_31 = o_t_30 < m_t
        b_q_32 = tl.load(p_q_28, boundary_check=(0, 1), padding_option='zero')
        b_q_33 = b_q_32.to(tl.float32)
        b_q_34 = b_q_33 * b_q
        b_q_35 = b_q_34.to(tl.float16)
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option='zero')
        b_v = tl.load(p_v_29, boundary_check=(0, 1), padding_option='zero')
        last_idx = p_q_27 + c64_i32
        last_idx_36 = tl.minimum(last_idx, T)
        last_idx_37 = last_idx_36 - c1_i32
        b_s = tl.dot(b_q_35, b_k, acc=cst_2, input_precision="ieee", out_dtype=tl.float32)
        p_g_38 = p_g + o_t_30
        p_g_39 = p_g_38 * cst_1
        p_g_40 = (p_g_24 + p_g_39)
        p_g_41 = (p_g_40 + p_g_25)
        b_g = tl.load(p_g_41, mask=m_t_31, other=cst_0)
        b_g_last = v5 + last_idx_37
        b_g_last_42 = b_g_last * c4_i32
        b_g_last_43 = (g + b_g_last_42)
        b_g_last_44 = (b_g_last_43 + v4)
        b_g_last_45 = tl.load(b_g_last_44)
        b_gq = tl.exp2(b_g)
        b_gk = tl.broadcast_to(b_g_last_45, (64,))
        b_gk_46 = b_gk - b_g
        b_gk_47 = tl.exp2(b_gk_46)
        b_gn = tl.exp2(b_g_last_45)
        b_gs = tl.expand_dims(m_t_31, 0)
        b_gs_48 = tl.broadcast_to(b_gs, (64, 64))
        b_gs_49 = m_s_8 & b_gs_48
        b_gs_50 = tl.expand_dims(b_g, 1)
        b_gs_51 = tl.expand_dims(b_g, 0)
        b_gs_52 = tl.broadcast_to(b_gs_50, (64, 64))
        b_gs_53 = tl.broadcast_to(b_gs_51, (64, 64))
        b_gs_54 = b_gs_52 - b_gs_53
        b_gs_55 = tl.exp2(b_gs_54)
        b_gs_56 = tl.where(b_gs_49, b_gs_55, cst_2)
        b_s_57 = b_s * b_gs_56
        b_o = b_s_57.to(tl.float16)
        b_o_58 = b_h_26.to(tl.float16)
        b_o_59 = tl.dot(b_q_35, b_o_58, acc=zWide, input_precision="ieee", out_dtype=tl.float32)
        b_o_60 = tl.expand_dims(b_gq, 1)
        b_o_61 = tl.broadcast_to(b_o_60, (64, 128))
        b_o_62 = b_o_59 * b_o_61
        b_o_63 = tl.dot(b_o, b_v, acc=b_o_62, input_precision="ieee", out_dtype=tl.float32)
        b_v_64 = tl.expand_dims(b_gk_47, 1)
        b_v_65 = b_v.to(tl.float32)
        b_v_66 = tl.broadcast_to(b_v_64, (64, 128))
        b_v_67 = b_v_65 * b_v_66
        b_v_68 = b_v_67.to(tl.float16)
        b_h_69 = tl.broadcast_to(b_gn, (32, 128))
        b_h_70 = b_h_26 * b_h_69
        b_h_71 = tl.dot(b_k, b_v_68, acc=b_h_70, input_precision="ieee", out_dtype=tl.float32)
        v6 = b_o_63.to(tl.float16)
        tl.store(p_o, v6, boundary_check=(0, 1))
        b_h_26 = b_h_71
    b_h = b_h_26
    return
