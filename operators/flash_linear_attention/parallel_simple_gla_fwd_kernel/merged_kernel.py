"""Reconstructed from merged.ttir for fl147.

Specialized to spec.json and physical grid (2, 1, 28).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 136d2bbcfb24a00d3e0ad602fac52cf55ce3629928202ce46b06d24b559f5641
"""
import triton
import triton.language as tl


@triton.jit
def parallel_simple_gla_fwd_kernel(
    q,
    k,
    v,
    g,
    o,
    attn,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NV: tl.constexpr,
    OUTPUT_ATTENTIONS: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_G: tl.constexpr,
):
    c_neg33_i32 = tl.full((), -33, tl.int32)
    c_neg32_i32 = tl.full((), -32, tl.int32)
    cst = tl.full((32,), 0.000000e+00, tl.float32)
    cst_0 = tl.full((128, 192), 0.000000e+00, tl.float32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst_1 = tl.full((32,), 4, tl.int32)
    cst_2 = tl.full((128, 32), 0.000000e+00, tl.float32)
    cst_3 = tl.full((), 0.000000e+00, tl.float32)
    c1536_i64 = tl.full((), 1536, tl.int64)
    c384_i64 = tl.full((), 384, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    b_gq = tl.full((128,), float("-inf"), tl.float32)
    b_gq_4 = tl.full((128,), 4, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c128_i64 = tl.full((), 128, tl.int64)
    c32_i64 = tl.full((), 32, tl.int64)
    c128_i32 = tl.full((), 128, tl.int32)
    c384_i32 = tl.full((), 384, tl.int32)
    c32_i32 = tl.full((), 32, tl.int32)
    c7_i32 = tl.full((), 7, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    c6_i32 = tl.full((), 6, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 3, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v0 // c6_i32
    v4 = v0 % c6_i32
    v5 = v2 // c4_i32
    v6 = v2 % c4_i32
    all = T * c7_i32
    v7 = v5 * T
    q_5 = v7 * c4_i32
    q_6 = q_5 + v6
    q_7 = q_6 * c32_i32
    q_8 = (q + q_7)
    k_9 = (k + q_7)
    v_10 = q_6 * c384_i32
    v_11 = (v + v_10)
    o_12 = v3 * all
    o_13 = o_12 + v7
    o_14 = o_13 * c4_i32
    o_15 = o_14 + v6
    o_16 = o_15 * c384_i32
    o_17 = (o + o_16)
    g_18 = (g + q_6)
    p_q = v1 * c128_i32
    p_q_19 = v3 * c32_i32
    p_q_20 = T.to(tl.int64)
    p_q_21 = tl.make_block_ptr(base=q_8, shape=(p_q_20, c32_i64), strides=(c128_i64, c1_i64), offsets=(p_q, p_q_19), block_shape=(128, 32), order=(1, 0))
    b_q = tl.load(p_q_21, boundary_check=(0, 1), padding_option='zero')
    b_q_22 = b_q.to(tl.float32)
    b_q_23 = tl.broadcast_to(scale, (128, 32))
    b_q_24 = b_q_22 * b_q_23
    b_q_25 = b_q_24.to(tl.float16)
    o_q = tl.arange(0, 128)
    o_q_26 = tl.broadcast_to(p_q, (128,))
    o_q_27 = o_q_26 + o_q
    m_q = tl.broadcast_to(T, (128,))
    m_q_28 = o_q_27 < m_q
    b_gq_29 = o_q_27 * b_gq_4
    b_gq_30 = tl.broadcast_to(g_18, (128,))
    b_gq_31 = (b_gq_30 + b_gq_29)
    b_gq_32 = tl.load(b_gq_31, mask=m_q_28, other=b_gq)
    v8 = v1 + c1_i32
    v9 = v8 * c128_i32
    v10 = tl.minimum(v9, T)
    p_v = v4 * c64_i32
    o_k = tl.arange(0, 32)
    m_k = tl.broadcast_to(T, (32,))
    m_s = tl.expand_dims(o_q_27, 1)
    m_s_33 = tl.broadcast_to(m_s, (128, 32))
    m_s_34 = tl.expand_dims(m_q_28, 1)
    m_s_35 = tl.broadcast_to(m_s_34, (128, 32))
    b_gk = tl.broadcast_to(g_18, (32,))
    b_s = tl.expand_dims(b_gq_32, 1)
    b_s_36 = tl.broadcast_to(b_s, (128, 32))
    b_o_44 = cst_0
    for i_s in tl.range(p_q, v10, c32_i32):
        p_k = tl.make_block_ptr(base=k_9, shape=(c32_i64, p_q_20), strides=(c1_i64, c128_i64), offsets=(p_q_19, i_s), block_shape=(32, 32), order=(0, 1))
        p_v_45 = tl.make_block_ptr(base=v_11, shape=(p_q_20, c384_i64), strides=(c1536_i64, c1_i64), offsets=(i_s, p_v), block_shape=(32, 192), order=(1, 0))
        o_k_46 = tl.broadcast_to(i_s, (32,))
        o_k_47 = o_k_46 + o_k
        m_k_48 = o_k_47 < m_k
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option='zero')
        b_v = tl.load(p_v_45, boundary_check=(0, 1), padding_option='zero')
        m_s_49 = tl.expand_dims(o_k_47, 0)
        m_s_50 = tl.broadcast_to(m_s_49, (128, 32))
        m_s_51 = m_s_33 >= m_s_50
        m_s_52 = tl.expand_dims(m_k_48, 0)
        m_s_53 = tl.broadcast_to(m_s_52, (128, 32))
        m_s_54 = m_s_35 & m_s_53
        m_s_55 = m_s_51 & m_s_54
        b_s_56 = tl.dot(b_q_25, b_k, acc=cst_2, input_precision="ieee", out_dtype=tl.float32)
        b_gk_57 = o_k_47 * cst_1
        b_gk_58 = (b_gk + b_gk_57)
        b_gk_59 = tl.load(b_gk_58, mask=m_k_48, other=cst)
        b_s_60 = tl.expand_dims(b_gk_59, 0)
        b_s_61 = tl.broadcast_to(b_s_60, (128, 32))
        b_s_62 = b_s_36 - b_s_61
        b_s_63 = tl.exp2(b_s_62)
        b_s_64 = b_s_56 * b_s_63
        b_s_65 = tl.where(m_s_55, b_s_64, cst_2)
        v13 = i_s >= c0_i32
        if v13:
            b_o_66 = b_s_65.to(tl.float16)
            b_o_67 = tl.dot(b_o_66, b_v, acc=b_o_44, input_precision="ieee", out_dtype=tl.float32)
            v14 = b_o_67
        else:
            v14 = b_o_44
        b_o_44 = v14
    b_o = b_o_44
    v11 = p_q - c32_i32
    p_v_37 = v4 * c64_i32
    o_k_38 = tl.arange(0, 32)
    m_k_39 = tl.broadcast_to(T, (32,))
    m_s_40 = tl.expand_dims(m_q_28, 1)
    m_s_41 = tl.broadcast_to(m_s_40, (128, 32))
    b_g = tl.broadcast_to(g_18, (32,))
    b_o_44__r1, b_gq_45 = b_o, b_gq_32
    for arg7 in tl.range(c_neg32_i32, v11, c32_i32):
        p_k__r1 = v11 - arg7
        i_s__r1 = p_k__r1 + c_neg32_i32
        p_k_46 = tl.make_block_ptr(base=k_9, shape=(c32_i64, p_q_20), strides=(c1_i64, c128_i64), offsets=(p_q_19, i_s__r1), block_shape=(32, 32), order=(0, 1))
        p_v_47 = tl.make_block_ptr(base=v_11, shape=(p_q_20, c384_i64), strides=(c1536_i64, c1_i64), offsets=(i_s__r1, p_v_37), block_shape=(32, 192), order=(1, 0))
        o_k_48 = tl.broadcast_to(i_s__r1, (32,))
        o_k_49 = o_k_48 + o_k_38
        m_k_50 = o_k_49 < m_k_39
        b_k__r1 = tl.load(p_k_46, boundary_check=(0, 1), padding_option='zero')
        b_v__r1 = tl.load(p_v_47, boundary_check=(0, 1), padding_option='zero')
        m_s_51__r1 = tl.expand_dims(m_k_50, 0)
        m_s_52__r1 = tl.broadcast_to(m_s_51__r1, (128, 32))
        m_s_53__r1 = m_s_41 & m_s_52__r1
        b_s_54 = tl.dot(b_q_25, b_k__r1, acc=cst_2, input_precision="ieee", out_dtype=tl.float32)
        b_g_55 = o_k_49 * cst_1
        b_g_56 = (b_g + b_g_55)
        b_g_57 = tl.load(b_g_56, mask=m_k_50, other=cst)
        b_gn = tl.minimum(p_k__r1, T)
        b_gn_58 = b_gn - c1_i32
        b_gn_59 = b_gn_58 * c4_i32
        b_gn_60 = (g_18 + b_gn_59)
        b_gn_61 = tl.load(b_gn_60)
        b_gp = i_s__r1 % c128_i32
        b_gp_62 = b_gp > c0_i32
        if b_gp_62:
            b_gp_77 = p_k__r1 + c_neg33_i32
            b_gp_78 = b_gp_77 * c4_i32
            b_gp_79 = (g_18 + b_gp_78)
            b_gp_80 = tl.load(b_gp_79)
            b_gp_63 = b_gp_80
        else:
            b_gp_63 = cst_3
        b_s_64__r1 = tl.expand_dims(b_gq_45, 1)
        b_s_65__r1 = tl.broadcast_to(b_gn_61, (32,))
        b_s_66 = b_s_65__r1 - b_g_57
        b_s_67 = tl.expand_dims(b_s_66, 0)
        b_s_68 = tl.broadcast_to(b_s_64__r1, (128, 32))
        b_s_69 = tl.broadcast_to(b_s_67, (128, 32))
        b_s_70 = b_s_68 + b_s_69
        b_s_71 = tl.exp2(b_s_70)
        b_s_72 = b_s_54 * b_s_71
        b_gq_73 = b_gn_61 - b_gp_63
        b_gq_74 = tl.broadcast_to(b_gq_73, (128,))
        b_gq_75 = b_gq_45 + b_gq_74
        b_s_76 = tl.where(m_s_53__r1, b_s_72, cst_2)
        v13__r1 = i_s__r1 >= c0_i32
        if v13__r1:
            b_o_77 = b_s_76.to(tl.float16)
            b_o_78 = tl.dot(b_o_77, b_v__r1, acc=b_o_44__r1, input_precision="ieee", out_dtype=tl.float32)
            v14__r1 = b_o_78
        else:
            v14__r1 = b_o_44__r1
        b_o_44__r1, b_gq_45 = v14__r1, b_gq_75
    b_gq_42_result0, b_gq_42_result1 = b_o_44__r1, b_gq_45
    p_o = v4 * c64_i32
    p_o_43 = tl.make_block_ptr(base=o_17, shape=(p_q_20, c384_i64), strides=(c1536_i64, c1_i64), offsets=(p_q, p_o), block_shape=(128, 192), order=(1, 0))
    v12 = b_gq_42_result0.to(tl.float16)
    tl.store(p_o_43, v12, boundary_check=(0, 1))
    return
