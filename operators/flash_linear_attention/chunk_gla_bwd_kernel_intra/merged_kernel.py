"""Reconstructed from merged.ttir for fl083.

Specialized to spec.json and physical grid (4, 2, 28).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 9c21171c29defd248533231c1371550755d4b0a429cecda7c467817604565dc1
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_gla_bwd_kernel_intra(
    q,
    k,
    g,
    dA,
    dq,
    dk,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    c15_i32 = tl.full((), 15, tl.int32)
    cst = tl.full((256,), 0.000000e+00, tl.float16)
    cst_0 = tl.full((16,), 0.000000e+00, tl.float32)
    cst_1 = tl.full((256,), 0.000000e+00, tl.float32)
    c1024_i32 = tl.full((), 1024, tl.int32)
    cst_2 = tl.full((256,), 1024, tl.int32)
    cst_3 = tl.full((16,), 64, tl.int32)
    cst_4 = tl.full((16,), 4, tl.int32)
    cst_5 = tl.full((16, 256), 0.000000e+00, tl.float32)
    c64_i64 = tl.full((), 64, tl.int64)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    cst_6 = tl.full((256,), 256, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    c16_i32 = tl.full((), 16, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    v0 = tl.program_id(0)
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    mergedk = v0 // c4_i32
    factork = tl.full((), 4, tl.int32)
    v5 = mergedk * factork
    v6 = v0 % c4_i32
    v7 = v3 * T
    v8 = v7 + T
    T_7 = v8 - v7
    v9 = v1 * c64_i32
    v10 = v6 * c16_i32
    v11 = v9 + v10
    v12 = v11 >= T_7
    if v12:
        return
    else:
        o_k = v5 * c64_i32
        o_k_8 = tl.arange(0, 256)
        o_k_9 = tl.broadcast_to(o_k, (256,))
        o_k_10 = o_k_9 + o_k_8
        m_k = o_k_10 < cst_6
        p_g = v7 * c4_i32
        p_g_11 = p_g + v4
        p_g_12 = p_g_11 * c256_i32
        p_g_13 = (g + p_g_12)
        p_g_14 = T_7.to(tl.int64)
        p_g_15 = tl.make_block_ptr(base=p_g_13, shape=(p_g_14, c256_i64), strides=(c1024_i64, c1_i64), offsets=(v11, o_k), block_shape=(16, 256), order=(1, 0))
        b_g = tl.load(p_g_15, boundary_check=(0, 1), padding_option='zero')
        v13 = v6 > c0_i32
        if v13:
            p_gn = v7 + v9
            p_gn_56 = p_gn + v10
            p_gn_57 = p_gn_56 * c1024_i32
            p_gn_58 = (g + p_gn_57)
            p_gn_59 = v4 * c256_i32
            p_gn_60 = (p_gn_58 + p_gn_59)
            p_gn_61 = tl.broadcast_to(p_gn_60, (256,))
            p_gn_62 = (p_gn_61 + o_k_10)
            b_gn = tl.load(p_gn_62, mask=m_k, other=cst_1)
            p_k = (k + p_g_12)
            p_dA = p_g_11 * c64_i32
            p_dA_63 = (dA + p_dA)
            b_kg = tl.expand_dims(b_gn, 0)
            b_kg_64 = tl.broadcast_to(b_kg, (16, 256))
            b_dq_70 = cst_5
            for i_j in tl.range(c0_i32, v6, c1_i32):
                p_k_71 = i_j * c16_i32
                p_k_72 = v9 + p_k_71
                p_k_73 = tl.make_block_ptr(base=p_k, shape=(p_g_14, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_k_72, o_k), block_shape=(16, 256), order=(1, 0))
                p_gk = tl.make_block_ptr(base=p_g_13, shape=(p_g_14, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_k_72, o_k), block_shape=(16, 256), order=(1, 0))
                p_dA_74 = tl.make_block_ptr(base=p_dA_63, shape=(p_g_14, c64_i64), strides=(c256_i64, c1_i64), offsets=(v11, p_k_71), block_shape=(16, 16), order=(1, 0))
                b_k = tl.load(p_k_73, boundary_check=(0, 1), padding_option='zero')
                b_gk = tl.load(p_gk, boundary_check=(0, 1), padding_option='zero')
                b_kg_75 = b_kg_64 - b_gk
                b_kg_76 = tl.exp2(b_kg_75)
                b_kg_77 = b_k.to(tl.float32)
                b_kg_78 = b_kg_77 * b_kg_76
                b_dA_79 = tl.load(p_dA_74, boundary_check=(0, 1), padding_option='zero')
                b_dq_80 = tl.dot(b_dA_79, b_kg_78, acc=b_dq_70, input_precision="ieee", out_dtype=tl.float32)
                b_dq_70 = b_dq_80
            b_dq = b_dq_70
            b_dq_65 = tl.expand_dims(b_gn, 0)
            b_dq_66 = tl.broadcast_to(b_dq_65, (16, 256))
            b_dq_67 = b_g - b_dq_66
            b_dq_68 = tl.exp2(b_dq_67)
            b_dq_69 = b_dq * b_dq_68
            v14 = b_dq_69
        else:
            v14 = cst_5
        o_i = tl.arange(0, 16)
        m_dA = tl.broadcast_to(v11, (16,))
        m_dA_16 = m_dA + o_i
        m_dA_17 = tl.broadcast_to(T_7, (16,))
        m_dA_18 = m_dA_16 < m_dA_17
        o_dA = v7 * c256_i32
        o_dA_19 = m_dA_16 * cst_4
        o_dA_20 = o_dA_19 * cst_3
        o_dA_21 = tl.broadcast_to(o_dA, (16,))
        o_dA_22 = o_dA_21 + o_dA_20
        o_dA_23 = v4 * c64_i32
        o_dA_24 = tl.broadcast_to(o_dA_23, (16,))
        o_dA_25 = o_dA_22 + o_dA_24
        o_dA_26 = tl.broadcast_to(v10, (16,))
        o_dA_27 = o_dA_25 + o_dA_26
        p_kj = v7 + v9
        p_kj_28 = p_kj + v10
        p_kj_29 = p_kj_28 * c1024_i32
        p_kj_30 = (k + p_kj_29)
        p_kj_31 = v4 * c256_i32
        p_kj_32 = (p_kj_30 + p_kj_31)
        p_kj_33 = tl.broadcast_to(p_kj_32, (256,))
        p_kj_34 = (p_kj_33 + o_k_10)
        p_gkj = (g + p_kj_29)
        p_gkj_35 = (p_gkj + p_kj_31)
        p_gkj_36 = tl.broadcast_to(p_gkj_35, (256,))
        p_gkj_37 = (p_gkj_36 + o_k_10)
        p_dq = (dq + p_g_12)
        p_dq_38 = tl.make_block_ptr(base=p_dq, shape=(p_g_14, c256_i64), strides=(c1024_i64, c1_i64), offsets=(v11, o_k), block_shape=(16, 256), order=(1, 0))
        v15 = T_7 - v9
        v16 = v15 - v10
        v17 = tl.minimum(v16, c16_i32)
        b_dA = tl.broadcast_to(dA, (16,))
        b_dA_39 = (b_dA + o_dA_27)
        m_i = tl.expand_dims(o_i, 1)
        b_dq__r1, p_kj_56, p_gkj_57 = v14, p_kj_34, p_gkj_37
        for j in tl.range(c0_i32, v17, c1_i32):
            b_dA_58 = tl.broadcast_to(j, (16,))
            b_dA_59 = (b_dA_39 + b_dA_58)
            b_dA_60 = tl.load(b_dA_59, mask=m_dA_18, other=cst_0)
            b_kj = tl.load(p_kj_56, mask=m_k, other=cst)
            b_kj_61 = b_kj.to(tl.float32)
            b_gkj = tl.load(p_gkj_57, mask=m_k, other=cst_1)
            m_i_62 = tl.broadcast_to(j, (16, 1))
            m_i_63 = m_i >= m_i_62
            b_dq_64 = tl.expand_dims(b_dA_60, 1)
            b_dq_65__r1 = tl.expand_dims(b_kj_61, 0)
            b_dq_66__r1 = tl.broadcast_to(b_dq_64, (16, 256))
            b_dq_67__r1 = tl.broadcast_to(b_dq_65__r1, (16, 256))
            b_dq_68__r1 = b_dq_66__r1 * b_dq_67__r1
            b_dq_69__r1 = tl.expand_dims(b_gkj, 0)
            b_dq_70__r1 = tl.broadcast_to(b_dq_69__r1, (16, 256))
            b_dq_71 = b_g - b_dq_70__r1
            b_dq_72 = tl.exp2(b_dq_71)
            b_dq_73 = b_dq_68__r1 * b_dq_72
            b_dq_74 = tl.broadcast_to(m_i_63, (16, 256))
            b_dq_75 = tl.where(b_dq_74, b_dq_73, cst_5)
            b_dq_76 = b_dq__r1 + b_dq_75
            p_kj_77 = (p_kj_56 + cst_2)
            p_gkj_78 = (p_gkj_57 + cst_2)
            b_dq__r1, p_kj_56, p_gkj_57 = b_dq_76, p_kj_77, p_gkj_78
        p_gkj_40_result0, p_gkj_40_result1, p_gkj_40_result2 = b_dq__r1, p_kj_56, p_gkj_57
        tl.store(p_dq_38, p_gkj_40_result0, boundary_check=(0, 1))
        tl.debug_barrier()
        NC_ = v15 + c15_i32
        NC_41 = NC_ // c16_i32
        NC_42 = tl.minimum(NC_41, c4_i32)
        v18 = NC_42 - c1_i32
        v19 = v6 < v18
        if v19:
            p_gn__r1 = v11 + c16_i32
            p_gn_56__r1 = tl.minimum(p_gn__r1, T_7)
            p_gn_57__r1 = v7 + p_gn_56__r1
            p_gn_58__r1 = p_gn_57__r1 - c1_i32
            p_gn_59__r1 = p_gn_58__r1 * c1024_i32
            p_gn_60__r1 = (g + p_gn_59__r1)
            p_gn_61__r1 = (p_gn_60__r1 + p_kj_31)
            p_gn_62__r1 = tl.broadcast_to(p_gn_61__r1, (256,))
            p_gn_63 = (p_gn_62__r1 + o_k_10)
            b_gn__r1 = tl.load(p_gn_63, mask=m_k, other=cst_1)
            v21 = v6 + c1_i32
            p_q = (q + p_g_12)
            p_dA__r1 = p_g_11 * c64_i32
            p_dA_64 = (dA + p_dA__r1)
            b_qg = tl.expand_dims(b_gn__r1, 0)
            b_qg_65 = tl.broadcast_to(b_qg, (16, 256))
            b_dk_71 = cst_5
            for i_j__r1 in tl.range(v21, NC_42, c1_i32):
                p_q_72 = i_j__r1 * c16_i32
                p_q_73 = v9 + p_q_72
                p_q_74 = tl.make_block_ptr(base=p_q, shape=(p_g_14, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_q_73, o_k), block_shape=(16, 256), order=(1, 0))
                p_gq = tl.make_block_ptr(base=p_g_13, shape=(p_g_14, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_q_73, o_k), block_shape=(16, 256), order=(1, 0))
                p_dA_75 = tl.make_block_ptr(base=p_dA_64, shape=(c64_i64, p_g_14), strides=(c1_i64, c256_i64), offsets=(v10, p_q_73), block_shape=(16, 16), order=(0, 1))
                o_j = tl.broadcast_to(p_q_73, (16,))
                o_j_76 = o_j + o_i
                m_j = o_j_76 < m_dA_17
                b_q = tl.load(p_q_74, boundary_check=(0, 1), padding_option='zero')
                b_gq = tl.load(p_gq, boundary_check=(0, 1), padding_option='zero')
                b_qg_77 = tl.expand_dims(m_j, 1)
                b_qg_78 = b_gq - b_qg_65
                b_qg_79 = tl.exp2(b_qg_78)
                b_qg_80 = tl.broadcast_to(b_qg_77, (16, 256))
                b_qg_81 = tl.where(b_qg_80, b_qg_79, cst_5)
                b_qg_82 = b_q.to(tl.float32)
                b_qg_83 = b_qg_82 * b_qg_81
                b_dA_84 = tl.load(p_dA_75, boundary_check=(0, 1), padding_option='zero')
                b_dk_85 = tl.dot(b_dA_84, b_qg_83, acc=b_dk_71, input_precision="ieee", out_dtype=tl.float32)
                b_dk_71 = b_dk_85
            b_dk = b_dk_71
            b_dk_66 = tl.expand_dims(b_gn__r1, 0)
            b_dk_67 = tl.broadcast_to(b_dk_66, (16, 256))
            b_dk_68 = b_dk_67 - b_g
            b_dk_69 = tl.exp2(b_dk_68)
            b_dk_70 = b_dk * b_dk_69
            v20 = b_dk_70
        else:
            v20 = cst_5
        o_dA_43 = v11 * c256_i32
        o_dA_44 = o_dA + o_dA_43
        o_dA_45 = o_dA_44 + o_dA_23
        o_dA_46 = o_dA_45 + v10
        o_dA_47 = tl.broadcast_to(o_dA_46, (16,))
        o_dA_48 = o_dA_47 + o_i
        p_qj = (q + p_kj_29)
        p_qj_49 = (p_qj + p_kj_31)
        p_qj_50 = tl.broadcast_to(p_qj_49, (256,))
        p_qj_51 = (p_qj_50 + o_k_10)
        p_dk = (dk + p_g_12)
        p_dk_52 = tl.make_block_ptr(base=p_dk, shape=(p_g_14, c256_i64), strides=(c1024_i64, c1_i64), offsets=(v11, o_k), block_shape=(16, 256), order=(1, 0))
        b_dA_53 = tl.broadcast_to(dA, (16,))
        b_dA_54 = (b_dA_53 + o_dA_48)
        m_i_55 = tl.expand_dims(o_i, 1)
        b_dk__r1, p_qj_56, p_gqj_57 = v20, p_qj_51, p_gkj_37
        for j__r1 in tl.range(c0_i32, v17, c1_i32):
            b_dA_58__r1 = j__r1 * c256_i32
            b_dA_59__r1 = tl.broadcast_to(b_dA_58__r1, (16,))
            b_dA_60__r1 = (b_dA_54 + b_dA_59__r1)
            b_dA_61 = tl.load(b_dA_60__r1)
            b_qj = tl.load(p_qj_56, mask=m_k, other=cst)
            b_qj_62 = b_qj.to(tl.float32)
            b_gqj = tl.load(p_gqj_57, mask=m_k, other=cst_1)
            m_i_63__r1 = tl.broadcast_to(j__r1, (16, 1))
            m_i_64 = m_i_55 <= m_i_63__r1
            b_dk_65 = tl.expand_dims(b_dA_61, 1)
            b_dk_66__r1 = tl.expand_dims(b_qj_62, 0)
            b_dk_67__r1 = tl.broadcast_to(b_dk_65, (16, 256))
            b_dk_68__r1 = tl.broadcast_to(b_dk_66__r1, (16, 256))
            b_dk_69__r1 = b_dk_67__r1 * b_dk_68__r1
            b_dk_70__r1 = tl.expand_dims(b_gqj, 0)
            b_dk_71__r1 = tl.broadcast_to(b_dk_70__r1, (16, 256))
            b_dk_72 = b_dk_71__r1 - b_g
            b_dk_73 = tl.exp2(b_dk_72)
            b_dk_74 = b_dk_69__r1 * b_dk_73
            b_dk_75 = tl.broadcast_to(m_i_64, (16, 256))
            b_dk_76 = tl.where(b_dk_75, b_dk_74, cst_5)
            b_dk_77 = b_dk__r1 + b_dk_76
            p_qj_78 = (p_qj_56 + cst_2)
            p_gqj_79 = (p_gqj_57 + cst_2)
            b_dk__r1, p_qj_56, p_gqj_57 = b_dk_77, p_qj_78, p_gqj_79
        p_gqj_result0, p_gqj_result1, p_gqj_result2 = b_dk__r1, p_qj_56, p_gqj_57
        tl.store(p_dk_52, p_gqj_result0, boundary_check=(0, 1))
        return
