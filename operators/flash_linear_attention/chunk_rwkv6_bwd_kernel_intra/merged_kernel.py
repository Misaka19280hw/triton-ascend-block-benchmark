"""Reconstructed from merged.ttir for fl143.

Specialized to spec.json and physical grid (1, 8, 28).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 2da3bb64b9cbbfc2f254969f5662f8a2472ec46c787c0c2d74fc5dcb5ccbb3f4
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_rwkv6_bwd_kernel_intra(
    q,
    k,
    gi,
    ge,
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
    cst_2 = tl.full((16, 256), float("-inf"), tl.float32)
    cst_3 = tl.full((256,), 1024, tl.int32)
    cst_4 = tl.full((16,), 64, tl.int32)
    cst_5 = tl.full((16,), 4, tl.int32)
    cst_6 = tl.full((16, 256), 0.000000e+00, tl.float32)
    c64_i64 = tl.full((), 64, tl.int64)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    cst_7 = tl.full((256,), 256, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    c16_i32 = tl.full((), 16, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedk = tl.program_id(0)
    factork = tl.full((), 4, tl.int32)
    v0 = mergedk * factork
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    v5 = v1 // c4_i32
    v6 = v1 % c4_i32
    v7 = v3 * T
    v8 = v7 + T
    T_8 = v8 - v7
    v9 = v5 * c64_i32
    v10 = v6 * c16_i32
    v11 = v9 + v10
    v12 = v11 >= T_8
    if v12:
        return
    else:
        o_k = v0 * c64_i32
        o_k_9 = tl.arange(0, 256)
        o_k_10 = tl.broadcast_to(o_k, (256,))
        o_k_11 = o_k_10 + o_k_9
        m_k = o_k_11 < cst_7
        p_ge = v7 * c4_i32
        p_ge_12 = p_ge + v4
        p_ge_13 = p_ge_12 * c256_i32
        p_ge_14 = (ge + p_ge_13)
        p_ge_15 = T_8.to(tl.int64)
        p_ge_16 = tl.make_block_ptr(base=p_ge_14, shape=(p_ge_15, c256_i64), strides=(c1024_i64, c1_i64), offsets=(v11, o_k), block_shape=(16, 256), order=(1, 0))
        b_ge = tl.load(p_ge_16, boundary_check=(0, 1), padding_option='zero')
        v13 = v6 > c0_i32
        if v13:
            p_gn = v7 + v9
            p_gn_62 = p_gn + v10
            p_gn_63 = p_gn_62 - c1_i32
            p_gn_64 = p_gn_63 * c1024_i32
            p_gn_65 = (gi + p_gn_64)
            p_gn_66 = v4 * c256_i32
            p_gn_67 = (p_gn_65 + p_gn_66)
            p_gn_68 = tl.broadcast_to(p_gn_67, (256,))
            p_gn_69 = (p_gn_68 + o_k_11)
            b_gn = tl.load(p_gn_69, mask=m_k, other=cst_1)
            p_k = (k + p_ge_13)
            p_gk_70 = (gi + p_ge_13)
            p_dA = p_ge_12 * c64_i32
            p_dA_71 = (dA + p_dA)
            b_kg = tl.expand_dims(b_gn, 0)
            b_kg_72 = tl.broadcast_to(b_kg, (16, 256))
            b_dq_78 = cst_6
            for i_j in tl.range(c0_i32, v6, c1_i32):
                p_k_79 = i_j * c16_i32
                p_k_80 = v9 + p_k_79
                p_k_81 = tl.make_block_ptr(base=p_k, shape=(p_ge_15, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_k_80, o_k), block_shape=(16, 256), order=(1, 0))
                p_gk_82 = tl.make_block_ptr(base=p_gk_70, shape=(p_ge_15, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_k_80, o_k), block_shape=(16, 256), order=(1, 0))
                p_dA_83 = tl.make_block_ptr(base=p_dA_71, shape=(p_ge_15, c64_i64), strides=(c256_i64, c1_i64), offsets=(v11, p_k_79), block_shape=(16, 16), order=(1, 0))
                b_k = tl.load(p_k_81, boundary_check=(0, 1), padding_option='zero')
                b_gk_84 = tl.load(p_gk_82, boundary_check=(0, 1), padding_option='zero')
                b_kg_85 = b_kg_72 - b_gk_84
                b_kg_86 = tl.exp2(b_kg_85)
                b_kg_87 = b_k.to(tl.float32)
                b_kg_88 = b_kg_87 * b_kg_86
                b_dA_89 = tl.load(p_dA_83, boundary_check=(0, 1), padding_option='zero')
                b_dq_90 = tl.dot(b_dA_89, b_kg_88, acc=b_dq_78, input_precision="ieee", out_dtype=tl.float32)
                b_dq_78 = b_dq_90
            b_dq = b_dq_78
            b_dq_73 = tl.expand_dims(b_gn, 0)
            b_dq_74 = tl.broadcast_to(b_dq_73, (16, 256))
            b_dq_75 = b_ge - b_dq_74
            b_dq_76 = tl.exp2(b_dq_75)
            b_dq_77 = b_dq * b_dq_76
            v14 = b_dq_77
        else:
            v14 = cst_6
        o_i = tl.arange(0, 16)
        m_dA = tl.broadcast_to(v11, (16,))
        m_dA_17 = m_dA + o_i
        m_dA_18 = tl.broadcast_to(T_8, (16,))
        m_dA_19 = m_dA_17 < m_dA_18
        o_dA = v7 * c256_i32
        o_dA_20 = m_dA_17 * cst_5
        o_dA_21 = o_dA_20 * cst_4
        o_dA_22 = tl.broadcast_to(o_dA, (16,))
        o_dA_23 = o_dA_22 + o_dA_21
        o_dA_24 = v4 * c64_i32
        o_dA_25 = tl.broadcast_to(o_dA_24, (16,))
        o_dA_26 = o_dA_23 + o_dA_25
        o_dA_27 = tl.broadcast_to(v10, (16,))
        o_dA_28 = o_dA_26 + o_dA_27
        p_kj = v7 + v9
        p_kj_29 = p_kj + v10
        p_kj_30 = p_kj_29 * c1024_i32
        p_kj_31 = (k + p_kj_30)
        p_kj_32 = v4 * c256_i32
        p_kj_33 = (p_kj_31 + p_kj_32)
        p_kj_34 = tl.broadcast_to(p_kj_33, (256,))
        p_kj_35 = (p_kj_34 + o_k_11)
        p_gkj = (gi + p_kj_30)
        p_gkj_36 = (p_gkj + p_kj_32)
        p_gkj_37 = tl.broadcast_to(p_gkj_36, (256,))
        p_gkj_38 = (p_gkj_37 + o_k_11)
        p_dq = (dq + p_ge_13)
        p_dq_39 = tl.make_block_ptr(base=p_dq, shape=(p_ge_15, c256_i64), strides=(c1024_i64, c1_i64), offsets=(v11, o_k), block_shape=(16, 256), order=(1, 0))
        v15 = T_8 - v9
        v16 = v15 - v10
        v17 = tl.minimum(v16, c16_i32)
        b_dA = tl.broadcast_to(dA, (16,))
        b_dA_40 = (b_dA + o_dA_28)
        m_i = tl.expand_dims(o_i, 1)
        b_dq__r1, p_kj_62, p_gkj_63 = v14, p_kj_35, p_gkj_38
        for j in tl.range(c0_i32, v17, c1_i32):
            b_dA_64 = tl.broadcast_to(j, (16,))
            b_dA_65 = (b_dA_40 + b_dA_64)
            b_dA_66 = tl.load(b_dA_65, mask=m_dA_19, other=cst_0)
            b_kj = tl.load(p_kj_62, mask=m_k, other=cst)
            b_kj_67 = b_kj.to(tl.float32)
            b_gkj = tl.load(p_gkj_63, mask=m_k, other=cst_1)
            m_i_68 = tl.broadcast_to(j, (16, 1))
            m_i_69 = m_i > m_i_68
            b_dq_70 = tl.expand_dims(b_dA_66, 1)
            b_dq_71 = tl.expand_dims(b_kj_67, 0)
            b_dq_72 = tl.broadcast_to(b_dq_70, (16, 256))
            b_dq_73__r1 = tl.broadcast_to(b_dq_71, (16, 256))
            b_dq_74__r1 = b_dq_72 * b_dq_73__r1
            b_dq_75__r1 = tl.expand_dims(b_gkj, 0)
            b_dq_76__r1 = tl.broadcast_to(b_dq_75__r1, (16, 256))
            b_dq_77__r1 = b_ge - b_dq_76__r1
            b_dq_78__r1 = tl.exp2(b_dq_77__r1)
            b_dq_79 = b_dq_74__r1 * b_dq_78__r1
            b_dq_80 = tl.broadcast_to(m_i_69, (16, 256))
            b_dq_81 = tl.where(b_dq_80, b_dq_79, cst_6)
            b_dq_82 = b_dq__r1 + b_dq_81
            p_kj_83 = (p_kj_62 + cst_3)
            p_gkj_84 = (p_gkj_63 + cst_3)
            b_dq__r1, p_kj_62, p_gkj_63 = b_dq_82, p_kj_83, p_gkj_84
        p_gkj_41_result0, p_gkj_41_result1, p_gkj_41_result2 = b_dq__r1, p_kj_62, p_gkj_63
        tl.store(p_dq_39, p_gkj_41_result0, boundary_check=(0, 1))
        tl.debug_barrier()
        p_gk = (gi + p_ge_13)
        p_gk_42 = tl.make_block_ptr(base=p_gk, shape=(p_ge_15, c256_i64), strides=(c1024_i64, c1_i64), offsets=(v11, o_k), block_shape=(16, 256), order=(1, 0))
        b_gk = tl.load(p_gk_42, boundary_check=(0, 1), padding_option='zero')
        NC_ = v15 + c15_i32
        NC_43 = NC_ // c16_i32
        NC_44 = tl.minimum(NC_43, c4_i32)
        v18 = NC_44 - c1_i32
        v19 = v6 < v18
        if v19:
            p_gn__r1 = v11 + c16_i32
            p_gn_62__r1 = tl.minimum(p_gn__r1, T_8)
            p_gn_63__r1 = v7 + p_gn_62__r1
            p_gn_64__r1 = p_gn_63__r1 - c1_i32
            p_gn_65__r1 = p_gn_64__r1 * c1024_i32
            p_gn_66__r1 = (gi + p_gn_65__r1)
            p_gn_67__r1 = (p_gn_66__r1 + p_kj_32)
            p_gn_68__r1 = tl.broadcast_to(p_gn_67__r1, (256,))
            p_gn_69__r1 = (p_gn_68__r1 + o_k_11)
            b_gn__r1 = tl.load(p_gn_69__r1, mask=m_k, other=cst_1)
            v21 = v6 + c1_i32
            p_q = (q + p_ge_13)
            p_dA__r1 = p_ge_12 * c64_i32
            p_dA_70 = (dA + p_dA__r1)
            b_gq = tl.expand_dims(m_k, 0)
            b_gq_71 = tl.broadcast_to(b_gq, (16, 256))
            b_qg = tl.expand_dims(b_gn__r1, 0)
            b_qg_72 = tl.broadcast_to(b_qg, (16, 256))
            b_dk_78 = cst_6
            for i_j__r1 in tl.range(v21, NC_44, c1_i32):
                m_j = i_j__r1 * c16_i32
                m_j_79 = v9 + m_j
                m_j_80 = tl.broadcast_to(m_j_79, (16,))
                m_j_81 = m_j_80 + o_i
                m_j_82 = m_j_81 < m_dA_18
                p_q_83 = tl.make_block_ptr(base=p_q, shape=(p_ge_15, c256_i64), strides=(c1024_i64, c1_i64), offsets=(m_j_79, o_k), block_shape=(16, 256), order=(1, 0))
                p_gq = tl.make_block_ptr(base=p_ge_14, shape=(p_ge_15, c256_i64), strides=(c1024_i64, c1_i64), offsets=(m_j_79, o_k), block_shape=(16, 256), order=(1, 0))
                p_dA_84 = tl.make_block_ptr(base=p_dA_70, shape=(c64_i64, p_ge_15), strides=(c1_i64, c256_i64), offsets=(v10, m_j_79), block_shape=(16, 16), order=(0, 1))
                b_q = tl.load(p_q_83, boundary_check=(0, 1), padding_option='zero')
                b_gq_85 = tl.expand_dims(m_j_82, 1)
                b_gq_86 = tl.broadcast_to(b_gq_85, (16, 256))
                b_gq_87 = b_gq_86 & b_gq_71
                b_gq_88 = tl.load(p_gq, boundary_check=(0, 1), padding_option='zero')
                b_gq_89 = tl.where(b_gq_87, b_gq_88, cst_2)
                b_qg_90 = b_gq_89 - b_qg_72
                b_qg_91 = tl.exp2(b_qg_90)
                b_qg_92 = b_q.to(tl.float32)
                b_qg_93 = b_qg_92 * b_qg_91
                b_dA_94 = tl.load(p_dA_84, boundary_check=(0, 1), padding_option='zero')
                b_dk_95 = tl.dot(b_dA_94, b_qg_93, acc=b_dk_78, input_precision="ieee", out_dtype=tl.float32)
                b_dk_78 = b_dk_95
            b_dk = b_dk_78
            b_dk_73 = tl.expand_dims(b_gn__r1, 0)
            b_dk_74 = tl.broadcast_to(b_dk_73, (16, 256))
            b_dk_75 = b_dk_74 - b_gk
            b_dk_76 = tl.exp2(b_dk_75)
            b_dk_77 = b_dk * b_dk_76
            v20 = b_dk_77
        else:
            v20 = cst_6
        o_dA_45 = v11 * c256_i32
        o_dA_46 = o_dA + o_dA_45
        o_dA_47 = o_dA_46 + o_dA_24
        o_dA_48 = o_dA_47 + v10
        o_dA_49 = tl.broadcast_to(o_dA_48, (16,))
        o_dA_50 = o_dA_49 + o_i
        p_qj = (q + p_kj_30)
        p_qj_51 = (p_qj + p_kj_32)
        p_qj_52 = tl.broadcast_to(p_qj_51, (256,))
        p_qj_53 = (p_qj_52 + o_k_11)
        p_gqj = (ge + p_kj_30)
        p_gqj_54 = (p_gqj + p_kj_32)
        p_gqj_55 = tl.broadcast_to(p_gqj_54, (256,))
        p_gqj_56 = (p_gqj_55 + o_k_11)
        p_dk = (dk + p_ge_13)
        p_dk_57 = tl.make_block_ptr(base=p_dk, shape=(p_ge_15, c256_i64), strides=(c1024_i64, c1_i64), offsets=(v11, o_k), block_shape=(16, 256), order=(1, 0))
        b_dA_58 = tl.broadcast_to(dA, (16,))
        b_dA_59 = (b_dA_58 + o_dA_50)
        m_i_60 = tl.expand_dims(o_i, 1)
        b_dk__r1, p_qj_62, p_gqj_63 = v20, p_qj_53, p_gqj_56
        for j__r1 in tl.range(c0_i32, v17, c1_i32):
            b_dA_64__r1 = j__r1 * c256_i32
            b_dA_65__r1 = tl.broadcast_to(b_dA_64__r1, (16,))
            b_dA_66__r1 = (b_dA_59 + b_dA_65__r1)
            b_dA_67 = tl.load(b_dA_66__r1)
            b_qj = tl.load(p_qj_62, mask=m_k, other=cst)
            b_qj_68 = b_qj.to(tl.float32)
            b_gqj = tl.load(p_gqj_63, mask=m_k, other=cst_1)
            m_i_69__r1 = tl.broadcast_to(j__r1, (16, 1))
            m_i_70 = m_i_60 < m_i_69__r1
            b_dk_71 = tl.expand_dims(b_dA_67, 1)
            b_dk_72 = tl.expand_dims(b_qj_68, 0)
            b_dk_73__r1 = tl.broadcast_to(b_dk_71, (16, 256))
            b_dk_74__r1 = tl.broadcast_to(b_dk_72, (16, 256))
            b_dk_75__r1 = b_dk_73__r1 * b_dk_74__r1
            b_dk_76__r1 = tl.expand_dims(b_gqj, 0)
            b_dk_77__r1 = tl.broadcast_to(b_dk_76__r1, (16, 256))
            b_dk_78__r1 = b_dk_77__r1 - b_gk
            b_dk_79 = tl.exp2(b_dk_78__r1)
            b_dk_80 = b_dk_75__r1 * b_dk_79
            b_dk_81 = tl.broadcast_to(m_i_70, (16, 256))
            b_dk_82 = tl.where(b_dk_81, b_dk_80, cst_6)
            b_dk_83 = b_dk__r1 + b_dk_82
            p_qj_84 = (p_qj_62 + cst_3)
            p_gqj_85 = (p_gqj_63 + cst_3)
            b_dk__r1, p_qj_62, p_gqj_63 = b_dk_83, p_qj_84, p_gqj_85
        p_gqj_61_result0, p_gqj_61_result1, p_gqj_61_result2 = b_dk__r1, p_qj_62, p_gqj_63
        tl.store(p_dk_57, p_gqj_61_result0, boundary_check=(0, 1))
        return
