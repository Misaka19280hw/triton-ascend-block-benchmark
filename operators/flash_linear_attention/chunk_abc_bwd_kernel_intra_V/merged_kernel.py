"""Reconstructed from merged.ttir for gc049.

Specialized to spec.json and physical grid (1, 8, 28).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 4f807f8a17a7880db24516d78714823adce1ba1a16716213fcdb3752617a2766
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_abc_bwd_kernel_intra_V(
    q,
    k,
    z,
    dA,
    dq,
    dk,
    T,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    NC: tl.constexpr,
):
    p_zn = tl.full((), 15, tl.int32)
    cst = tl.full((16,), 0.000000e+00, tl.float16)
    c0_i32 = tl.full((), 0, tl.int32)
    o_dA = tl.full((16,), 64, tl.int32)
    cst_0 = tl.full((16, 256), 0.000000e+00, tl.float32)
    c64_i64 = tl.full((), 64, tl.int64)
    c1_i32 = tl.full((), 1, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    c16_i32 = tl.full((), 16, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 4, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v1 // c4_i32
    v4 = v1 % c4_i32
    p_z = v2 * T
    p_z_1 = p_z * c256_i32
    p_z_2 = (z + p_z_1)
    p_z_3 = v3 * c64_i32
    p_z_4 = v4 * c16_i32
    p_z_5 = p_z_3 + p_z_4
    p_z_6 = v0 * c64_i32
    p_z_7 = T.to(tl.int64)
    p_z_8 = tl.make_block_ptr(base=p_z_2, shape=(p_z_7, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_z_5, p_z_6), block_shape=(16, 256), order=(1, 0))
    p_zn_9 = T * c256_i32
    p_zn_10 = p_z_5 * c256_i32
    p_zn_11 = p_zn_10 + p_z_6
    p_zn_12 = p_zn_9.to(tl.int64)
    p_zn_13 = tl.make_block_ptr(base=p_z_2, shape=(p_zn_12,), strides=(c1_i64,), offsets=(p_zn_11,), block_shape=(256,), order=(0,))
    b_zn = tl.load(p_zn_13, boundary_check=(0,), padding_option='zero')
    b_z = tl.load(p_z_8, boundary_check=(0, 1), padding_option='zero')
    b_zq = tl.expand_dims(b_zn, 0)
    b_zq_14 = tl.broadcast_to(b_zq, (16, 256))
    b_zq_15 = b_zq_14 - b_z
    b_zq_16 = tl.exp(b_zq_15)
    p_k = (k + p_z_1)
    p_dA = p_z * c64_i32
    p_dA_17 = (dA + p_dA)
    b_dq_54 = cst_0
    for i_j in tl.range(c0_i32, v4, c1_i32):
        p_k_55 = i_j * c16_i32
        p_k_56 = p_z_3 + p_k_55
        p_k_57 = tl.make_block_ptr(base=p_k, shape=(p_z_7, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_k_56, p_z_6), block_shape=(16, 256), order=(1, 0))
        p_dA_58 = tl.make_block_ptr(base=p_dA_17, shape=(p_z_7, c64_i64), strides=(c64_i64, c1_i64), offsets=(p_z_5, p_k_55), block_shape=(16, 16), order=(1, 0))
        b_k_59 = tl.load(p_k_57, boundary_check=(0, 1), padding_option='zero')
        b_kz_60 = b_k_59.to(tl.float32)
        b_kz_61 = b_kz_60 - b_zq_14
        b_kz_62 = tl.exp(b_kz_61)
        b_kz_63 = b_kz_62.to(tl.float16)
        b_dA_64 = tl.load(p_dA_58, boundary_check=(0, 1), padding_option='zero')
        b_dq_65 = tl.dot(b_dA_64, b_kz_63, acc=b_dq_54, input_precision="ieee", out_dtype=tl.float32)
        b_dq_54 = b_dq_65
    b_dq = b_dq_54
    b_dq_18 = b_dq * b_zq_16
    o_i = tl.arange(0, 16)
    o_dA_19 = p_z * c64_i32
    o_dA_20 = tl.broadcast_to(p_z_5, (16,))
    o_dA_21 = o_dA_20 + o_i
    o_dA_22 = o_dA_21 * o_dA
    o_dA_23 = tl.broadcast_to(o_dA_19, (16,))
    o_dA_24 = o_dA_23 + o_dA_22
    o_dA_25 = tl.broadcast_to(p_z_4, (16,))
    o_dA_26 = o_dA_24 + o_dA_25
    m_dA = tl.broadcast_to(T, (16,))
    m_dA_27 = o_dA_21 < m_dA
    p_kj = (k + p_z_1)
    b_dA = tl.broadcast_to(dA, (16,))
    b_dA_28 = (b_dA + o_dA_26)
    m_i = tl.expand_dims(o_i, 1)
    b_dq_54__r1 = b_dq_18
    for j in tl.range(c0_i32, c16_i32, c1_i32):
        p_kj_55 = p_z_5 + j
        p_kj_56 = p_kj_55 * c256_i32
        p_kj_57 = p_kj_56 + p_z_6
        p_kj_58 = tl.make_block_ptr(base=p_kj, shape=(p_zn_12,), strides=(c1_i64,), offsets=(p_kj_57,), block_shape=(256,), order=(0,))
        b_dA_59 = tl.broadcast_to(j, (16,))
        b_dA_60 = (b_dA_28 + b_dA_59)
        b_dA_61 = tl.load(b_dA_60, mask=m_dA_27, other=cst)
        b_kj = tl.load(p_kj_58, boundary_check=(0,), padding_option='zero')
        b_kj_62 = b_kj.to(tl.float32)
        m_i_63 = tl.broadcast_to(j, (16, 1))
        m_i_64 = m_i >= m_i_63
        b_dq_65__r1 = tl.expand_dims(b_dA_61, 1)
        b_dq_66 = tl.expand_dims(b_kj_62, 0)
        b_dq_67 = tl.broadcast_to(b_dq_66, (16, 256))
        b_dq_68 = b_dq_67 - b_z
        b_dq_69 = tl.exp(b_dq_68)
        b_dq_70 = b_dq_65__r1.to(tl.float32)
        b_dq_71 = tl.broadcast_to(b_dq_70, (16, 256))
        b_dq_72 = b_dq_71 * b_dq_69
        b_dq_73 = tl.broadcast_to(m_i_64, (16, 256))
        b_dq_74 = tl.where(b_dq_73, b_dq_72, cst_0)
        b_dq_75 = b_dq_54__r1 + b_dq_74
        b_dq_54__r1 = b_dq_75
    b_dq_29 = b_dq_54__r1
    p_dq = (dq + p_z_1)
    p_dq_30 = tl.make_block_ptr(base=p_dq, shape=(p_z_7, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_z_5, p_z_6), block_shape=(16, 256), order=(1, 0))
    tl.store(p_dq_30, b_dq_29, boundary_check=(0, 1))
    tl.debug_barrier()
    p_k_31 = (k + p_z_1)
    p_k_32 = tl.make_block_ptr(base=p_k_31, shape=(p_z_7, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_z_5, p_z_6), block_shape=(16, 256), order=(1, 0))
    p_zn_33 = p_z_5 + p_zn
    p_zn_34 = p_zn_33 * c256_i32
    p_zn_35 = p_zn_34 + p_z_6
    p_zn_36 = tl.make_block_ptr(base=p_z_2, shape=(p_zn_12,), strides=(c1_i64,), offsets=(p_zn_35,), block_shape=(256,), order=(0,))
    b_zn_37 = tl.load(p_zn_36, boundary_check=(0,), padding_option='zero')
    b_k = tl.load(p_k_32, boundary_check=(0, 1), padding_option='zero')
    b_kz = tl.expand_dims(b_zn_37, 0)
    b_kz_38 = b_k.to(tl.float32)
    b_kz_39 = tl.broadcast_to(b_kz, (16, 256))
    b_kz_40 = b_kz_38 - b_kz_39
    b_kz_41 = tl.exp(b_kz_40)
    v5 = v4 + c1_i32
    p_q = (q + p_z_1)
    p_dA_42 = (dA + o_dA_19)
    b_dk_55 = cst_0
    for b_dk_54 in tl.range(v5, c4_i32, c1_i32):
        p_q_56 = b_dk_54 * c16_i32
        p_q_57 = p_z_3 + p_q_56
        p_q_58 = tl.make_block_ptr(base=p_q, shape=(p_z_7, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_q_57, p_z_6), block_shape=(16, 256), order=(1, 0))
        p_z_59 = tl.make_block_ptr(base=p_z_2, shape=(p_z_7, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_q_57, p_z_6), block_shape=(16, 256), order=(1, 0))
        p_dA_60 = tl.make_block_ptr(base=p_dA_42, shape=(p_z_7, c64_i64), strides=(c64_i64, c1_i64), offsets=(p_q_57, p_z_4), block_shape=(16, 16), order=(1, 0))
        b_q = tl.load(p_q_58, boundary_check=(0, 1), padding_option='zero')
        b_z_61 = tl.load(p_z_59, boundary_check=(0, 1), padding_option='zero')
        b_qz = b_kz_39 - b_z_61
        b_qz_62 = tl.exp(b_qz)
        b_qz_63 = b_q.to(tl.float32)
        b_qz_64 = b_qz_63 * b_qz_62
        b_qz_65 = b_qz_64.to(tl.float16)
        b_dA_66 = tl.load(p_dA_60, boundary_check=(0, 1), padding_option='zero')
        b_dk_67 = tl.permute(b_dA_66, (1, 0))
        b_dk_68 = tl.dot(b_dk_67, b_qz_65, acc=b_dk_55, input_precision="ieee", out_dtype=tl.float32)
        b_dk_55 = b_dk_68
    b_dk = b_dk_55
    b_dk_43 = b_dk * b_kz_41
    o_dA_44 = p_z_5 * c64_i32
    o_dA_45 = o_dA_19 + o_dA_44
    o_dA_46 = o_dA_45 + p_z_4
    o_dA_47 = tl.broadcast_to(o_dA_46, (16,))
    o_dA_48 = o_dA_47 + o_i
    p_qj = (q + p_z_1)
    b_dA_49 = tl.broadcast_to(dA, (16,))
    b_dA_50 = (b_dA_49 + o_dA_48)
    m_i_51 = tl.expand_dims(o_i, 1)
    b_dk_54__r1 = b_dk_43
    for j__r1 in tl.range(c0_i32, c16_i32, c1_i32):
        p_qj_55 = p_z_5 + j__r1
        p_qj_56 = p_qj_55 * c256_i32
        p_qj_57 = p_qj_56 + p_z_6
        p_qj_58 = tl.make_block_ptr(base=p_qj, shape=(p_zn_12,), strides=(c1_i64,), offsets=(p_qj_57,), block_shape=(256,), order=(0,))
        p_zj = tl.make_block_ptr(base=p_z_2, shape=(p_zn_12,), strides=(c1_i64,), offsets=(p_qj_57,), block_shape=(256,), order=(0,))
        b_dA_59__r1 = p_qj_55 < T
        b_dA_60__r1 = j__r1 * c64_i32
        b_dA_61__r1 = tl.broadcast_to(b_dA_60__r1, (16,))
        b_dA_62 = (b_dA_50 + b_dA_61__r1)
        b_dA_63 = tl.broadcast_to(b_dA_59__r1, (16,))
        b_dA_64__r1 = tl.load(b_dA_62, mask=b_dA_63, other=cst)
        b_qj = tl.load(p_qj_58, boundary_check=(0,), padding_option='zero')
        b_qj_65 = b_qj.to(tl.float32)
        b_zj = tl.load(p_zj, boundary_check=(0,), padding_option='zero')
        m_i_66 = tl.broadcast_to(j__r1, (16, 1))
        m_i_67 = m_i_51 <= m_i_66
        b_dk_68__r1 = tl.expand_dims(b_dA_64__r1, 1)
        b_dk_69 = tl.expand_dims(b_qj_65, 0)
        b_dk_70 = b_dk_68__r1.to(tl.float32)
        b_dk_71 = tl.broadcast_to(b_dk_70, (16, 256))
        b_dk_72 = tl.broadcast_to(b_dk_69, (16, 256))
        b_dk_73 = b_dk_71 * b_dk_72
        b_dk_74 = tl.expand_dims(b_zj, 0)
        b_dk_75 = tl.broadcast_to(b_dk_74, (16, 256))
        b_dk_76 = b_kz_38 - b_dk_75
        b_dk_77 = tl.exp(b_dk_76)
        b_dk_78 = b_dk_73 * b_dk_77
        b_dk_79 = tl.broadcast_to(m_i_67, (16, 256))
        b_dk_80 = tl.where(b_dk_79, b_dk_78, cst_0)
        b_dk_81 = b_dk_54__r1 + b_dk_80
        b_dk_54__r1 = b_dk_81
    b_dk_52 = b_dk_54__r1
    p_dk = (dk + p_z_1)
    p_dk_53 = tl.make_block_ptr(base=p_dk, shape=(p_z_7, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_z_5, p_z_6), block_shape=(16, 256), order=(1, 0))
    tl.store(p_dk_53, b_dk_52, boundary_check=(0, 1))
    return
