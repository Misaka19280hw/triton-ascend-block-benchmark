"""Reconstructed from merged.ttir for fl058.

Specialized to spec.json and physical grid (1, 8, 28).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 8a2bd077711f04e497eaa1943921d9f05807a348c1323937c016121112b33031
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_oja_bwd_kernel_dv_o(
    v,
    g,
    o,
    A,
    do,
    dv,
    dv2,
    dg,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BV: tl.constexpr,
    NC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    cst = tl.full((256,), 0.000000e+00, tl.float16)
    c0_i32 = tl.full((), 0, tl.int32)
    cst_0 = tl.full((256,), 0.000000e+00, tl.float32)
    c1024_i32 = tl.full((), 1024, tl.int32)
    cst_1 = tl.full((16,), 256, tl.int32)
    cst_2 = tl.full((256,), 1024, tl.int32)
    cst_3 = tl.full((16, 256), 0.000000e+00, tl.float32)
    c64_i64 = tl.full((), 64, tl.int64)
    c1_i32 = tl.full((), 1, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    c16_i32 = tl.full((), 16, tl.int32)
    m_v = tl.full((256,), 256, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 4, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    v5 = v1 // c4_i32
    v6 = v1 % c4_i32
    v7 = v3 * T
    o_v = v0 * c64_i32
    o_v_4 = tl.arange(0, 256)
    o_v_5 = tl.broadcast_to(o_v, (256,))
    o_v_6 = o_v_5 + o_v_4
    m_v_7 = o_v_6 < m_v
    v8 = v5 * c64_i32
    v9 = v6 * c16_i32
    v10 = v8 + v9
    v11 = v10 >= T
    if v11:
        return
    else:
        p_gv = v7 * c4_i32
        p_gv_8 = p_gv + v4
        p_gv_9 = p_gv_8 * c256_i32
        p_gv_10 = (g + p_gv_9)
        p_gv_11 = T.to(tl.int64)
        p_gv_12 = tl.make_block_ptr(base=p_gv_10, shape=(p_gv_11, c256_i64), strides=(c1024_i64, c1_i64), offsets=(v10, o_v), block_shape=(16, 256), order=(1, 0))
        p_gn = v10 + c16_i32
        p_gn_13 = tl.minimum(p_gn, T)
        p_gn_14 = v7 + p_gn_13
        p_gn_15 = p_gn_14 - c1_i32
        p_gn_16 = p_gn_15 * c1024_i32
        p_gn_17 = (g + p_gn_16)
        p_gn_18 = v4 * c256_i32
        p_gn_19 = (p_gn_17 + p_gn_18)
        p_gn_20 = tl.broadcast_to(p_gn_19, (256,))
        p_gn_21 = (p_gn_20 + o_v_6)
        b_gn = tl.load(p_gn_21, mask=m_v_7, other=cst_0)
        b_gv = tl.load(p_gv_12, boundary_check=(0, 1), padding_option='zero')
        v12 = v6 + c1_i32
        p_A = p_gv_8 * c64_i32
        p_A_22 = (A + p_A)
        p_do = (do + p_gv_9)
        b_do = tl.expand_dims(b_gn, 0)
        b_do_23 = tl.broadcast_to(b_do, (16, 256))
        b_dvg_61 = cst_3
        for i_j in tl.range(v12, c4_i32, c1_i32):
            p_g_62 = i_j * c16_i32
            p_g_63 = v8 + p_g_62
            p_g_64 = tl.make_block_ptr(base=p_gv_10, shape=(p_gv_11, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_g_63, o_v), block_shape=(16, 256), order=(1, 0))
            p_A_65 = tl.make_block_ptr(base=p_A_22, shape=(c64_i64, p_gv_11), strides=(c1_i64, c256_i64), offsets=(v9, p_g_63), block_shape=(16, 16), order=(0, 1))
            p_do_66 = tl.make_block_ptr(base=p_do, shape=(p_gv_11, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_g_63, o_v), block_shape=(16, 256), order=(1, 0))
            b_g = tl.load(p_g_64, boundary_check=(0, 1), padding_option='zero')
            b_do_67 = tl.load(p_do_66, boundary_check=(0, 1), padding_option='zero')
            b_do_68 = b_g - b_do_23
            b_do_69 = tl.exp(b_do_68)
            b_do_70 = b_do_67.to(tl.float32)
            b_do_71 = b_do_70 * b_do_69
            b_A = tl.load(p_A_65, boundary_check=(0, 1), padding_option='zero')
            b_dvg_72 = b_do_71.to(tl.float16)
            b_dvg_73 = tl.dot(b_A, b_dvg_72, acc=b_dvg_61, input_precision="ieee", out_dtype=tl.float32)
            b_dvg_61 = b_dvg_73
        b_dvg = b_dvg_61
        b_dv = tl.expand_dims(b_gn, 0)
        b_dv_24 = tl.broadcast_to(b_dv, (16, 256))
        b_dv_25 = b_dv_24 - b_gv
        b_dv_26 = tl.exp(b_dv_25)
        b_dv_27 = b_dvg * b_dv_26
        o_i = tl.arange(0, 16)
        o_c = tl.broadcast_to(v9, (16,))
        o_c_28 = o_c + o_i
        p_g = v7 + v8
        p_g_29 = p_g + v9
        p_g_30 = p_g_29 * c1024_i32
        p_g_31 = (g + p_g_30)
        p_g_32 = (p_g_31 + p_gn_18)
        p_g_33 = tl.broadcast_to(p_g_32, (256,))
        p_g_34 = (p_g_33 + o_v_6)
        p_A_35 = p_g_29 * c256_i32
        p_A_36 = (A + p_A_35)
        p_A_37 = v4 * c64_i32
        p_A_38 = (p_A_36 + p_A_37)
        p_A_39 = tl.broadcast_to(p_A_38, (16,))
        p_A_40 = (p_A_39 + o_c_28)
        p_do_41 = (do + p_g_30)
        p_do_42 = (p_do_41 + p_gn_18)
        p_do_43 = tl.broadcast_to(p_do_42, (256,))
        p_do_44 = (p_do_43 + o_v_6)
        v13 = T - v8
        v14 = v13 - v9
        v15 = tl.minimum(v14, c16_i32)
        m_i = tl.expand_dims(o_i, 1)
        b_dv_61, p_g_62__r1, p_A_63, p_do_64 = b_dv_27, p_g_34, p_A_40, p_do_44
        for j in tl.range(c0_i32, v15, c1_i32):
            b_A__r1 = tl.load(p_A_63)
            b_g__r1 = tl.load(p_g_62__r1, mask=m_v_7, other=cst_0)
            b_do_65 = tl.load(p_do_64, mask=m_v_7, other=cst)
            m_i_66 = tl.broadcast_to(j, (16, 1))
            m_i_67 = m_i <= m_i_66
            b_dv_68 = tl.expand_dims(b_g__r1, 0)
            b_dv_69 = tl.broadcast_to(b_dv_68, (16, 256))
            b_dv_70 = b_dv_69 - b_gv
            b_dv_71 = tl.exp(b_dv_70)
            b_dv_72 = tl.expand_dims(b_A__r1, 1)
            b_dv_73 = b_dv_72.to(tl.float32)
            b_dv_74 = tl.broadcast_to(b_dv_73, (16, 256))
            b_dv_75 = b_dv_71 * b_dv_74
            b_dv_76 = tl.expand_dims(b_do_65, 0)
            b_dv_77 = b_dv_76.to(tl.float32)
            b_dv_78 = tl.broadcast_to(b_dv_77, (16, 256))
            b_dv_79 = b_dv_75 * b_dv_78
            b_dv_80 = tl.broadcast_to(m_i_67, (16, 256))
            b_dv_81 = tl.where(b_dv_80, b_dv_79, cst_3)
            b_dv_82 = b_dv_61 + b_dv_81
            p_g_83 = (p_g_62__r1 + cst_2)
            p_A_84 = (p_A_63 + cst_1)
            p_do_85 = (p_do_64 + cst_2)
            b_dv_61, p_g_62__r1, p_A_63, p_do_64 = b_dv_82, p_g_83, p_A_84, p_do_85
        p_do_45_result0, p_do_45_result1, p_do_45_result2, p_do_45_result3 = b_dv_61, p_g_62__r1, p_A_63, p_do_64
        p_o = (o + p_gv_9)
        p_o_46 = tl.make_block_ptr(base=p_o, shape=(p_gv_11, c256_i64), strides=(c1024_i64, c1_i64), offsets=(v10, o_v), block_shape=(16, 256), order=(1, 0))
        p_v = (v + p_gv_9)
        p_v_47 = tl.make_block_ptr(base=p_v, shape=(p_gv_11, c256_i64), strides=(c1024_i64, c1_i64), offsets=(v10, o_v), block_shape=(16, 256), order=(1, 0))
        p_do_48 = (do + p_gv_9)
        p_do_49 = tl.make_block_ptr(base=p_do_48, shape=(p_gv_11, c256_i64), strides=(c1024_i64, c1_i64), offsets=(v10, o_v), block_shape=(16, 256), order=(1, 0))
        p_dv = (dv + p_gv_9)
        p_dv_50 = tl.make_block_ptr(base=p_dv, shape=(p_gv_11, c256_i64), strides=(c1024_i64, c1_i64), offsets=(v10, o_v), block_shape=(16, 256), order=(1, 0))
        p_dv2 = (dv2 + p_gv_9)
        p_dv2_51 = tl.make_block_ptr(base=p_dv2, shape=(p_gv_11, c256_i64), strides=(c1024_i64, c1_i64), offsets=(v10, o_v), block_shape=(16, 256), order=(1, 0))
        p_dg = (dg + p_gv_9)
        p_dg_52 = tl.make_block_ptr(base=p_dg, shape=(p_gv_11, c256_i64), strides=(c1024_i64, c1_i64), offsets=(v10, o_v), block_shape=(16, 256), order=(1, 0))
        b_o = tl.load(p_o_46, boundary_check=(0, 1), padding_option='zero')
        b_o_53 = b_o.to(tl.float32)
        b_v = tl.load(p_v_47, boundary_check=(0, 1), padding_option='zero')
        b_v_54 = b_v.to(tl.float32)
        b_do_55 = tl.load(p_do_49, boundary_check=(0, 1), padding_option='zero')
        b_do_56 = b_do_55.to(tl.float32)
        b_dv_57 = tl.load(p_dv_50, boundary_check=(0, 1), padding_option='zero')
        b_dv_58 = p_do_45_result0 + b_dv_57
        b_dg = b_o_53 * b_do_56
        b_dg_59 = b_v_54 * b_dv_58
        b_dg_60 = b_dg - b_dg_59
        tl.store(p_dv2_51, b_dv_58, boundary_check=(0, 1))
        tl.store(p_dg_52, b_dg_60, boundary_check=(0, 1))
        return
