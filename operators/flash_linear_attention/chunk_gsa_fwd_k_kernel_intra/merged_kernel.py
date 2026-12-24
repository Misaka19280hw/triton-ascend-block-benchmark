"""Reconstructed from merged.ttir for fl088.

Specialized to spec.json and physical grid (1, 8, 28).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 70ee2412b213ce8cd6e587b2f3ad5d5896f78ad03b138176e62ee14110fe2e0f
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_gsa_fwd_k_kernel_intra(
    v,
    g,
    o,
    A,
    cu_seqlens,
    chunk_indices,
    T,
    HQ: tl.constexpr,
    H: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BV: tl.constexpr,
    NC: tl.constexpr,
    NG: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    cst = tl.full((256,), 0.000000e+00, tl.float16)
    cst_0 = tl.full((16,), 0.000000e+00, tl.float16)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst_1 = tl.full((256,), 0.000000e+00, tl.float32)
    c1024_i32 = tl.full((), 1024, tl.int32)
    cst_2 = tl.full((16,), 64, tl.int32)
    cst_3 = tl.full((16,), 4, tl.int32)
    cst_4 = tl.full((16, 256), 0.000000e+00, tl.float32)
    c64_i64 = tl.full((), 64, tl.int64)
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
    o_i = tl.arange(0, 16)
    o_v = v0 * c64_i32
    o_v_5 = tl.arange(0, 256)
    o_v_6 = tl.broadcast_to(o_v, (256,))
    o_v_7 = o_v_6 + o_v_5
    m_v_8 = o_v_7 < m_v
    v8 = v5 * c64_i32
    v9 = v6 * c16_i32
    v10 = v8 + v9
    v11 = v10 >= T
    if v11:
        return
    else:
        p_g = v7 * c4_i32
        p_g_9 = p_g + v4
        p_g_10 = p_g_9 * c256_i32
        p_g_11 = (g + p_g_10)
        p_g_12 = T.to(tl.int64)
        p_g_13 = tl.make_block_ptr(base=p_g_11, shape=(p_g_12, c256_i64), strides=(c1024_i64, c1_i64), offsets=(v10, o_v), block_shape=(16, 256), order=(1, 0))
        p_gn = tl.minimum(v10, T)
        p_gn_14 = v7 + p_gn
        p_gn_15 = p_gn_14 * c1024_i32
        p_gn_16 = (g + p_gn_15)
        p_gn_17 = v4 * c256_i32
        p_gn_18 = (p_gn_16 + p_gn_17)
        p_gn_19 = tl.broadcast_to(p_gn_18, (256,))
        p_gn_20 = (p_gn_19 + o_v_7)
        b_gn = tl.load(p_gn_20, mask=m_v_8, other=cst_1)
        p_A = p_g_9 * c64_i32
        p_A_21 = (A + p_A)
        p_v = (v + p_g_10)
        b_vg = tl.expand_dims(b_gn, 0)
        b_vg_22 = tl.broadcast_to(b_vg, (16, 256))
        b_o_48 = cst_4
        for i_j in tl.range(c0_i32, v6, c1_i32):
            p_A_49 = i_j * c16_i32
            p_A_50 = tl.make_block_ptr(base=p_A_21, shape=(p_g_12, c64_i64), strides=(c256_i64, c1_i64), offsets=(v10, p_A_49), block_shape=(16, 16), order=(1, 0))
            p_v_51 = v8 + p_A_49
            p_v_52 = tl.make_block_ptr(base=p_v, shape=(p_g_12, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_v_51, o_v), block_shape=(16, 256), order=(1, 0))
            p_gv = tl.make_block_ptr(base=p_g_11, shape=(p_g_12, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_v_51, o_v), block_shape=(16, 256), order=(1, 0))
            b_v = tl.load(p_v_52, boundary_check=(0, 1), padding_option='zero')
            b_gv = tl.load(p_gv, boundary_check=(0, 1), padding_option='zero')
            b_vg_53 = b_vg_22 - b_gv
            b_vg_54 = tl.exp2(b_vg_53)
            b_vg_55 = b_v.to(tl.float32)
            b_vg_56 = b_vg_55 * b_vg_54
            b_vg_57 = b_vg_56.to(tl.float16)
            b_A_58 = tl.load(p_A_50, boundary_check=(0, 1), padding_option='zero')
            b_o_59 = tl.dot(b_A_58, b_vg_57, acc=b_o_48, input_precision="ieee", out_dtype=tl.float32)
            b_o_48 = b_o_59
        b_o = b_o_48
        b_g = tl.load(p_g_13, boundary_check=(0, 1), padding_option='zero')
        b_o_23 = tl.expand_dims(b_gn, 0)
        b_o_24 = tl.broadcast_to(b_o_23, (16, 256))
        b_o_25 = b_g - b_o_24
        b_o_26 = tl.exp2(b_o_25)
        b_o_27 = b_o * b_o_26
        o_A = v7 + v8
        o_A_28 = o_A + v9
        o_A_29 = tl.broadcast_to(o_A_28, (16,))
        o_A_30 = o_A_29 + o_i
        o_A_31 = o_A_30 * cst_3
        o_A_32 = o_A_31 * cst_2
        o_A_33 = v4 * c64_i32
        o_A_34 = tl.broadcast_to(o_A_33, (16,))
        o_A_35 = o_A_32 + o_A_34
        o_A_36 = tl.broadcast_to(v9, (16,))
        o_A_37 = o_A_35 + o_A_36
        m_A = tl.broadcast_to(v10, (16,))
        m_A_38 = m_A + o_i
        m_A_39 = tl.broadcast_to(T, (16,))
        m_A_40 = m_A_38 < m_A_39
        v12 = T - v8
        v13 = v12 - v9
        v14 = tl.minimum(v13, c16_i32)
        b_A = tl.broadcast_to(A, (16,))
        b_A_41 = (b_A + o_A_37)
        b_o_42 = tl.expand_dims(o_i, 1)
        b_o_48__r1 = b_o_27
        for j in tl.range(c0_i32, v14, c1_i32):
            p_v_49 = o_A_28 + j
            p_v_50 = p_v_49 * c1024_i32
            p_v_51__r1 = (v + p_v_50)
            p_v_52__r1 = (p_v_51__r1 + p_gn_17)
            p_v_53 = tl.broadcast_to(p_v_52__r1, (256,))
            p_v_54 = (p_v_53 + o_v_7)
            p_gv__r1 = (g + p_v_50)
            p_gv_55 = (p_gv__r1 + p_gn_17)
            p_gv_56 = tl.broadcast_to(p_gv_55, (256,))
            p_gv_57 = (p_gv_56 + o_v_7)
            b_A_58__r1 = tl.broadcast_to(j, (16,))
            b_A_59 = (b_A_41 + b_A_58__r1)
            b_A_60 = tl.load(b_A_59, mask=m_A_40, other=cst_0)
            b_v__r1 = tl.load(p_v_54, mask=m_v_8, other=cst)
            b_v_61 = b_v__r1.to(tl.float32)
            b_gv__r1 = tl.load(p_gv_57, mask=m_v_8, other=cst_1)
            b_vg_62 = tl.expand_dims(b_v_61, 0)
            b_vg_63 = tl.expand_dims(b_gv__r1, 0)
            b_vg_64 = tl.broadcast_to(b_vg_63, (16, 256))
            b_vg_65 = b_g - b_vg_64
            b_vg_66 = tl.exp2(b_vg_65)
            b_vg_67 = tl.broadcast_to(b_vg_62, (16, 256))
            b_vg_68 = b_vg_67 * b_vg_66
            b_o_69 = tl.broadcast_to(j, (16, 1))
            b_o_70 = b_o_42 >= b_o_69
            b_o_71 = tl.expand_dims(b_A_60, 1)
            b_o_72 = b_o_71.to(tl.float32)
            b_o_73 = tl.broadcast_to(b_o_72, (16, 256))
            b_o_74 = b_o_73 * b_vg_68
            b_o_75 = tl.broadcast_to(b_o_70, (16, 256))
            b_o_76 = tl.where(b_o_75, b_o_74, cst_4)
            b_o_77 = b_o_48__r1 + b_o_76
            b_o_48__r1 = b_o_77
        b_o_43 = b_o_48__r1
        p_o = (o + p_g_10)
        p_o_44 = tl.make_block_ptr(base=p_o, shape=(p_g_12, c256_i64), strides=(c1024_i64, c1_i64), offsets=(v10, o_v), block_shape=(16, 256), order=(1, 0))
        b_o_45 = tl.load(p_o_44, boundary_check=(0, 1), padding_option='zero')
        b_o_46 = b_o_45.to(tl.float32)
        b_o_47 = b_o_43 + b_o_46
        v15 = b_o_47.to(tl.float16)
        tl.store(p_o_44, v15, boundary_check=(0, 1))
        return
