"""Reconstructed from merged.ttir for gc015.

Specialized to spec.json and physical grid (32, 4, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 4313bd2401823722a85b3e02a1cec30d5c467b3175c9725fc13f19d25e4d3a9e
"""
import triton
import triton.language as tl


@triton.jit
def compute_dh0_kernel(
    dy,
    y,
    weight,
    dh0,
    cu_seqlens,
    stride_dy_n,
    stride_dy_t,
    T,
    D: tl.constexpr,
    W: tl.constexpr,
    BD: tl.constexpr,
    USE_ACTIVATION: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    c16384_i32 = tl.full((), 16384, tl.int32)
    p_dh0 = tl.full((128,), 3, tl.int32)
    cst = tl.full((128,), 2, tl.int32)
    c2_i32 = tl.full((), 2, tl.int32)
    cst_0 = tl.full((128,), 1, tl.int32)
    cst_1 = tl.full((128,), 0.000000e+00, tl.float32)
    cst_2 = tl.full((128,), 4, tl.int32)
    cst_3 = tl.full((128,), 1.000000e+00, tl.float32)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    m_d = tl.full((128,), 4096, tl.int32)
    c32_i32 = tl.full((), 32, tl.int32)
    adjRoot = tl.program_id(0)
    adjFactor = tl.full((), 4, tl.int32)
    v0 = adjRoot * adjFactor
    v1 = tl.program_id(1)
    dy_base = v1.to(tl.int64)
    dy_base_4 = stride_dy_n.to(tl.int64)
    dy_base_5 = dy_base * dy_base_4
    dy_base_6 = (dy + dy_base_5)
    o_d = v0 * c32_i32
    o_d_7 = tl.arange(0, 128)
    o_d_8 = tl.broadcast_to(o_d, (128,))
    o_d_9 = o_d_8 + o_d_7
    m_d_10 = o_d_9 < m_d
    p_dy = tl.broadcast_to(dy_base_6, (128,))
    p_dy_11 = (p_dy + o_d_9)
    m_t = T > c0_i32
    m_t_12 = tl.broadcast_to(m_t, (128,))
    m_t_13 = m_t_12 & m_d_10
    b_dy = tl.load(p_dy_11, mask=m_t_13, other=cst_1)
    p_y = (y + dy_base_5)
    p_y_14 = tl.broadcast_to(p_y, (128,))
    p_y_15 = (p_y_14 + o_d_9)
    b_y = tl.load(p_y_15, mask=m_t_13, other=cst_1)
    b_ys = cst_1 - b_y
    b_ys_16 = tl.exp(b_ys)
    b_ys_17 = b_ys_16 + cst_3
    b_ys_18 = cst_3 / b_ys_17
    b_dy_19 = b_dy * b_ys_18
    b_dy_20 = cst_3 - b_ys_18
    b_dy_21 = b_y * b_dy_20
    b_dy_22 = b_dy_21 + cst_3
    b_dy_23 = b_dy_19 * b_dy_22
    b_w_col = o_d_9 * cst_2
    b_w_col_24 = tl.broadcast_to(weight, (128,))
    b_w_col_25 = (b_w_col_24 + b_w_col)
    b_w_col_26 = tl.load(b_w_col_25, mask=m_d_10, other=cst_1)
    b_dh0 = b_dy_23 * b_w_col_26
    b_dh0_27 = tl.where(m_t_13, b_dh0, cst_1)
    b_dh0_28 = b_dh0_27 + cst_1
    p_dh0_29 = v1 * c16384_i32
    p_dh0_30 = (dh0 + p_dh0_29)
    p_dh0_31 = tl.broadcast_to(p_dh0_30, (128,))
    p_dh0_32 = (p_dh0_31 + b_w_col)
    p_dh0_33 = (p_dh0_32 + cst_0)
    tl.store(p_dh0_33, b_dh0_28, mask=m_d_10)
    b_dy_34 = tl.load(p_dy_11, mask=m_t_13, other=cst_1)
    b_y_35 = tl.load(p_y_15, mask=m_t_13, other=cst_1)
    b_ys_36 = cst_1 - b_y_35
    b_ys_37 = tl.exp(b_ys_36)
    b_ys_38 = b_ys_37 + cst_3
    b_ys_39 = cst_3 / b_ys_38
    b_dy_40 = b_dy_34 * b_ys_39
    b_dy_41 = cst_3 - b_ys_39
    b_dy_42 = b_y_35 * b_dy_41
    b_dy_43 = b_dy_42 + cst_3
    b_dy_44 = b_dy_40 * b_dy_43
    b_w_col_45 = (b_w_col_25 + cst_0)
    b_w_col_46 = tl.load(b_w_col_45, mask=m_d_10, other=cst_1)
    b_dh0_47 = b_dy_44 * b_w_col_46
    b_dh0_48 = tl.where(m_t_13, b_dh0_47, cst_1)
    b_dh0_49 = b_dh0_48 + cst_1
    p_dy_50 = (dy_base_6 + stride_dy_t)
    p_dy_51 = tl.broadcast_to(p_dy_50, (128,))
    p_dy_52 = (p_dy_51 + o_d_9)
    m_t_53 = T > c1_i32
    m_t_54 = tl.broadcast_to(m_t_53, (128,))
    m_t_55 = m_t_54 & m_d_10
    b_dy_56 = tl.load(p_dy_52, mask=m_t_55, other=cst_1)
    p_y_57 = (p_y + stride_dy_t)
    p_y_58 = tl.broadcast_to(p_y_57, (128,))
    p_y_59 = (p_y_58 + o_d_9)
    b_y_60 = tl.load(p_y_59, mask=m_t_55, other=cst_1)
    b_ys_61 = cst_1 - b_y_60
    b_ys_62 = tl.exp(b_ys_61)
    b_ys_63 = b_ys_62 + cst_3
    b_ys_64 = cst_3 / b_ys_63
    b_dy_65 = b_dy_56 * b_ys_64
    b_dy_66 = cst_3 - b_ys_64
    b_dy_67 = b_y_60 * b_dy_66
    b_dy_68 = b_dy_67 + cst_3
    b_dy_69 = b_dy_65 * b_dy_68
    b_w_col_70 = tl.load(b_w_col_25, mask=m_d_10, other=cst_1)
    b_dh0_71 = b_dy_69 * b_w_col_70
    b_dh0_72 = tl.where(m_t_55, b_dh0_71, cst_1)
    b_dh0_73 = b_dh0_49 + b_dh0_72
    p_dh0_74 = (p_dh0_32 + cst)
    tl.store(p_dh0_74, b_dh0_73, mask=m_d_10)
    b_dy_75 = tl.load(p_dy_11, mask=m_t_13, other=cst_1)
    b_y_76 = tl.load(p_y_15, mask=m_t_13, other=cst_1)
    b_ys_77 = cst_1 - b_y_76
    b_ys_78 = tl.exp(b_ys_77)
    b_ys_79 = b_ys_78 + cst_3
    b_ys_80 = cst_3 / b_ys_79
    b_dy_81 = b_dy_75 * b_ys_80
    b_dy_82 = cst_3 - b_ys_80
    b_dy_83 = b_y_76 * b_dy_82
    b_dy_84 = b_dy_83 + cst_3
    b_dy_85 = b_dy_81 * b_dy_84
    b_w_col_86 = (b_w_col_25 + cst)
    b_w_col_87 = tl.load(b_w_col_86, mask=m_d_10, other=cst_1)
    b_dh0_88 = b_dy_85 * b_w_col_87
    b_dh0_89 = tl.where(m_t_13, b_dh0_88, cst_1)
    b_dh0_90 = b_dh0_89 + cst_1
    b_dy_91 = tl.load(p_dy_52, mask=m_t_55, other=cst_1)
    b_y_92 = tl.load(p_y_59, mask=m_t_55, other=cst_1)
    b_ys_93 = cst_1 - b_y_92
    b_ys_94 = tl.exp(b_ys_93)
    b_ys_95 = b_ys_94 + cst_3
    b_ys_96 = cst_3 / b_ys_95
    b_dy_97 = b_dy_91 * b_ys_96
    b_dy_98 = cst_3 - b_ys_96
    b_dy_99 = b_y_92 * b_dy_98
    b_dy_100 = b_dy_99 + cst_3
    b_dy_101 = b_dy_97 * b_dy_100
    b_w_col_102 = tl.load(b_w_col_45, mask=m_d_10, other=cst_1)
    b_dh0_103 = b_dy_101 * b_w_col_102
    b_dh0_104 = tl.where(m_t_55, b_dh0_103, cst_1)
    b_dh0_105 = b_dh0_90 + b_dh0_104
    p_dy_106 = stride_dy_t * c2_i32
    p_dy_107 = (dy_base_6 + p_dy_106)
    p_dy_108 = tl.broadcast_to(p_dy_107, (128,))
    p_dy_109 = (p_dy_108 + o_d_9)
    m_t_110 = T > c2_i32
    m_t_111 = tl.broadcast_to(m_t_110, (128,))
    m_t_112 = m_t_111 & m_d_10
    b_dy_113 = tl.load(p_dy_109, mask=m_t_112, other=cst_1)
    p_y_114 = (p_y + p_dy_106)
    p_y_115 = tl.broadcast_to(p_y_114, (128,))
    p_y_116 = (p_y_115 + o_d_9)
    b_y_117 = tl.load(p_y_116, mask=m_t_112, other=cst_1)
    b_ys_118 = cst_1 - b_y_117
    b_ys_119 = tl.exp(b_ys_118)
    b_ys_120 = b_ys_119 + cst_3
    b_ys_121 = cst_3 / b_ys_120
    b_dy_122 = b_dy_113 * b_ys_121
    b_dy_123 = cst_3 - b_ys_121
    b_dy_124 = b_y_117 * b_dy_123
    b_dy_125 = b_dy_124 + cst_3
    b_dy_126 = b_dy_122 * b_dy_125
    b_w_col_127 = tl.load(b_w_col_25, mask=m_d_10, other=cst_1)
    b_dh0_128 = b_dy_126 * b_w_col_127
    b_dh0_129 = tl.where(m_t_112, b_dh0_128, cst_1)
    b_dh0_130 = b_dh0_105 + b_dh0_129
    p_dh0_131 = (p_dh0_32 + p_dh0)
    tl.store(p_dh0_131, b_dh0_130, mask=m_d_10)
    return
