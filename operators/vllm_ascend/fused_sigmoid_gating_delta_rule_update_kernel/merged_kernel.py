"""Reconstructed from merged.ttir for vl016_32_8_512_8.

Specialized to spec.json and physical grid (1, 1, 256).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 2581ddc275ea1e7c700dea2b4e8a958f8d1b78f9a4ca1078166246674583cc62
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def fused_sigmoid_gating_delta_rule_update_kernel(
    A_log,
    a,
    dt_bias,
    softplus_beta,
    softplus_threshold,
    q,
    k,
    v,
    b,
    o,
    h0_source,
    h0_indices,
    cu_seqlens,
    scale,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    cst = tl.full((8, 512), 0.000000e+00, tl.float32)
    cst_0 = tl.full((512,), 0.000000e+00, tl.bfloat16)
    c4096_i64 = tl.full((), 4096, tl.int64)
    cst_1 = tl.full((8,), 0.000000e+00, tl.bfloat16)
    c32_i64 = tl.full((), 32, tl.int64)
    c1_i64 = tl.full((), 1, tl.int64)
    c0_i64 = tl.full((), 0, tl.int64)
    temp1 = tl.full((8, 512), 0.000000e+00, tl.bfloat16)
    c4096_i32 = tl.full((), 4096, tl.int32)
    c32768_i32 = tl.full((), 32768, tl.int32)
    cst_2 = tl.full((), 0.000000e+00, tl.float32)
    cst_3 = tl.full((), 1.000000e+00, tl.float32)
    cst_4 = tl.full((8, 1), 512, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    mask_v = tl.full((512,), 512, tl.int32)
    mask_k = tl.full((8,), 8, tl.int32)
    c512_i64 = tl.full((), 512, tl.int64)
    c8_i64 = tl.full((), 8, tl.int64)
    c4_i64 = tl.full((), 4, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c2_i32 = tl.full((), 2, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    v0 = tl.program_id(0)
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c8_i32
    v4 = v2 % c8_i32
    i_h = v4 // c2_i32
    v5 = (cu_seqlens + v3)
    v6 = tl.load(v5)
    v7 = v6.to(tl.int64)
    v8 = (v5 + c1_i32)
    v9 = tl.load(v8)
    v10 = v9.to(tl.int64)
    T_5 = v10 - v7
    o_k = v0 * c8_i32
    o_k_6 = tl.arange(0, 8)
    o_k_7 = tl.broadcast_to(o_k, (8,))
    o_k_8 = o_k_7 + o_k_6
    mergedBV = tl.full((), 512, tl.int32)
    o_v = v1 * mergedBV
    o_v_9 = tl.arange(0, 512)
    o_v_10 = tl.broadcast_to(o_v, (512,))
    o_v_11 = o_v_10 + o_v_9
    p_q = v7 * c4_i64
    p_q_12 = i_h.to(tl.int64)
    p_q_13 = p_q + p_q_12
    p_q_14 = p_q_13 * c8_i64
    p_q_15 = (q + p_q_14)
    p_q_16 = tl.broadcast_to(p_q_15, (8,))
    p_q_17 = (p_q_16 + o_k_8)
    p_k = (k + p_q_14)
    p_k_18 = tl.broadcast_to(p_k, (8,))
    p_k_19 = (p_k_18 + o_k_8)
    p_v = v7 * c8_i64
    p_v_20 = v4.to(tl.int64)
    p_v_21 = p_v + p_v_20
    p_v_22 = p_v_21 * c512_i64
    p_v_23 = (v + p_v_22)
    p_v_24 = tl.broadcast_to(p_v_23, (512,))
    p_v_25 = (p_v_24 + o_v_11)
    p_b = (b + p_v)
    p_b_26 = (p_b + v4)
    p_o = v0 * T
    p_o_27 = p_o.to(tl.int64)
    p_o_28 = p_o_27 + v7
    p_o_29 = p_o_28 * c8_i64
    p_o_30 = p_o_29 + p_v_20
    p_o_31 = p_o_30 * c512_i64
    p_o_32 = (o + p_o_31)
    p_o_33 = tl.broadcast_to(p_o_32, (512,))
    p_o_34 = (p_o_33 + o_v_11)
    p_A_log = (A_log + v4)
    p_a = (a + p_v)
    p_a_35 = (p_a + v4)
    p_dt_bias = (dt_bias + v4)
    mask_k_36 = o_k_8 < mask_k
    mask_v_37 = o_v_11 < mask_v
    mask_h = tl.expand_dims(mask_k_36, 1)
    mask_h_38 = tl.expand_dims(mask_v_37, 0)
    mask_h_39 = tl.broadcast_to(mask_h, (8, 512))
    mask_h_40 = tl.broadcast_to(mask_h_38, (8, 512))
    mask_h_41 = mask_h_39 & mask_h_40
    idx = (h0_indices + v3)
    idx_42 = tl.load(idx)
    tmp0 = idx_42 < c0_i32
    tmp0_43 = tl.where(tmp0, c0_i32, idx_42)
    p_h0 = tmp0_43 * c32768_i32
    p_h0_44 = (h0_source + p_h0)
    p_h0_45 = v4 * c4096_i32
    p_h0_46 = (p_h0_44 + p_h0_45)
    p_h0_47 = tl.expand_dims(o_k_8, 1)
    p_h0_48 = p_h0_47 * cst_4
    p_h0_49 = tl.broadcast_to(p_h0_46, (8, 1))
    p_h0_50 = (p_h0_49 + p_h0_48)
    p_h0_51 = tl.expand_dims(o_v_11, 0)
    p_h0_52 = tl.broadcast_to(p_h0_50, (8, 512))
    p_h0_53 = tl.broadcast_to(p_h0_51, (8, 512))
    p_h0_54 = (p_h0_52 + p_h0_53)
    temp1_55 = tl.load(p_h0_54, mask=mask_h_41, other=temp1)
    temp1_56 = temp1_55.to(tl.float32)
    value0 = tl.broadcast_to(tmp0, (8, 512))
    value0_57 = tl.where(value0, cst, temp1_56)
    b_h = value0_57 + cst
    softplus_x = cst_3 / softplus_beta
    b_q = tl.broadcast_to(scale, (8,))
    b_h_60 = b_h
    for i in tl.range(c0_i64, T_5, c1_i64):
        b_q_61 = i * c32_i64
        b_q_62 = tl.broadcast_to(b_q_61, (8,))
        b_q_63 = (p_q_17 + b_q_62)
        b_q_64 = tl.load(b_q_63, mask=mask_k_36, other=cst_1)
        b_q_65 = b_q_64.to(tl.float32)
        b_k = (p_k_19 + b_q_62)
        b_k_66 = tl.load(b_k, mask=mask_k_36, other=cst_1)
        b_k_67 = b_k_66.to(tl.float32)
        b_v = i * c4096_i64
        b_v_68 = tl.broadcast_to(b_v, (512,))
        b_v_69 = (p_v_25 + b_v_68)
        b_v_70 = tl.load(b_v_69, mask=mask_v_37, other=cst_0)
        b_v_71 = b_v_70.to(tl.float32)
        b_b = i * c8_i64
        b_b_72 = (p_b_26 + b_b)
        b_b_73 = tl.load(b_b_72)
        b_b_74 = b_b_73.to(tl.float32)
        b_A_log = tl.load(p_A_log)
        b_A_log_75 = b_A_log.to(tl.float32)
        b_a = (p_a_35 + b_b)
        b_a_76 = tl.load(b_a)
        b_a_77 = b_a_76.to(tl.float32)
        b_dt_bias = tl.load(p_dt_bias)
        b_dt_bias_78 = b_dt_bias.to(tl.float32)
        x = b_a_77 + b_dt_bias_78
        beta_x = softplus_beta * x
        softplus_x_79 = beta_x <= softplus_threshold
        softplus_x_80 = tl.exp(beta_x)
        softplus_x_81 = softplus_x_80 + cst_3
        softplus_x_82 = tl.log(softplus_x_81)
        softplus_x_83 = softplus_x * softplus_x_82
        softplus_x_84 = tl.where(softplus_x_79, softplus_x_83, x)
        b_g = tl.exp(b_A_log_75)
        b_g_85 = cst_2 - b_g
        b_g_86 = b_g_85 * softplus_x_84
        b_beta = cst_2 - b_b_74
        b_beta_87 = tl.exp(b_beta)
        b_beta_88 = b_beta_87 + cst_3
        b_beta_89 = cst_3 / b_beta_88
        b_q_90 = b_q_65 * b_q
        b_h_91 = tl.exp(b_g_86)
        b_h_92 = tl.broadcast_to(b_h_91, (8, 512))
        b_h_93 = b_h_60 * b_h_92
        b_v_94 = tl.expand_dims(b_k_67, 1)
        b_v_95 = tl.broadcast_to(b_v_94, (8, 512))
        b_v_96 = b_h_93 * b_v_95
        b_v_97 = tl.sum(b_v_96, axis=0)
        b_v_98 = b_v_71 - b_v_97
        b_v_99 = tl.broadcast_to(b_beta_89, (512,))
        b_v_100 = b_v_98 * b_v_99
        b_h_101 = tl.expand_dims(b_v_100, 0)
        b_h_102 = tl.broadcast_to(b_h_101, (8, 512))
        b_h_103 = b_v_95 * b_h_102
        b_h_104 = b_h_93 + b_h_103
        b_o = tl.expand_dims(b_q_90, 1)
        b_o_105 = tl.broadcast_to(b_o, (8, 512))
        b_o_106 = b_h_104 * b_o_105
        b_o_107 = tl.sum(b_o_106, axis=0)
        v12 = (p_o_34 + b_v_68)
        v13 = b_o_107.to(tl.bfloat16)
        tl.store(v12, v13, mask=mask_v_37)
        b_h_60 = b_h_104
    b_h_58 = b_h_60
    idx_59 = tl.load(idx)
    v11 = idx_59 >= c0_i32
    if v11:
        p_h0_60 = idx_59 * c32768_i32
        p_h0_61 = (h0_source + p_h0_60)
        p_h0_62 = (p_h0_61 + p_h0_45)
        p_h0_63 = tl.broadcast_to(p_h0_62, (8, 1))
        p_h0_64 = (p_h0_63 + p_h0_48)
        p_h0_65 = tl.broadcast_to(p_h0_64, (8, 512))
        p_h0_66 = (p_h0_65 + p_h0_53)
        v12__r1 = b_h_58.to(tl.bfloat16)
        tl.store(p_h0_66, v12__r1, mask=mask_h_41)
    return
