"""Reconstructed from merged.ttir for sg013_32_8_512_8.

Specialized to spec.json and physical grid (1, 32, 4).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 cbccc2701434d18d93e9b4eddca66ec28b108684550f6a96a99511c1e1a69bd2
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def fused_sigmoid_gating_delta_rule_update_npu_kernel(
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
    BHV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_KDA: tl.constexpr,
):
    c32768_i32 = tl.full((), 32768, tl.int32)
    cst = tl.full((512,), 0.000000e+00, tl.bfloat16)
    c4096_i32 = tl.full((), 4096, tl.int32)
    cst_0 = tl.full((8,), 0.000000e+00, tl.bfloat16)
    c1_i32 = tl.full((), 1, tl.int32)
    cst_1 = tl.full((), 1.000000e+00, tl.float32)
    cst_2 = tl.full((8, 512), 0.000000e+00, tl.float32)
    cst_3 = tl.full((8, 1), 512, tl.int32)
    cst_4 = tl.full((), 0.000000e+00, tl.float32)
    c2_i32 = tl.full((), 2, tl.int32)
    mask_v = tl.full((512,), 512, tl.int32)
    c512_i32 = tl.full((), 512, tl.int32)
    mask_k = tl.full((8,), 8, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    v0 = tl.program_id(0)
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v1 * T
    o_k = tl.arange(0, 8)
    mergedBV = tl.full((), 512, tl.int32)
    o_v = v0 * mergedBV
    o_v_5 = tl.arange(0, 512)
    o_v_6 = tl.broadcast_to(o_v, (512,))
    o_v_7 = o_v_6 + o_v_5
    mask_k_8 = o_k < mask_k
    mask_v_9 = o_v_7 < mask_v
    mask_h = tl.expand_dims(mask_k_8, 1)
    mask_h_10 = tl.expand_dims(mask_v_9, 0)
    mask_h_11 = tl.broadcast_to(mask_h, (8, 512))
    mask_h_12 = tl.broadcast_to(mask_h_10, (8, 512))
    mask_h_13 = mask_h_11 & mask_h_12
    i_hv = v2 * c2_i32
    p_q = v3 * c8_i32
    p_b = (b + p_q)
    p_a = (a + p_q)
    idx = (h0_indices + v1)
    softplus_x = cst_1 / softplus_beta
    b_q = tl.broadcast_to(scale, (8,))
    for i_bhv in tl.range(c0_i32, c2_i32, c1_i32):
        i_hv_14 = i_hv + i_bhv
        p_q_15 = p_q + i_hv_14
        p_q_16 = p_q_15 * c8_i32
        p_q_17 = (q + p_q_16)
        p_q_18 = tl.broadcast_to(p_q_17, (8,))
        p_q_19 = (p_q_18 + o_k)
        p_k = (k + p_q_16)
        p_k_20 = tl.broadcast_to(p_k, (8,))
        p_k_21 = (p_k_20 + o_k)
        p_v = p_q_15 * c512_i32
        p_v_22 = (v + p_v)
        p_v_23 = tl.broadcast_to(p_v_22, (512,))
        p_v_24 = (p_v_23 + o_v_7)
        p_b_25 = (p_b + i_hv_14)
        p_o = (o + p_v)
        p_o_26 = tl.broadcast_to(p_o, (512,))
        p_o_27 = (p_o_26 + o_v_7)
        p_A_log = (A_log + i_hv_14)
        p_a_28 = (p_a + i_hv_14)
        p_dt_bias = (dt_bias + i_hv_14)
        for i in tl.range(c0_i32, T, c1_i32):
            b_q_29 = i * c64_i32
            b_q_30 = tl.broadcast_to(b_q_29, (8,))
            b_q_31 = (p_q_19 + b_q_30)
            b_q_32 = tl.load(b_q_31, mask=mask_k_8, other=cst_0)
            b_q_33 = b_q_32.to(tl.float32)
            b_k = (p_k_21 + b_q_30)
            b_k_34 = tl.load(b_k, mask=mask_k_8, other=cst_0)
            b_k_35 = b_k_34.to(tl.float32)
            b_v = i * c4096_i32
            b_v_36 = tl.broadcast_to(b_v, (512,))
            b_v_37 = (p_v_24 + b_v_36)
            b_v_38 = tl.load(b_v_37, mask=mask_v_9, other=cst)
            b_v_39 = b_v_38.to(tl.float32)
            b_b = i * c8_i32
            b_b_40 = (p_b_25 + b_b)
            b_b_41 = tl.load(b_b_40)
            b_b_42 = b_b_41.to(tl.float32)
            b_A_log = tl.load(p_A_log)
            b_a = (p_a_28 + b_b)
            b_a_43 = tl.load(b_a)
            b_a_44 = b_a_43.to(tl.float32)
            b_dt_bias = tl.load(p_dt_bias)
            idx_45 = tl.load(idx)
            v4 = idx_45 >= c0_i32
            if v4:
                p_h0 = idx_45 * c32768_i32
                p_h0_74 = (h0_source + p_h0)
                p_h0_75 = i_hv_14 * c4096_i32
                p_h0_76 = (p_h0_74 + p_h0_75)
                p_h0_77 = tl.expand_dims(o_k, 1)
                p_h0_78 = p_h0_77 * cst_3
                p_h0_79 = tl.broadcast_to(p_h0_76, (8, 1))
                p_h0_80 = (p_h0_79 + p_h0_78)
                p_h0_81 = tl.expand_dims(o_v_7, 0)
                p_h0_82 = tl.broadcast_to(p_h0_80, (8, 512))
                p_h0_83 = tl.broadcast_to(p_h0_81, (8, 512))
                p_h0_84 = (p_h0_82 + p_h0_83)
                b_h_85 = tl.load(p_h0_84, mask=mask_h_13, other=cst_2)
                v5 = b_h_85
            else:
                v5 = cst_2
            x = b_a_44 + b_dt_bias
            beta_x = softplus_beta * x
            softplus_x_46 = beta_x <= softplus_threshold
            softplus_x_47 = tl.exp(beta_x)
            softplus_x_48 = softplus_x_47 + cst_1
            softplus_x_49 = tl.log(softplus_x_48)
            softplus_x_50 = softplus_x * softplus_x_49
            softplus_x_51 = tl.where(softplus_x_46, softplus_x_50, x)
            b_g = tl.exp(b_A_log)
            b_g_52 = cst_4 - b_g
            b_g_53 = b_g_52 * softplus_x_51
            b_beta = cst_4 - b_b_42
            b_beta_54 = tl.exp(b_beta)
            b_beta_55 = b_beta_54 + cst_1
            b_beta_56 = cst_1 / b_beta_55
            b_q_57 = b_q_33 * b_q
            b_h = tl.exp(b_g_53)
            b_h_58 = tl.broadcast_to(b_h, (8, 512))
            b_h_59 = v5 * b_h_58
            b_v_60 = tl.expand_dims(b_k_35, 1)
            b_v_61 = tl.broadcast_to(b_v_60, (8, 512))
            b_v_62 = b_h_59 * b_v_61
            b_v_63 = tl.sum(b_v_62, axis=0)
            b_v_64 = b_v_39 - b_v_63
            b_v_65 = tl.broadcast_to(b_beta_56, (512,))
            b_v_66 = b_v_64 * b_v_65
            b_h_67 = tl.expand_dims(b_v_66, 0)
            b_h_68 = tl.broadcast_to(b_h_67, (8, 512))
            b_h_69 = b_v_61 * b_h_68
            b_h_70 = b_h_59 + b_h_69
            b_o = tl.expand_dims(b_q_57, 1)
            b_o_71 = tl.broadcast_to(b_o, (8, 512))
            b_o_72 = b_h_70 * b_o_71
            b_o_73 = tl.sum(b_o_72, axis=0)
            if v4:
                p_h0__r1 = idx_45 * c32768_i32
                p_h0_74__r1 = (h0_source + p_h0__r1)
                p_h0_75__r1 = i_hv_14 * c4096_i32
                p_h0_76__r1 = (p_h0_74__r1 + p_h0_75__r1)
                p_h0_77__r1 = tl.expand_dims(o_k, 1)
                p_h0_78__r1 = p_h0_77__r1 * cst_3
                p_h0_79__r1 = tl.broadcast_to(p_h0_76__r1, (8, 1))
                p_h0_80__r1 = (p_h0_79__r1 + p_h0_78__r1)
                p_h0_81__r1 = tl.expand_dims(o_v_7, 0)
                p_h0_82__r1 = tl.broadcast_to(p_h0_80__r1, (8, 512))
                p_h0_83__r1 = tl.broadcast_to(p_h0_81__r1, (8, 512))
                p_h0_84__r1 = (p_h0_82__r1 + p_h0_83__r1)
                tl.store(p_h0_84__r1, b_h_70, mask=mask_h_13)
            v6 = (p_o_27 + b_v_36)
            v7 = b_o_73.to(tl.bfloat16)
            tl.store(v6, v7, mask=mask_v_9)
    return
