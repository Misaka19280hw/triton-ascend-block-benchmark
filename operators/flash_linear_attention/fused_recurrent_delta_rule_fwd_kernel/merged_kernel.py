"""Reconstructed from merged.ttir for gc072.

Specialized to spec.json and physical grid (4, 1, 32).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 a02178f8ef03a2a6e23b8acce80379ea95e9b56d7939fb7022761c1c099d9ce1
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def fused_recurrent_delta_rule_fwd_kernel(
    q,
    k,
    v,
    u,
    beta,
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
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    cst = tl.full((32,), 0.000000e+00, tl.float32)
    cst_0 = tl.full((128,), 0.000000e+00, tl.float32)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst_1 = tl.full((32, 128), 0.000000e+00, tl.float32)
    c16384_i32 = tl.full((), 16384, tl.int32)
    cst_2 = tl.full((32,), 1024, tl.int32)
    cst_3 = tl.full((128,), 1024, tl.int32)
    cst_4 = tl.full((1, 128), 128, tl.int32)
    mask_v = tl.full((32,), 128, tl.int32)
    mask_k = tl.full((128,), 128, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    adjRoot = tl.program_id(0)
    adjFactor = tl.full((), 4, tl.int32)
    v0 = adjRoot * adjFactor
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c8_i32
    v4 = v2 % c8_i32
    v5 = v3 * T
    all = T * c4_i32
    p_q = v5 * c8_i32
    p_q_5 = p_q + v4
    p_q_6 = p_q_5 * c128_i32
    p_q_7 = (q + p_q_6)
    p_q_8 = v1 * c128_i32
    p_q_9 = (p_q_7 + p_q_8)
    p_q_10 = tl.arange(0, 128)
    p_q_11 = tl.broadcast_to(p_q_9, (128,))
    p_q_12 = (p_q_11 + p_q_10)
    p_k = (k + p_q_6)
    p_k_13 = (p_k + p_q_8)
    p_k_14 = tl.broadcast_to(p_k_13, (128,))
    p_k_15 = (p_k_14 + p_q_10)
    p_v = (v + p_q_6)
    p_v_16 = v0 * c8_i32
    p_v_17 = (p_v + p_v_16)
    p_v_18 = tl.arange(0, 32)
    p_v_19 = tl.broadcast_to(p_v_17, (32,))
    p_v_20 = (p_v_19 + p_v_18)
    p_u = (u + p_q_6)
    p_u_21 = (p_u + p_v_16)
    p_u_22 = tl.broadcast_to(p_u_21, (32,))
    p_u_23 = (p_u_22 + p_v_18)
    p_beta = (beta + p_q)
    p_beta_24 = (p_beta + v4)
    p_o = v1 * all
    p_o_25 = p_o + v5
    p_o_26 = p_o_25 * c8_i32
    p_o_27 = p_o_26 + v4
    p_o_28 = p_o_27 * c128_i32
    p_o_29 = (o + p_o_28)
    p_o_30 = (p_o_29 + p_v_16)
    p_o_31 = tl.broadcast_to(p_o_30, (32,))
    p_o_32 = (p_o_31 + p_v_18)
    mask_k_33 = tl.broadcast_to(p_q_8, (128,))
    mask_k_34 = mask_k_33 + p_q_10
    mask_k_35 = mask_k_34 < mask_k
    mask_v_36 = tl.broadcast_to(p_v_16, (32,))
    mask_v_37 = mask_v_36 + p_v_18
    mask_v_38 = mask_v_37 < mask_v
    mask_h = tl.expand_dims(mask_k_35, 0)
    mask_h_39 = tl.expand_dims(mask_v_38, 1)
    mask_h_40 = tl.broadcast_to(mask_h, (32, 128))
    mask_h_41 = tl.broadcast_to(mask_h_39, (32, 128))
    mask_h_42 = mask_h_40 & mask_h_41
    p_h0 = v2 * c16384_i32
    p_h0_43 = (h0 + p_h0)
    p_h0_44 = tl.expand_dims(p_q_10, 0)
    p_h0_45 = tl.broadcast_to(p_q_8, (1, 128))
    p_h0_46 = p_h0_45 + p_h0_44
    p_h0_47 = p_h0_46 * cst_4
    p_h0_48 = tl.broadcast_to(p_h0_43, (1, 128))
    p_h0_49 = (p_h0_48 + p_h0_47)
    p_h0_50 = tl.expand_dims(p_v_18, 1)
    p_h0_51 = tl.broadcast_to(p_v_16, (32, 1))
    p_h0_52 = p_h0_51 + p_h0_50
    p_h0_53 = tl.broadcast_to(p_h0_49, (32, 128))
    p_h0_54 = tl.broadcast_to(p_h0_52, (32, 128))
    p_h0_55 = (p_h0_53 + p_h0_54)
    b_h = tl.load(p_h0_55, mask=mask_h_42, other=cst_1)
    b_h_56 = b_h + cst_1
    b_q = tl.broadcast_to(scale, (128,))
    p_q_62, p_k_63, p_v_64, p_u_65, p_beta_66, p_o_67, b_h_68 = p_q_12, p_k_15, p_v_20, p_u_23, p_beta_24, p_o_32, b_h_56
    for _ in tl.range(c0_i32, T, c1_i32):
        b_k = tl.load(p_k_63, mask=mask_k_35, other=cst_0)
        b_v = tl.load(p_v_64, mask=mask_v_38, other=cst)
        b_q_69 = tl.load(p_q_62, mask=mask_k_35, other=cst_0)
        b_q_70 = b_q_69 * b_q
        b_v_minus = tl.expand_dims(b_k, 0)
        b_v_minus_71 = tl.broadcast_to(b_v_minus, (32, 128))
        b_v_minus_72 = b_h_68 * b_v_minus_71
        b_v_minus_73 = tl.sum(b_v_minus_72, axis=1)
        b_v_74 = b_v - b_v_minus_73
        b_beta = tl.load(p_beta_66)
        tl.store(p_u_65, b_v_74, mask=mask_v_38)
        b_v_75 = tl.broadcast_to(b_beta, (32,))
        b_v_76 = b_v_74 * b_v_75
        b_h_77 = tl.expand_dims(b_v_76, 1)
        b_h_78 = tl.broadcast_to(b_h_77, (32, 128))
        b_h_79 = b_v_minus_71 * b_h_78
        b_h_80 = b_h_68 + b_h_79
        b_o = tl.expand_dims(b_q_70, 0)
        b_o_81 = tl.broadcast_to(b_o, (32, 128))
        b_o_82 = b_h_80 * b_o_81
        b_o_83 = tl.sum(b_o_82, axis=1)
        tl.store(p_o_67, b_o_83, mask=mask_v_38)
        p_q_84 = (p_q_62 + cst_3)
        p_k_85 = (p_k_63 + cst_3)
        p_o_86 = (p_o_67 + cst_2)
        p_v_87 = (p_v_64 + cst_2)
        p_u_88 = (p_u_65 + cst_2)
        p_beta_89 = (p_beta_66 + c8_i32)
        p_q_62, p_k_63, p_v_64, p_u_65, p_beta_66, p_o_67, b_h_68 = p_q_84, p_k_85, p_v_87, p_u_88, p_beta_89, p_o_86, b_h_80
    b_h_57_result0, b_h_57_result1, b_h_57_result2, b_h_57_result3, b_h_57_result4, b_h_57_result5, b_h_57_result6 = p_q_62, p_k_63, p_v_64, p_u_65, p_beta_66, p_o_67, b_h_68
    p_ht = (ht + p_h0)
    p_ht_58 = tl.broadcast_to(p_ht, (1, 128))
    p_ht_59 = (p_ht_58 + p_h0_47)
    p_ht_60 = tl.broadcast_to(p_ht_59, (32, 128))
    p_ht_61 = (p_ht_60 + p_h0_54)
    tl.store(p_ht_61, b_h_57_result6, mask=mask_h_42)
    return
