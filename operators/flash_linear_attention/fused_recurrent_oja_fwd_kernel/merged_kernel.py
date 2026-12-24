"""Reconstructed from merged.ttir for gc080.

Specialized to spec.json and physical grid (1, 112, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 4ae880a1ea7076796e66842a61c35901819e81630091f40c9862d3130f824bc1
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def fused_recurrent_oja_fwd_kernel(
    q,
    k,
    v,
    gv,
    beta,
    o,
    h0,
    ht,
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
    USE_GV: tl.constexpr,
    USE_Q_L2NORM: tl.constexpr,
    USE_K_L2NORM: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    cst = tl.full((8,), 0.000000e+00, tl.float32)
    cst_0 = tl.full((8,), 0.000000e+00, tl.bfloat16)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst_1 = tl.full((8, 8), 0.000000e+00, tl.float32)
    c64_i32 = tl.full((), 64, tl.int32)
    cst_2 = tl.full((8,), 64, tl.int32)
    cst_3 = tl.full((8, 1), 8, tl.int32)
    cst_4 = tl.full((8,), 8, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    v0 = tl.program_id(0)
    lpPid = tl.program_id(1)
    lpFactor = tl.full((), 8, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 8)
    lp1 = tl.broadcast_to(lpBase, (8,))
    v1 = lp1 + lpOffsets
    lp2 = tl.broadcast_to(c8_i32, (8,))
    v2 = v1 // lp2
    lp3 = tl.broadcast_to(c8_i32, (8,))
    v3 = v1 % lp3
    lp4 = tl.broadcast_to(T, (8,))
    v4 = v2 * lp4
    o_k = tl.arange(0, 8)
    o_v = v0 * c8_i32
    o_v_5 = tl.broadcast_to(o_v, (8,))
    o_v_6 = o_v_5 + o_k
    lp5 = tl.broadcast_to(c8_i32, (8,))
    p_q = v4 * lp5
    p_q_7 = p_q + v3
    lp6 = tl.broadcast_to(c8_i32, (8,))
    p_q_8 = p_q_7 * lp6
    lp7 = tl.broadcast_to(q, (8,))
    p_q_9 = (lp7 + p_q_8)
    lp8 = tl.expand_dims(p_q_9, 1)
    p_q_10 = tl.broadcast_to(lp8, (8, 8))
    lp10 = tl.expand_dims(o_k, 0)
    lp9 = tl.broadcast_to(lp10, (8, 8))
    p_q_11 = (p_q_10 + lp9)
    lp11 = tl.broadcast_to(k, (8,))
    p_k = (lp11 + p_q_8)
    lp12 = tl.expand_dims(p_k, 1)
    p_k_12 = tl.broadcast_to(lp12, (8, 8))
    lp14 = tl.expand_dims(o_k, 0)
    lp13 = tl.broadcast_to(lp14, (8, 8))
    p_k_13 = (p_k_12 + lp13)
    lp15 = tl.broadcast_to(v, (8,))
    p_v = (lp15 + p_q_8)
    lp16 = tl.expand_dims(p_v, 1)
    p_v_14 = tl.broadcast_to(lp16, (8, 8))
    lp18 = tl.expand_dims(o_v_6, 0)
    lp17 = tl.broadcast_to(lp18, (8, 8))
    p_v_15 = (p_v_14 + lp17)
    lp19 = tl.broadcast_to(gv, (8,))
    p_gv = (lp19 + p_q_8)
    lp20 = tl.expand_dims(p_gv, 1)
    p_gv_16 = tl.broadcast_to(lp20, (8, 8))
    lp22 = tl.expand_dims(o_v_6, 0)
    lp21 = tl.broadcast_to(lp22, (8, 8))
    p_gv_17 = (p_gv_16 + lp21)
    lp23 = tl.broadcast_to(beta, (8,))
    p_beta = (lp23 + p_q)
    p_beta_18 = (p_beta + v3)
    lp24 = tl.broadcast_to(o, (8,))
    p_o = (lp24 + p_q_8)
    lp25 = tl.expand_dims(p_o, 1)
    p_o_19 = tl.broadcast_to(lp25, (8, 8))
    lp27 = tl.expand_dims(o_v_6, 0)
    lp26 = tl.broadcast_to(lp27, (8, 8))
    p_o_20 = (p_o_19 + lp26)
    mask_k = o_k < cst_4
    mask_v = o_v_6 < cst_4
    mask_h = tl.expand_dims(mask_k, 1)
    mask_h_21 = tl.expand_dims(mask_v, 0)
    mask_h_22 = tl.broadcast_to(mask_h, (8, 8))
    mask_h_23 = tl.broadcast_to(mask_h_21, (8, 8))
    mask_h_24 = mask_h_22 & mask_h_23
    lp28 = tl.broadcast_to(c64_i32, (8,))
    p_h0 = v1 * lp28
    lp29 = tl.broadcast_to(h0, (8,))
    p_h0_25 = (lp29 + p_h0)
    p_h0_26 = tl.expand_dims(o_k, 1)
    p_h0_27 = p_h0_26 * cst_3
    lp30 = tl.expand_dims(p_h0_25, 1)
    lp31 = tl.expand_dims(lp30, 2)
    p_h0_28 = tl.broadcast_to(lp31, (8, 8, 1))
    lp33 = tl.expand_dims(p_h0_27, 0)
    lp32 = tl.broadcast_to(lp33, (8, 8, 1))
    p_h0_29 = (p_h0_28 + lp32)
    p_h0_30 = tl.expand_dims(o_v_6, 0)
    p_h0_31 = tl.broadcast_to(p_h0_29, (8, 8, 8))
    p_h0_32 = tl.broadcast_to(p_h0_30, (8, 8))
    lp35 = tl.expand_dims(p_h0_32, 0)
    lp34 = tl.broadcast_to(lp35, (8, 8, 8))
    p_h0_33 = (p_h0_31 + lp34)
    lp37 = tl.expand_dims(mask_h_24, 0)
    lp36 = tl.broadcast_to(lp37, (8, 8, 8))
    lp39 = tl.expand_dims(cst_1, 0)
    lp38 = tl.broadcast_to(lp39, (8, 8, 8))
    b_h = tl.load(p_h0_33, mask=lp36, other=lp38)
    lp41 = tl.expand_dims(cst_1, 0)
    lp40 = tl.broadcast_to(lp41, (8, 8, 8))
    b_h_34 = b_h + lp40
    b_q = tl.broadcast_to(scale, (8,))
    p_q_40, p_k_41, p_v_42, p_gv_43, p_beta_44, p_o_45, b_h_46 = p_q_11, p_k_13, p_v_15, p_gv_17, p_beta_18, p_o_20, b_h_34
    for _ in tl.range(c0_i32, T, c1_i32):
        lp43 = tl.expand_dims(mask_k, 0)
        lp42 = tl.broadcast_to(lp43, (8, 8))
        lp45 = tl.expand_dims(cst_0, 0)
        lp44 = tl.broadcast_to(lp45, (8, 8))
        b_q_47 = tl.load(p_q_40, mask=lp42, other=lp44)
        b_q_48 = b_q_47.to(tl.float32)
        lp47 = tl.expand_dims(mask_k, 0)
        lp46 = tl.broadcast_to(lp47, (8, 8))
        lp49 = tl.expand_dims(cst_0, 0)
        lp48 = tl.broadcast_to(lp49, (8, 8))
        b_k = tl.load(p_k_41, mask=lp46, other=lp48)
        b_k_49 = b_k.to(tl.float32)
        lp51 = tl.expand_dims(mask_v, 0)
        lp50 = tl.broadcast_to(lp51, (8, 8))
        lp53 = tl.expand_dims(cst_0, 0)
        lp52 = tl.broadcast_to(lp53, (8, 8))
        b_v = tl.load(p_v_42, mask=lp50, other=lp52)
        b_v_50 = b_v.to(tl.float32)
        lp55 = tl.expand_dims(b_q, 0)
        lp54 = tl.broadcast_to(lp55, (8, 8))
        b_q_51 = b_q_48 * lp54
        b_beta = tl.load(p_beta_44)
        b_beta_52 = b_beta.to(tl.float32)
        lp57 = tl.expand_dims(mask_v, 0)
        lp56 = tl.broadcast_to(lp57, (8, 8))
        lp59 = tl.expand_dims(cst, 0)
        lp58 = tl.broadcast_to(lp59, (8, 8))
        b_gv = tl.load(p_gv_43, mask=lp56, other=lp58)
        b_h_53 = tl.expand_dims(b_gv, 1)
        b_h_54 = tl.exp(b_h_53)
        b_h_55 = tl.broadcast_to(b_h_54, (8, 8, 8))
        b_h_56 = b_h_46 * b_h_55
        b_k_57 = tl.expand_dims(b_v_50, 1)
        b_k_58 = tl.broadcast_to(b_k_57, (8, 8, 8))
        b_k_59 = b_h_56 * b_k_58
        b_k_60 = tl.sum(b_k_59, axis=2)
        b_k_61 = b_k_49 - b_k_60
        lp60 = tl.expand_dims(b_beta_52, 1)
        b_k_62 = tl.broadcast_to(lp60, (8, 8))
        b_k_63 = b_k_62 * b_k_61
        b_h_64 = tl.expand_dims(b_k_63, 2)
        b_h_65 = tl.broadcast_to(b_h_64, (8, 8, 8))
        b_h_66 = b_h_65 * b_k_58
        b_h_67 = b_h_56 + b_h_66
        b_o = tl.expand_dims(b_q_51, 2)
        b_o_68 = tl.broadcast_to(b_o, (8, 8, 8))
        b_o_69 = b_h_67 * b_o_68
        b_o_70 = tl.sum(b_o_69, axis=1)
        v5 = b_o_70.to(tl.bfloat16)
        lp62 = tl.expand_dims(mask_v, 0)
        lp61 = tl.broadcast_to(lp62, (8, 8))
        tl.store(p_o_45, v5, mask=lp61)
        lp64 = tl.expand_dims(cst_2, 0)
        lp63 = tl.broadcast_to(lp64, (8, 8))
        p_q_71 = (p_q_40 + lp63)
        lp66 = tl.expand_dims(cst_2, 0)
        lp65 = tl.broadcast_to(lp66, (8, 8))
        p_k_72 = (p_k_41 + lp65)
        lp68 = tl.expand_dims(cst_2, 0)
        lp67 = tl.broadcast_to(lp68, (8, 8))
        p_v_73 = (p_v_42 + lp67)
        lp70 = tl.expand_dims(cst_2, 0)
        lp69 = tl.broadcast_to(lp70, (8, 8))
        p_gv_74 = (p_gv_43 + lp69)
        lp71 = tl.broadcast_to(c8_i32, (8,))
        p_beta_75 = (p_beta_44 + lp71)
        lp73 = tl.expand_dims(cst_2, 0)
        lp72 = tl.broadcast_to(lp73, (8, 8))
        p_o_76 = (p_o_45 + lp72)
        p_q_40, p_k_41, p_v_42, p_gv_43, p_beta_44, p_o_45, b_h_46 = p_q_71, p_k_72, p_v_73, p_gv_74, p_beta_75, p_o_76, b_h_67
    b_h_35_result0, b_h_35_result1, b_h_35_result2, b_h_35_result3, b_h_35_result4, b_h_35_result5, b_h_35_result6 = p_q_40, p_k_41, p_v_42, p_gv_43, p_beta_44, p_o_45, b_h_46
    lp74 = tl.broadcast_to(ht, (8,))
    p_ht = (lp74 + p_h0)
    lp75 = tl.expand_dims(p_ht, 1)
    lp76 = tl.expand_dims(lp75, 2)
    p_ht_36 = tl.broadcast_to(lp76, (8, 8, 1))
    lp78 = tl.expand_dims(p_h0_27, 0)
    lp77 = tl.broadcast_to(lp78, (8, 8, 1))
    p_ht_37 = (p_ht_36 + lp77)
    p_ht_38 = tl.broadcast_to(p_ht_37, (8, 8, 8))
    lp80 = tl.expand_dims(p_h0_32, 0)
    lp79 = tl.broadcast_to(lp80, (8, 8, 8))
    p_ht_39 = (p_ht_38 + lp79)
    lp82 = tl.expand_dims(mask_h_24, 0)
    lp81 = tl.broadcast_to(lp82, (8, 8, 8))
    tl.store(p_ht_39, b_h_35_result6, mask=lp81)
    return
