"""Reconstructed from merged.ttir for gc071.

Specialized to spec.json and physical grid (1, 1, 28).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 eb091253715faa7115a9e8967d92ab5a637fcc34f795b672c386ec070b345d73
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def fused_recurrent_delta_rule_bwd_kernel(
    q,
    k,
    v,
    beta,
    h0,
    dh0,
    dht,
    do,
    dq,
    dk,
    dv,
    db,
    cu_seqlens,
    scale,
    B: tl.constexpr,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NK: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    c_neg16_i32 = tl.full((), -16, tl.int32)
    cst = tl.full((8,), -128, tl.int32)
    cst_0 = tl.full((8,), 0.000000e+00, tl.float16)
    c0_i32 = tl.full((), 0, tl.int32)
    cst_1 = tl.full((8, 8), 0.000000e+00, tl.float32)
    c64_i32 = tl.full((), 64, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    cst_2 = tl.full((8,), 128, tl.int32)
    cst_3 = tl.full((8, 1), 8, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    cst_4 = tl.full((8,), 8, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    c28_i32 = tl.full((), 28, tl.int32)
    c16_i32 = tl.full((), 16, tl.int32)
    v0 = tl.program_id(0)
    v1 = tl.program_id(1)
    lpPid = tl.program_id(2)
    lpFactor = tl.full((), 16, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 16)
    lp1 = tl.broadcast_to(lpBase, (16,))
    v2 = lp1 + lpOffsets
    lp2 = tl.broadcast_to(c16_i32, (16,))
    v3 = v2 // lp2
    lp3 = tl.broadcast_to(c16_i32, (16,))
    v4 = v2 % lp3
    lp4 = tl.broadcast_to(T, (16,))
    v5 = v3 * lp4
    all = T * c28_i32
    mask_k = v1 * c8_i32
    mask_k_5 = tl.arange(0, 8)
    mask_k_6 = tl.broadcast_to(mask_k, (8,))
    mask_k_7 = mask_k_6 + mask_k_5
    mask_k_8 = mask_k_7 < cst_4
    mask_v = v0 * c8_i32
    mask_v_9 = tl.broadcast_to(mask_v, (8,))
    mask_v_10 = mask_v_9 + mask_k_5
    mask_v_11 = mask_v_10 < cst_4
    lp5 = tl.broadcast_to(c16_i32, (16,))
    p_q = v5 * lp5
    p_q_12 = p_q + v4
    lp6 = tl.broadcast_to(c8_i32, (16,))
    p_q_13 = p_q_12 * lp6
    lp7 = tl.broadcast_to(q, (16,))
    p_q_14 = (lp7 + p_q_13)
    lp8 = tl.broadcast_to(mask_k, (16,))
    p_q_15 = (p_q_14 + lp8)
    lp9 = tl.expand_dims(p_q_15, 1)
    p_q_16 = tl.broadcast_to(lp9, (16, 8))
    lp11 = tl.expand_dims(mask_k_5, 0)
    lp10 = tl.broadcast_to(lp11, (16, 8))
    p_q_17 = (p_q_16 + lp10)
    p_q_18 = T - c1_i32
    p_q_19 = p_q_18 * c128_i32
    p_q_20 = tl.broadcast_to(p_q_19, (8,))
    lp13 = tl.expand_dims(p_q_20, 0)
    lp12 = tl.broadcast_to(lp13, (16, 8))
    p_q_21 = (p_q_17 + lp12)
    lp14 = tl.broadcast_to(k, (16,))
    p_k = (lp14 + p_q_13)
    lp15 = tl.broadcast_to(mask_k, (16,))
    p_k_22 = (p_k + lp15)
    lp16 = tl.expand_dims(p_k_22, 1)
    p_k_23 = tl.broadcast_to(lp16, (16, 8))
    lp18 = tl.expand_dims(mask_k_5, 0)
    lp17 = tl.broadcast_to(lp18, (16, 8))
    p_k_24 = (p_k_23 + lp17)
    lp20 = tl.expand_dims(p_q_20, 0)
    lp19 = tl.broadcast_to(lp20, (16, 8))
    p_k_25 = (p_k_24 + lp19)
    lp21 = tl.broadcast_to(v, (16,))
    p_v = (lp21 + p_q_13)
    lp22 = tl.broadcast_to(mask_v, (16,))
    p_v_26 = (p_v + lp22)
    lp23 = tl.expand_dims(p_v_26, 1)
    p_v_27 = tl.broadcast_to(lp23, (16, 8))
    lp25 = tl.expand_dims(mask_k_5, 0)
    lp24 = tl.broadcast_to(lp25, (16, 8))
    p_v_28 = (p_v_27 + lp24)
    lp27 = tl.expand_dims(p_q_20, 0)
    lp26 = tl.broadcast_to(lp27, (16, 8))
    p_v_29 = (p_v_28 + lp26)
    lp28 = tl.broadcast_to(do, (16,))
    p_do = (lp28 + p_q_13)
    lp29 = tl.broadcast_to(mask_v, (16,))
    p_do_30 = (p_do + lp29)
    lp30 = tl.expand_dims(p_do_30, 1)
    p_do_31 = tl.broadcast_to(lp30, (16, 8))
    lp32 = tl.expand_dims(mask_k_5, 0)
    lp31 = tl.broadcast_to(lp32, (16, 8))
    p_do_32 = (p_do_31 + lp31)
    lp34 = tl.expand_dims(p_q_20, 0)
    lp33 = tl.broadcast_to(lp34, (16, 8))
    p_do_33 = (p_do_32 + lp33)
    p_dk = v0 * all
    lp35 = tl.broadcast_to(p_dk, (16,))
    p_dk_34 = lp35 + v5
    lp36 = tl.broadcast_to(c16_i32, (16,))
    p_dk_35 = p_dk_34 * lp36
    p_dk_36 = p_dk_35 + v4
    lp37 = tl.broadcast_to(c8_i32, (16,))
    p_dk_37 = p_dk_36 * lp37
    lp38 = tl.broadcast_to(dk, (16,))
    p_dk_38 = (lp38 + p_dk_37)
    lp39 = tl.broadcast_to(mask_k, (16,))
    p_dk_39 = (p_dk_38 + lp39)
    lp40 = tl.expand_dims(p_dk_39, 1)
    p_dk_40 = tl.broadcast_to(lp40, (16, 8))
    lp42 = tl.expand_dims(mask_k_5, 0)
    lp41 = tl.broadcast_to(lp42, (16, 8))
    p_dk_41 = (p_dk_40 + lp41)
    lp44 = tl.expand_dims(p_q_20, 0)
    lp43 = tl.broadcast_to(lp44, (16, 8))
    p_dk_42 = (p_dk_41 + lp43)
    p_dv = v1 * all
    lp45 = tl.broadcast_to(p_dv, (16,))
    p_dv_43 = lp45 + v5
    lp46 = tl.broadcast_to(c16_i32, (16,))
    p_dv_44 = p_dv_43 * lp46
    p_dv_45 = p_dv_44 + v4
    lp47 = tl.broadcast_to(c8_i32, (16,))
    p_dv_46 = p_dv_45 * lp47
    lp48 = tl.broadcast_to(dv, (16,))
    p_dv_47 = (lp48 + p_dv_46)
    lp49 = tl.broadcast_to(mask_v, (16,))
    p_dv_48 = (p_dv_47 + lp49)
    lp50 = tl.expand_dims(p_dv_48, 1)
    p_dv_49 = tl.broadcast_to(lp50, (16, 8))
    lp52 = tl.expand_dims(mask_k_5, 0)
    lp51 = tl.broadcast_to(lp52, (16, 8))
    p_dv_50 = (p_dv_49 + lp51)
    lp54 = tl.expand_dims(p_q_20, 0)
    lp53 = tl.broadcast_to(lp54, (16, 8))
    p_dv_51 = (p_dv_50 + lp53)
    lp55 = tl.broadcast_to(T, (16,))
    p_beta = v5 + lp55
    lp56 = tl.broadcast_to(c1_i32, (16,))
    p_beta_52 = p_beta - lp56
    lp57 = tl.broadcast_to(c16_i32, (16,))
    p_beta_53 = p_beta_52 * lp57
    lp58 = tl.broadcast_to(beta, (16,))
    p_beta_54 = (lp58 + p_beta_53)
    p_beta_55 = (p_beta_54 + v4)
    lp59 = tl.broadcast_to(T, (16,))
    p_dbeta = p_dk_34 + lp59
    lp60 = tl.broadcast_to(c1_i32, (16,))
    p_dbeta_56 = p_dbeta - lp60
    lp61 = tl.broadcast_to(c16_i32, (16,))
    p_dbeta_57 = p_dbeta_56 * lp61
    lp62 = tl.broadcast_to(db, (16,))
    p_dbeta_58 = (lp62 + p_dbeta_57)
    p_dbeta_59 = (p_dbeta_58 + v4)
    lp63 = tl.broadcast_to(c64_i32, (16,))
    p_ht = v2 * lp63
    lp64 = tl.broadcast_to(dht, (16,))
    p_ht_60 = (lp64 + p_ht)
    p_ht_61 = tl.expand_dims(mask_k_5, 1)
    p_ht_62 = tl.broadcast_to(mask_k, (8, 1))
    p_ht_63 = p_ht_62 + p_ht_61
    p_ht_64 = p_ht_63 * cst_3
    lp65 = tl.expand_dims(p_ht_60, 1)
    lp66 = tl.expand_dims(lp65, 2)
    p_ht_65 = tl.broadcast_to(lp66, (16, 8, 1))
    lp68 = tl.expand_dims(p_ht_64, 0)
    lp67 = tl.broadcast_to(lp68, (16, 8, 1))
    p_ht_66 = (p_ht_65 + lp67)
    p_ht_67 = tl.expand_dims(mask_k_5, 0)
    p_ht_68 = tl.broadcast_to(mask_v, (1, 8))
    p_ht_69 = p_ht_68 + p_ht_67
    p_ht_70 = tl.broadcast_to(p_ht_66, (16, 8, 8))
    p_ht_71 = tl.broadcast_to(p_ht_69, (8, 8))
    lp70 = tl.expand_dims(p_ht_71, 0)
    lp69 = tl.broadcast_to(lp70, (16, 8, 8))
    p_ht_72 = (p_ht_70 + lp69)
    b_dh = tl.expand_dims(mask_k_8, 1)
    b_dh_73 = tl.expand_dims(mask_v_11, 0)
    b_dh_74 = tl.broadcast_to(b_dh, (8, 8))
    b_dh_75 = tl.broadcast_to(b_dh_73, (8, 8))
    b_dh_76 = b_dh_74 & b_dh_75
    lp72 = tl.expand_dims(b_dh_76, 0)
    lp71 = tl.broadcast_to(lp72, (16, 8, 8))
    lp74 = tl.expand_dims(cst_1, 0)
    lp73 = tl.broadcast_to(lp74, (16, 8, 8))
    b_dh_77 = tl.load(p_ht_72, mask=lp71, other=lp73)
    lp76 = tl.expand_dims(cst_1, 0)
    lp75 = tl.broadcast_to(lp76, (16, 8, 8))
    b_dh_78 = b_dh_77 + lp75
    b_q = tl.broadcast_to(scale, (8,))
    p_q_95, p_k_96, p_v_97, p_do_98, p_dk_99, p_dv_100, p_beta_101, p_dbeta_102, b_dh_103 = p_q_21, p_k_25, p_v_29, p_do_33, p_dk_42, p_dv_51, p_beta_55, p_dbeta_59, b_dh_78
    for _ in tl.range(c0_i32, T, c1_i32):
        lp78 = tl.expand_dims(mask_k_8, 0)
        lp77 = tl.broadcast_to(lp78, (16, 8))
        lp80 = tl.expand_dims(cst_0, 0)
        lp79 = tl.broadcast_to(lp80, (16, 8))
        b_q_104 = tl.load(p_q_95, mask=lp77, other=lp79)
        b_q_105 = b_q_104.to(tl.float32)
        lp82 = tl.expand_dims(b_q, 0)
        lp81 = tl.broadcast_to(lp82, (16, 8))
        b_q_106 = b_q_105 * lp81
        lp84 = tl.expand_dims(mask_k_8, 0)
        lp83 = tl.broadcast_to(lp84, (16, 8))
        lp86 = tl.expand_dims(cst_0, 0)
        lp85 = tl.broadcast_to(lp86, (16, 8))
        b_k = tl.load(p_k_96, mask=lp83, other=lp85)
        b_k_107 = b_k.to(tl.float32)
        lp88 = tl.expand_dims(mask_v_11, 0)
        lp87 = tl.broadcast_to(lp88, (16, 8))
        lp90 = tl.expand_dims(cst_0, 0)
        lp89 = tl.broadcast_to(lp90, (16, 8))
        b_v = tl.load(p_v_97, mask=lp87, other=lp89)
        b_v_108 = b_v.to(tl.float32)
        lp92 = tl.expand_dims(mask_v_11, 0)
        lp91 = tl.broadcast_to(lp92, (16, 8))
        lp94 = tl.expand_dims(cst_0, 0)
        lp93 = tl.broadcast_to(lp94, (16, 8))
        b_do = tl.load(p_do_98, mask=lp91, other=lp93)
        b_do_109 = b_do.to(tl.float32)
        b_beta = tl.load(p_beta_101)
        b_beta_110 = b_beta.to(tl.float32)
        b_dh_111 = tl.expand_dims(b_q_106, 2)
        b_dh_112 = tl.expand_dims(b_do_109, 1)
        b_dh_113 = tl.broadcast_to(b_dh_111, (16, 8, 8))
        b_dh_114 = tl.broadcast_to(b_dh_112, (16, 8, 8))
        b_dh_115 = b_dh_113 * b_dh_114
        b_dh_116 = b_dh_103 + b_dh_115
        lp95 = tl.expand_dims(b_beta_110, 1)
        b_dk = tl.broadcast_to(lp95, (16, 8))
        b_dk_117 = b_v_108 * b_dk
        b_dk_118 = tl.expand_dims(b_dk_117, 1)
        b_dk_119 = tl.broadcast_to(b_dk_118, (16, 8, 8))
        b_dk_120 = b_dh_116 * b_dk_119
        b_dk_121 = tl.sum(b_dk_120, axis=2)
        b_dv = tl.expand_dims(b_k_107, 2)
        b_dv_122 = tl.broadcast_to(b_dv, (16, 8, 8))
        b_dv_123 = b_dh_116 * b_dv_122
        b_dv_124 = tl.sum(b_dv_123, axis=1)
        b_db = b_dv_124 * b_v_108
        b_db_125 = tl.reshape(b_db, (16, 8), can_reorder=True)
        b_db_126 = tl.sum(b_db_125, axis=1)
        b_dv_127 = b_dv_124 * b_dk
        v6 = b_dk_121.to(tl.float16)
        lp97 = tl.expand_dims(mask_k_8, 0)
        lp96 = tl.broadcast_to(lp97, (16, 8))
        tl.store(p_dk_99, v6, mask=lp96)
        v7 = b_dv_127.to(tl.float16)
        lp99 = tl.expand_dims(mask_v_11, 0)
        lp98 = tl.broadcast_to(lp99, (16, 8))
        tl.store(p_dv_100, v7, mask=lp98)
        v8 = b_db_126.to(tl.float16)
        tl.store(p_dbeta_102, v8)
        b_dh_128 = tl.expand_dims(b_dv_127, 1)
        b_dh_129 = tl.broadcast_to(b_dh_128, (16, 8, 8))
        b_dh_130 = b_dv_122 * b_dh_129
        b_dh_131 = b_dh_116 - b_dh_130
        lp101 = tl.expand_dims(cst, 0)
        lp100 = tl.broadcast_to(lp101, (16, 8))
        p_q_132 = (p_q_95 + lp100)
        lp103 = tl.expand_dims(cst, 0)
        lp102 = tl.broadcast_to(lp103, (16, 8))
        p_k_133 = (p_k_96 + lp102)
        lp105 = tl.expand_dims(cst, 0)
        lp104 = tl.broadcast_to(lp105, (16, 8))
        p_v_134 = (p_v_97 + lp104)
        lp107 = tl.expand_dims(cst, 0)
        lp106 = tl.broadcast_to(lp107, (16, 8))
        p_do_135 = (p_do_98 + lp106)
        lp109 = tl.expand_dims(cst, 0)
        lp108 = tl.broadcast_to(lp109, (16, 8))
        p_dk_136 = (p_dk_99 + lp108)
        lp111 = tl.expand_dims(cst, 0)
        lp110 = tl.broadcast_to(lp111, (16, 8))
        p_dv_137 = (p_dv_100 + lp110)
        lp112 = tl.broadcast_to(c_neg16_i32, (16,))
        p_dbeta_138 = (p_dbeta_102 + lp112)
        lp113 = tl.broadcast_to(c_neg16_i32, (16,))
        p_beta_139 = (p_beta_101 + lp113)
        p_q_95, p_k_96, p_v_97, p_do_98, p_dk_99, p_dv_100, p_beta_101, p_dbeta_102, b_dh_103 = p_q_132, p_k_133, p_v_134, p_do_135, p_dk_136, p_dv_137, p_beta_139, p_dbeta_138, b_dh_131
    b_dh_79_result0, b_dh_79_result1, b_dh_79_result2, b_dh_79_result3, b_dh_79_result4, b_dh_79_result5, b_dh_79_result6, b_dh_79_result7, b_dh_79_result8 = p_q_95, p_k_96, p_v_97, p_do_98, p_dk_99, p_dv_100, p_beta_101, p_dbeta_102, b_dh_103
    lp114 = tl.broadcast_to(dh0, (16,))
    p_dh0 = (lp114 + p_ht)
    lp115 = tl.expand_dims(p_dh0, 1)
    lp116 = tl.expand_dims(lp115, 2)
    p_dh0_80 = tl.broadcast_to(lp116, (16, 8, 1))
    lp118 = tl.expand_dims(p_ht_64, 0)
    lp117 = tl.broadcast_to(lp118, (16, 8, 1))
    p_dh0_81 = (p_dh0_80 + lp117)
    p_dh0_82 = tl.broadcast_to(p_dh0_81, (16, 8, 8))
    lp120 = tl.expand_dims(p_ht_71, 0)
    lp119 = tl.broadcast_to(lp120, (16, 8, 8))
    p_dh0_83 = (p_dh0_82 + lp119)
    lp122 = tl.expand_dims(b_dh_76, 0)
    lp121 = tl.broadcast_to(lp122, (16, 8, 8))
    tl.store(p_dh0_83, b_dh_79_result8, mask=lp121)
    tl.debug_barrier()
    lp123 = tl.broadcast_to(beta, (16,))
    p_beta_84 = (lp123 + p_q)
    p_beta_85 = (p_beta_84 + v4)
    lp124 = tl.broadcast_to(dq, (16,))
    p_dq = (lp124 + p_dk_37)
    lp125 = tl.broadcast_to(mask_k, (16,))
    p_dq_86 = (p_dq + lp125)
    lp126 = tl.expand_dims(p_dq_86, 1)
    p_dq_87 = tl.broadcast_to(lp126, (16, 8))
    lp128 = tl.expand_dims(mask_k_5, 0)
    lp127 = tl.broadcast_to(lp128, (16, 8))
    p_dq_88 = (p_dq_87 + lp127)
    lp129 = tl.broadcast_to(h0, (16,))
    p_h0 = (lp129 + p_ht)
    lp130 = tl.expand_dims(p_h0, 1)
    lp131 = tl.expand_dims(lp130, 2)
    p_h0_89 = tl.broadcast_to(lp131, (16, 8, 1))
    lp133 = tl.expand_dims(p_ht_64, 0)
    lp132 = tl.broadcast_to(lp133, (16, 8, 1))
    p_h0_90 = (p_h0_89 + lp132)
    p_h0_91 = tl.broadcast_to(p_h0_90, (16, 8, 8))
    lp135 = tl.expand_dims(p_ht_71, 0)
    lp134 = tl.broadcast_to(lp135, (16, 8, 8))
    p_h0_92 = (p_h0_91 + lp134)
    lp137 = tl.expand_dims(b_dh_76, 0)
    lp136 = tl.broadcast_to(lp137, (16, 8, 8))
    lp139 = tl.expand_dims(cst_1, 0)
    lp138 = tl.broadcast_to(lp139, (16, 8, 8))
    b_h = tl.load(p_h0_92, mask=lp136, other=lp138)
    lp141 = tl.expand_dims(cst_1, 0)
    lp140 = tl.broadcast_to(lp141, (16, 8, 8))
    b_h_93 = b_h + lp140
    d_q = tl.broadcast_to(scale, (8,))
    p_k_95, p_v_96, p_do_97, p_dk_98, p_dv_99, p_beta_100, b_h_101, p_dq_102 = p_k_24, p_v_28, p_do_32, p_dk_41, p_dv_50, p_beta_85, b_h_93, p_dq_88
    for ___r1 in tl.range(c0_i32, T, c1_i32):
        lp143 = tl.expand_dims(mask_k_8, 0)
        lp142 = tl.broadcast_to(lp143, (16, 8))
        lp145 = tl.expand_dims(cst_0, 0)
        lp144 = tl.broadcast_to(lp145, (16, 8))
        b_dk__r1 = tl.load(p_dk_98, mask=lp142, other=lp144)
        b_dk_103 = b_dk__r1.to(tl.float32)
        lp147 = tl.expand_dims(mask_v_11, 0)
        lp146 = tl.broadcast_to(lp147, (16, 8))
        lp149 = tl.expand_dims(cst_0, 0)
        lp148 = tl.broadcast_to(lp149, (16, 8))
        b_dv__r1 = tl.load(p_dv_99, mask=lp146, other=lp148)
        b_dv_104 = b_dv__r1.to(tl.float32)
        b_dk_105 = tl.expand_dims(b_dv_104, 1)
        b_dk_106 = tl.broadcast_to(b_dk_105, (16, 8, 8))
        b_dk_107 = b_dk_106 * b_h_101
        b_dk_108 = tl.sum(b_dk_107, axis=2)
        b_dk_109 = b_dk_103 - b_dk_108
        v6__r1 = b_dk_109.to(tl.float16)
        lp151 = tl.expand_dims(mask_k_8, 0)
        lp150 = tl.broadcast_to(lp151, (16, 8))
        tl.store(p_dk_98, v6__r1, mask=lp150)
        lp153 = tl.expand_dims(mask_k_8, 0)
        lp152 = tl.broadcast_to(lp153, (16, 8))
        lp155 = tl.expand_dims(cst_0, 0)
        lp154 = tl.broadcast_to(lp155, (16, 8))
        b_k__r1 = tl.load(p_k_95, mask=lp152, other=lp154)
        b_k_110 = b_k__r1.to(tl.float32)
        lp157 = tl.expand_dims(mask_v_11, 0)
        lp156 = tl.broadcast_to(lp157, (16, 8))
        lp159 = tl.expand_dims(cst_0, 0)
        lp158 = tl.broadcast_to(lp159, (16, 8))
        b_v__r1 = tl.load(p_v_96, mask=lp156, other=lp158)
        b_v_111 = b_v__r1.to(tl.float32)
        lp161 = tl.expand_dims(mask_v_11, 0)
        lp160 = tl.broadcast_to(lp161, (16, 8))
        lp163 = tl.expand_dims(cst_0, 0)
        lp162 = tl.broadcast_to(lp163, (16, 8))
        b_do__r1 = tl.load(p_do_97, mask=lp160, other=lp162)
        b_do_112 = b_do__r1.to(tl.float32)
        b_beta__r1 = tl.load(p_beta_100)
        b_beta_113 = b_beta__r1.to(tl.float32)
        lp164 = tl.expand_dims(b_beta_113, 1)
        b_v_114 = tl.broadcast_to(lp164, (16, 8))
        b_v_115 = b_v_111 * b_v_114
        b_h_116 = tl.expand_dims(b_k_110, 2)
        b_h_117 = tl.expand_dims(b_v_115, 1)
        b_h_118 = tl.broadcast_to(b_h_116, (16, 8, 8))
        b_h_119 = tl.broadcast_to(b_h_117, (16, 8, 8))
        b_h_120 = b_h_118 * b_h_119
        b_h_121 = b_h_101 + b_h_120
        b_dq = tl.expand_dims(b_do_112, 1)
        b_dq_122 = tl.broadcast_to(b_dq, (16, 8, 8))
        b_dq_123 = b_h_121 * b_dq_122
        d_q_124 = tl.sum(b_dq_123, axis=2)
        lp166 = tl.expand_dims(d_q, 0)
        lp165 = tl.broadcast_to(lp166, (16, 8))
        d_q_125 = d_q_124 * lp165
        v7__r1 = d_q_125.to(tl.float16)
        lp168 = tl.expand_dims(mask_k_8, 0)
        lp167 = tl.broadcast_to(lp168, (16, 8))
        tl.store(p_dq_102, v7__r1, mask=lp167)
        lp170 = tl.expand_dims(cst_2, 0)
        lp169 = tl.broadcast_to(lp170, (16, 8))
        p_k_126 = (p_k_95 + lp169)
        lp172 = tl.expand_dims(cst_2, 0)
        lp171 = tl.broadcast_to(lp172, (16, 8))
        p_v_127 = (p_v_96 + lp171)
        lp174 = tl.expand_dims(cst_2, 0)
        lp173 = tl.broadcast_to(lp174, (16, 8))
        p_do_128 = (p_do_97 + lp173)
        lp176 = tl.expand_dims(cst_2, 0)
        lp175 = tl.broadcast_to(lp176, (16, 8))
        p_dq_129 = (p_dq_102 + lp175)
        lp178 = tl.expand_dims(cst_2, 0)
        lp177 = tl.broadcast_to(lp178, (16, 8))
        p_dk_130 = (p_dk_98 + lp177)
        lp180 = tl.expand_dims(cst_2, 0)
        lp179 = tl.broadcast_to(lp180, (16, 8))
        p_dv_131 = (p_dv_99 + lp179)
        lp181 = tl.broadcast_to(c16_i32, (16,))
        p_beta_132 = (p_beta_100 + lp181)
        p_k_95, p_v_96, p_do_97, p_dk_98, p_dv_99, p_beta_100, b_h_101, p_dq_102 = p_k_126, p_v_127, p_do_128, p_dk_130, p_dv_131, p_beta_132, b_h_121, p_dq_129
    p_dq_94_result0, p_dq_94_result1, p_dq_94_result2, p_dq_94_result3, p_dq_94_result4, p_dq_94_result5, p_dq_94_result6, p_dq_94_result7 = p_k_95, p_v_96, p_do_97, p_dk_98, p_dv_99, p_beta_100, b_h_101, p_dq_102
    return
