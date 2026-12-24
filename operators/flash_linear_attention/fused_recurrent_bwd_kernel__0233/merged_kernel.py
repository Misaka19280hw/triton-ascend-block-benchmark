"""Reconstructed from merged.ttir for gc088.

Specialized to spec.json and physical grid (1, 56, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 4b9e74d40dd153bc73d099adacdb4cc85e0c914f3867d6bf8493e89cbfd28548
"""
import triton
import triton.language as tl


@triton.jit
def fused_recurrent_bwd_kernel(
    q,
    k,
    v,
    a,
    b,
    ha,
    dht,
    dh0,
    do,
    dq,
    dk,
    dv,
    da,
    db,
    dha,
    h0,
    scale,
    cu_seqlens,
    B,
    H,
    T,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_DH0: tl.constexpr,
    USE_DHT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    cst = tl.full((2, 8), 0.000000e+00, tl.float32)
    cst_0 = tl.full((8,), 0.000000e+00, tl.float32)
    cst_1 = tl.full((8,), 0.000000e+00, tl.float16)
    cst_2 = tl.full((2,), 0.000000e+00, tl.float16)
    c0_i32 = tl.full((), 0, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    mask_v = tl.full((8,), 8, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    mask_k = tl.full((2,), 2, tl.int32)
    c2_i32 = tl.full((), 2, tl.int32)
    v0 = tl.program_id(0)
    lpPid = tl.program_id(1)
    lpFactor = tl.full((), 32, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 32)
    lp1 = tl.broadcast_to(lpBase, (32,))
    v1 = lp1 + lpOffsets
    lp2 = tl.broadcast_to(H, (32,))
    v2 = v1 // lp2
    lp3 = tl.broadcast_to(H, (32,))
    v3 = v1 % lp3
    dk_3 = v0 * B
    dk_4 = dk_3 * H
    dk_5 = dk_4 * c2_i32
    dk_6 = dk_5 * T
    dk_7 = (dk + dk_6)
    db_8 = (db + dk_6)
    dq_9 = (dq + dk_6)
    da_10 = (da + dk_6)
    lp4 = tl.broadcast_to(T, (32,))
    v4 = v2 * lp4
    mask_k_11 = tl.arange(0, 2)
    mask_k_12 = mask_k_11 < mask_k
    mask_v_13 = tl.arange(0, 8)
    mask_v_14 = v0 * c8_i32
    mask_v_15 = tl.broadcast_to(mask_v_14, (8,))
    mask_v_16 = mask_v_13 + mask_v_15
    mask_v_17 = mask_v_16 < mask_v
    lp5 = tl.broadcast_to(H, (32,))
    q_18 = v4 * lp5
    q_19 = q_18 + v3
    lp6 = tl.broadcast_to(c2_i32, (32,))
    q_20 = q_19 * lp6
    lp7 = tl.broadcast_to(q, (32,))
    q_21 = (lp7 + q_20)
    lp8 = tl.broadcast_to(k, (32,))
    k_22 = (lp8 + q_20)
    lp9 = tl.broadcast_to(c8_i32, (32,))
    v_23 = q_19 * lp9
    lp10 = tl.broadcast_to(mask_v_14, (32,))
    v_24 = v_23 + lp10
    lp11 = tl.broadcast_to(v, (32,))
    v_25 = (lp11 + v_24)
    lp12 = tl.broadcast_to(ha, (32,))
    ha_26 = (lp12 + v_24)
    lp13 = tl.broadcast_to(a, (32,))
    a_27 = (lp13 + q_20)
    lp14 = tl.broadcast_to(b, (32,))
    b_28 = (lp14 + q_20)
    lp15 = tl.broadcast_to(do, (32,))
    do_29 = (lp15 + v_24)
    lp16 = tl.broadcast_to(dq_9, (32,))
    dq_30 = (lp16 + q_20)
    lp17 = tl.broadcast_to(dk_7, (32,))
    dk_31 = (lp17 + q_20)
    lp18 = tl.broadcast_to(dv, (32,))
    dv_32 = (lp18 + v_24)
    lp19 = tl.broadcast_to(da_10, (32,))
    da_33 = (lp19 + q_20)
    lp20 = tl.broadcast_to(db_8, (32,))
    db_34 = (lp20 + q_20)
    lp21 = tl.broadcast_to(dha, (32,))
    dha_35 = (lp21 + v_24)
    lp22 = tl.expand_dims(q_21, 1)
    p_q = tl.broadcast_to(lp22, (32, 2))
    lp24 = tl.expand_dims(mask_k_11, 0)
    lp23 = tl.broadcast_to(lp24, (32, 2))
    p_q_36 = (p_q + lp23)
    p_q_37 = T - c1_i32
    p_q_38 = p_q_37 * H
    p_q_39 = p_q_38 * c2_i32
    p_q_40 = tl.broadcast_to(p_q_39, (2,))
    lp26 = tl.expand_dims(p_q_40, 0)
    lp25 = tl.broadcast_to(lp26, (32, 2))
    p_q_41 = (p_q_36 + lp25)
    lp27 = tl.expand_dims(k_22, 1)
    p_k = tl.broadcast_to(lp27, (32, 2))
    lp29 = tl.expand_dims(mask_k_11, 0)
    lp28 = tl.broadcast_to(lp29, (32, 2))
    p_k_42 = (p_k + lp28)
    lp31 = tl.expand_dims(p_q_40, 0)
    lp30 = tl.broadcast_to(lp31, (32, 2))
    p_k_43 = (p_k_42 + lp30)
    lp32 = tl.expand_dims(v_25, 1)
    p_v = tl.broadcast_to(lp32, (32, 8))
    lp34 = tl.expand_dims(mask_v_13, 0)
    lp33 = tl.broadcast_to(lp34, (32, 8))
    p_v_44 = (p_v + lp33)
    p_v_45 = p_q_38 * c8_i32
    p_v_46 = tl.broadcast_to(p_v_45, (8,))
    lp36 = tl.expand_dims(p_v_46, 0)
    lp35 = tl.broadcast_to(lp36, (32, 8))
    p_v_47 = (p_v_44 + lp35)
    lp37 = tl.expand_dims(ha_26, 1)
    p_ha = tl.broadcast_to(lp37, (32, 8))
    lp39 = tl.expand_dims(mask_v_13, 0)
    lp38 = tl.broadcast_to(lp39, (32, 8))
    p_ha_48 = (p_ha + lp38)
    lp41 = tl.expand_dims(p_v_46, 0)
    lp40 = tl.broadcast_to(lp41, (32, 8))
    p_ha_49 = (p_ha_48 + lp40)
    lp42 = tl.expand_dims(a_27, 1)
    p_a = tl.broadcast_to(lp42, (32, 2))
    lp44 = tl.expand_dims(mask_k_11, 0)
    lp43 = tl.broadcast_to(lp44, (32, 2))
    p_a_50 = (p_a + lp43)
    lp46 = tl.expand_dims(p_q_40, 0)
    lp45 = tl.broadcast_to(lp46, (32, 2))
    p_a_51 = (p_a_50 + lp45)
    lp47 = tl.expand_dims(b_28, 1)
    p_b = tl.broadcast_to(lp47, (32, 2))
    lp49 = tl.expand_dims(mask_k_11, 0)
    lp48 = tl.broadcast_to(lp49, (32, 2))
    p_b_52 = (p_b + lp48)
    lp51 = tl.expand_dims(p_q_40, 0)
    lp50 = tl.broadcast_to(lp51, (32, 2))
    p_b_53 = (p_b_52 + lp50)
    lp52 = tl.expand_dims(do_29, 1)
    p_do = tl.broadcast_to(lp52, (32, 8))
    lp54 = tl.expand_dims(mask_v_13, 0)
    lp53 = tl.broadcast_to(lp54, (32, 8))
    p_do_54 = (p_do + lp53)
    lp56 = tl.expand_dims(p_v_46, 0)
    lp55 = tl.broadcast_to(lp56, (32, 8))
    p_do_55 = (p_do_54 + lp55)
    lp57 = tl.expand_dims(dk_31, 1)
    p_dk = tl.broadcast_to(lp57, (32, 2))
    lp59 = tl.expand_dims(mask_k_11, 0)
    lp58 = tl.broadcast_to(lp59, (32, 2))
    p_dk_56 = (p_dk + lp58)
    lp61 = tl.expand_dims(p_q_40, 0)
    lp60 = tl.broadcast_to(lp61, (32, 2))
    p_dk_57 = (p_dk_56 + lp60)
    lp62 = tl.expand_dims(dv_32, 1)
    p_dv = tl.broadcast_to(lp62, (32, 8))
    lp64 = tl.expand_dims(mask_v_13, 0)
    lp63 = tl.broadcast_to(lp64, (32, 8))
    p_dv_58 = (p_dv + lp63)
    lp66 = tl.expand_dims(p_v_46, 0)
    lp65 = tl.broadcast_to(lp66, (32, 8))
    p_dv_59 = (p_dv_58 + lp65)
    lp67 = tl.expand_dims(dha_35, 1)
    p_dha = tl.broadcast_to(lp67, (32, 8))
    lp69 = tl.expand_dims(mask_v_13, 0)
    lp68 = tl.broadcast_to(lp69, (32, 8))
    p_dha_60 = (p_dha + lp68)
    lp71 = tl.expand_dims(p_v_46, 0)
    lp70 = tl.broadcast_to(lp71, (32, 8))
    p_dha_61 = (p_dha_60 + lp70)
    lp72 = tl.expand_dims(db_34, 1)
    p_db = tl.broadcast_to(lp72, (32, 2))
    lp74 = tl.expand_dims(mask_k_11, 0)
    lp73 = tl.broadcast_to(lp74, (32, 2))
    p_db_62 = (p_db + lp73)
    lp76 = tl.expand_dims(p_q_40, 0)
    lp75 = tl.broadcast_to(lp76, (32, 2))
    p_db_63 = (p_db_62 + lp75)
    b_q = tl.broadcast_to(scale, (2,))
    p_do_64 = H * c8_i32
    p_do_65 = c0_i32 - p_do_64
    p_do_66 = tl.broadcast_to(p_do_65, (8,))
    p_q_67 = H * c2_i32
    p_q_68 = c0_i32 - p_q_67
    p_q_69 = tl.broadcast_to(p_q_68, (2,))
    lp78 = tl.expand_dims(cst, 0)
    lp77 = tl.broadcast_to(lp78, (32, 2, 8))
    p_q_76, p_k_77, p_v_78, p_ha_79, p_a_80, p_b_81, p_do_82, p_dk_83, p_dv_84, p_dha_85, p_db_86, b_dh_87 = p_q_41, p_k_43, p_v_47, p_ha_49, p_a_51, p_b_53, p_do_55, p_dk_57, p_dv_59, p_dha_61, p_db_63, lp77
    for _ in tl.range(c0_i32, T, c1_i32):
        lp80 = tl.expand_dims(mask_k_12, 0)
        lp79 = tl.broadcast_to(lp80, (32, 2))
        lp82 = tl.expand_dims(cst_2, 0)
        lp81 = tl.broadcast_to(lp82, (32, 2))
        b_q_88 = tl.load(p_q_76, mask=lp79, other=lp81)
        b_q_89 = b_q_88.to(tl.float32)
        lp84 = tl.expand_dims(b_q, 0)
        lp83 = tl.broadcast_to(lp84, (32, 2))
        b_q_90 = b_q_89 * lp83
        lp86 = tl.expand_dims(mask_k_12, 0)
        lp85 = tl.broadcast_to(lp86, (32, 2))
        lp88 = tl.expand_dims(cst_2, 0)
        lp87 = tl.broadcast_to(lp88, (32, 2))
        b_k = tl.load(p_k_77, mask=lp85, other=lp87)
        b_k_91 = b_k.to(tl.float32)
        lp90 = tl.expand_dims(mask_v_17, 0)
        lp89 = tl.broadcast_to(lp90, (32, 8))
        lp92 = tl.expand_dims(cst_1, 0)
        lp91 = tl.broadcast_to(lp92, (32, 8))
        b_v = tl.load(p_v_78, mask=lp89, other=lp91)
        b_v_92 = b_v.to(tl.float32)
        lp94 = tl.expand_dims(mask_v_17, 0)
        lp93 = tl.broadcast_to(lp94, (32, 8))
        lp96 = tl.expand_dims(cst_1, 0)
        lp95 = tl.broadcast_to(lp96, (32, 8))
        b_do = tl.load(p_do_82, mask=lp93, other=lp95)
        b_do_93 = b_do.to(tl.float32)
        lp98 = tl.expand_dims(mask_k_12, 0)
        lp97 = tl.broadcast_to(lp98, (32, 2))
        lp100 = tl.expand_dims(cst_2, 0)
        lp99 = tl.broadcast_to(lp100, (32, 2))
        b_b = tl.load(p_b_81, mask=lp97, other=lp99)
        b_b_94 = b_b.to(tl.float32)
        lp102 = tl.expand_dims(mask_k_12, 0)
        lp101 = tl.broadcast_to(lp102, (32, 2))
        lp104 = tl.expand_dims(cst_2, 0)
        lp103 = tl.broadcast_to(lp104, (32, 2))
        b_a = tl.load(p_a_80, mask=lp101, other=lp103)
        b_a_95 = b_a.to(tl.float32)
        lp106 = tl.expand_dims(mask_v_17, 0)
        lp105 = tl.broadcast_to(lp106, (32, 8))
        lp108 = tl.expand_dims(cst_0, 0)
        lp107 = tl.broadcast_to(lp108, (32, 8))
        b_ha = tl.load(p_ha_79, mask=lp105, other=lp107)
        b_dh_96 = tl.expand_dims(b_q_90, 2)
        b_dh_97 = tl.expand_dims(b_do_93, 1)
        b_dh_98 = tl.broadcast_to(b_dh_96, (32, 2, 8))
        b_dh_99 = tl.broadcast_to(b_dh_97, (32, 2, 8))
        b_dh_100 = b_dh_98 * b_dh_99
        b_dh_101 = b_dh_87 + b_dh_100
        d_k = tl.expand_dims(b_v_92, 1)
        d_k_102 = tl.broadcast_to(d_k, (32, 2, 8))
        d_k_103 = b_dh_101 * d_k_102
        d_k_104 = tl.sum(d_k_103, axis=2)
        d_v = tl.expand_dims(b_k_91, 2)
        d_v_105 = tl.broadcast_to(d_v, (32, 2, 8))
        d_v_106 = b_dh_101 * d_v_105
        d_v_107 = tl.sum(d_v_106, axis=1)
        v5 = d_k_104.to(tl.float16)
        lp110 = tl.expand_dims(mask_k_12, 0)
        lp109 = tl.broadcast_to(lp110, (32, 2))
        tl.store(p_dk_83, v5, mask=lp109)
        v6 = d_v_107.to(tl.float16)
        lp112 = tl.expand_dims(mask_v_17, 0)
        lp111 = tl.broadcast_to(lp112, (32, 8))
        tl.store(p_dv_84, v6, mask=lp111)
        b_dha = tl.expand_dims(b_b_94, 2)
        b_dha_108 = tl.broadcast_to(b_dha, (32, 2, 8))
        b_dha_109 = b_dh_101 * b_dha_108
        b_dha_110 = tl.sum(b_dha_109, axis=1)
        lp114 = tl.expand_dims(mask_v_17, 0)
        lp113 = tl.broadcast_to(lp114, (32, 8))
        tl.store(p_dha_85, b_dha_110, mask=lp113)
        b_db = tl.expand_dims(b_ha, 1)
        b_db_111 = tl.broadcast_to(b_db, (32, 2, 8))
        b_db_112 = b_dh_101 * b_db_111
        b_db_113 = tl.sum(b_db_112, axis=2)
        v7 = b_db_113.to(tl.float16)
        lp116 = tl.expand_dims(mask_k_12, 0)
        lp115 = tl.broadcast_to(lp116, (32, 2))
        tl.store(p_db_86, v7, mask=lp115)
        b_dh_114 = tl.expand_dims(b_dha_110, 1)
        b_dh_115 = tl.expand_dims(b_a_95, 2)
        b_dh_116 = tl.broadcast_to(b_dh_114, (32, 2, 8))
        b_dh_117 = tl.broadcast_to(b_dh_115, (32, 2, 8))
        b_dh_118 = b_dh_116 * b_dh_117
        b_dh_119 = b_dh_101 + b_dh_118
        lp118 = tl.expand_dims(p_do_66, 0)
        lp117 = tl.broadcast_to(lp118, (32, 8))
        p_do_120 = (p_do_82 + lp117)
        lp120 = tl.expand_dims(p_q_69, 0)
        lp119 = tl.broadcast_to(lp120, (32, 2))
        p_q_121 = (p_q_76 + lp119)
        lp122 = tl.expand_dims(p_q_69, 0)
        lp121 = tl.broadcast_to(lp122, (32, 2))
        p_k_122 = (p_k_77 + lp121)
        lp124 = tl.expand_dims(p_do_66, 0)
        lp123 = tl.broadcast_to(lp124, (32, 8))
        p_v_123 = (p_v_78 + lp123)
        lp126 = tl.expand_dims(p_q_69, 0)
        lp125 = tl.broadcast_to(lp126, (32, 2))
        p_dk_124 = (p_dk_83 + lp125)
        lp128 = tl.expand_dims(p_do_66, 0)
        lp127 = tl.broadcast_to(lp128, (32, 8))
        p_dv_125 = (p_dv_84 + lp127)
        lp130 = tl.expand_dims(p_q_69, 0)
        lp129 = tl.broadcast_to(lp130, (32, 2))
        p_b_126 = (p_b_81 + lp129)
        lp132 = tl.expand_dims(p_q_69, 0)
        lp131 = tl.broadcast_to(lp132, (32, 2))
        p_db_127 = (p_db_86 + lp131)
        lp134 = tl.expand_dims(p_q_69, 0)
        lp133 = tl.broadcast_to(lp134, (32, 2))
        p_a_128 = (p_a_80 + lp133)
        lp136 = tl.expand_dims(p_do_66, 0)
        lp135 = tl.broadcast_to(lp136, (32, 8))
        p_dha_129 = (p_dha_85 + lp135)
        lp138 = tl.expand_dims(p_do_66, 0)
        lp137 = tl.broadcast_to(lp138, (32, 8))
        p_ha_130 = (p_ha_79 + lp137)
        p_q_76, p_k_77, p_v_78, p_ha_79, p_a_80, p_b_81, p_do_82, p_dk_83, p_dv_84, p_dha_85, p_db_86, b_dh_87 = p_q_121, p_k_122, p_v_123, p_ha_130, p_a_128, p_b_126, p_do_120, p_dk_124, p_dv_125, p_dha_129, p_db_127, b_dh_119
    b_dh_result0, b_dh_result1, b_dh_result2, b_dh_result3, b_dh_result4, b_dh_result5, b_dh_result6, b_dh_result7, b_dh_result8, b_dh_result9, b_dh_result10, b_dh_result11 = p_q_76, p_k_77, p_v_78, p_ha_79, p_a_80, p_b_81, p_do_82, p_dk_83, p_dv_84, p_dha_85, p_db_86, b_dh_87
    tl.debug_barrier()
    lp139 = tl.expand_dims(da_33, 1)
    p_da = tl.broadcast_to(lp139, (32, 2))
    lp141 = tl.expand_dims(mask_k_11, 0)
    lp140 = tl.broadcast_to(lp141, (32, 2))
    p_da_70 = (p_da + lp140)
    lp142 = tl.expand_dims(dq_30, 1)
    p_dq = tl.broadcast_to(lp142, (32, 2))
    lp144 = tl.expand_dims(mask_k_11, 0)
    lp143 = tl.broadcast_to(lp144, (32, 2))
    p_dq_71 = (p_dq + lp143)
    d_q = tl.broadcast_to(scale, (2,))
    p_k_72 = H * c2_i32
    p_k_73 = tl.broadcast_to(p_k_72, (2,))
    p_do_74 = H * c8_i32
    p_do_75 = tl.broadcast_to(p_do_74, (8,))
    lp146 = tl.expand_dims(cst, 0)
    lp145 = tl.broadcast_to(lp146, (32, 2, 8))
    p_k_76, p_v_77, p_ha_78, p_b_79, p_do_80, p_dha_81, p_da_82, p_dq_83, b_h_84 = p_k_42, p_v_44, p_ha_48, p_b_52, p_do_54, p_dha_60, p_da_70, p_dq_71, lp145
    for i in tl.range(c0_i32, T, c1_i32):
        lp148 = tl.expand_dims(mask_v_17, 0)
        lp147 = tl.broadcast_to(lp148, (32, 8))
        lp150 = tl.expand_dims(cst_0, 0)
        lp149 = tl.broadcast_to(lp150, (32, 8))
        b_dha__r1 = tl.load(p_dha_81, mask=lp147, other=lp149)
        d_a = tl.expand_dims(b_dha__r1, 1)
        d_a_85 = tl.broadcast_to(d_a, (32, 2, 8))
        d_a_86 = d_a_85 * b_h_84
        d_a_87 = tl.sum(d_a_86, axis=2)
        v5__r1 = d_a_87.to(tl.float16)
        lp152 = tl.expand_dims(mask_k_12, 0)
        lp151 = tl.broadcast_to(lp152, (32, 2))
        tl.store(p_da_82, v5__r1, mask=lp151)
        lp154 = tl.expand_dims(mask_k_12, 0)
        lp153 = tl.broadcast_to(lp154, (32, 2))
        lp156 = tl.expand_dims(cst_2, 0)
        lp155 = tl.broadcast_to(lp156, (32, 2))
        b_k__r1 = tl.load(p_k_76, mask=lp153, other=lp155)
        b_k_88 = b_k__r1.to(tl.float32)
        lp158 = tl.expand_dims(mask_v_17, 0)
        lp157 = tl.broadcast_to(lp158, (32, 8))
        lp160 = tl.expand_dims(cst_1, 0)
        lp159 = tl.broadcast_to(lp160, (32, 8))
        b_v__r1 = tl.load(p_v_77, mask=lp157, other=lp159)
        b_v_89 = b_v__r1.to(tl.float32)
        lp162 = tl.expand_dims(mask_v_17, 0)
        lp161 = tl.broadcast_to(lp162, (32, 8))
        lp164 = tl.expand_dims(cst_1, 0)
        lp163 = tl.broadcast_to(lp164, (32, 8))
        b_do__r1 = tl.load(p_do_80, mask=lp161, other=lp163)
        b_do_90 = b_do__r1.to(tl.float32)
        lp166 = tl.expand_dims(mask_k_12, 0)
        lp165 = tl.broadcast_to(lp166, (32, 2))
        lp168 = tl.expand_dims(cst_2, 0)
        lp167 = tl.broadcast_to(lp168, (32, 2))
        b_b__r1 = tl.load(p_b_79, mask=lp165, other=lp167)
        b_b_91 = b_b__r1.to(tl.float32)
        lp170 = tl.expand_dims(mask_v_17, 0)
        lp169 = tl.broadcast_to(lp170, (32, 8))
        lp172 = tl.expand_dims(cst_0, 0)
        lp171 = tl.broadcast_to(lp172, (32, 8))
        b_ha__r1 = tl.load(p_ha_78, mask=lp169, other=lp171)
        b_h_92 = tl.expand_dims(b_k_88, 2)
        b_h_93 = tl.expand_dims(b_v_89, 1)
        b_h_94 = tl.broadcast_to(b_h_92, (32, 2, 8))
        b_h_95 = tl.broadcast_to(b_h_93, (32, 2, 8))
        b_h_96 = b_h_94 * b_h_95
        b_h_97 = tl.expand_dims(b_b_91, 2)
        b_h_98 = tl.expand_dims(b_ha__r1, 1)
        b_h_99 = tl.broadcast_to(b_h_97, (32, 2, 8))
        b_h_100 = tl.broadcast_to(b_h_98, (32, 2, 8))
        b_h_101 = b_h_99 * b_h_100
        b_h_102 = b_h_96 + b_h_101
        b_h_103 = b_h_84 + b_h_102
        _d_q = tl.expand_dims(b_do_90, 1)
        _d_q_104 = tl.broadcast_to(_d_q, (32, 2, 8))
        _d_q_105 = b_h_103 * _d_q_104
        d_q_106 = tl.sum(_d_q_105, axis=2)
        lp174 = tl.expand_dims(d_q, 0)
        lp173 = tl.broadcast_to(lp174, (32, 2))
        d_q_107 = d_q_106 * lp173
        v6__r1 = d_q_107.to(tl.float16)
        lp176 = tl.expand_dims(mask_k_12, 0)
        lp175 = tl.broadcast_to(lp176, (32, 2))
        tl.store(p_dq_83, v6__r1, mask=lp175)
        lp178 = tl.expand_dims(p_k_73, 0)
        lp177 = tl.broadcast_to(lp178, (32, 2))
        p_k_108 = (p_k_76 + lp177)
        lp180 = tl.expand_dims(p_do_75, 0)
        lp179 = tl.broadcast_to(lp180, (32, 8))
        p_do_109 = (p_do_80 + lp179)
        lp182 = tl.expand_dims(p_do_75, 0)
        lp181 = tl.broadcast_to(lp182, (32, 8))
        p_v_110 = (p_v_77 + lp181)
        lp184 = tl.expand_dims(p_k_73, 0)
        lp183 = tl.broadcast_to(lp184, (32, 2))
        p_da_111 = (p_da_82 + lp183)
        lp186 = tl.expand_dims(p_do_75, 0)
        lp185 = tl.broadcast_to(lp186, (32, 8))
        p_dha_112 = (p_dha_81 + lp185)
        lp188 = tl.expand_dims(p_do_75, 0)
        lp187 = tl.broadcast_to(lp188, (32, 8))
        p_ha_113 = (p_ha_78 + lp187)
        lp190 = tl.expand_dims(p_k_73, 0)
        lp189 = tl.broadcast_to(lp190, (32, 2))
        p_dq_114 = (p_dq_83 + lp189)
        lp192 = tl.expand_dims(p_k_73, 0)
        lp191 = tl.broadcast_to(lp192, (32, 2))
        p_b_115 = (p_b_79 + lp191)
        p_k_76, p_v_77, p_ha_78, p_b_79, p_do_80, p_dha_81, p_da_82, p_dq_83, b_h_84 = p_k_108, p_v_110, p_ha_113, p_b_115, p_do_109, p_dha_112, p_da_111, p_dq_114, b_h_103
    b_h_result0, b_h_result1, b_h_result2, b_h_result3, b_h_result4, b_h_result5, b_h_result6, b_h_result7, b_h_result8 = p_k_76, p_v_77, p_ha_78, p_b_79, p_do_80, p_dha_81, p_da_82, p_dq_83, b_h_84
    return
