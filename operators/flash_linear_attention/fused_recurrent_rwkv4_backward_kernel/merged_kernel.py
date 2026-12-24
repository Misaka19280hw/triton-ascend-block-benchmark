"""Reconstructed from merged.ttir for gc101.

Specialized to spec.json and physical grid (32, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 a29708238c429d65307660263fde846bdb35c4df997b7fbb836f822496db673b
"""
import triton
import triton.language as tl


@triton.jit
def fused_recurrent_rwkv4_backward_kernel(
    w_ptr,
    w_s_c,
    u_ptr,
    u_s_c,
    k_ptr,
    k_s_b,
    k_s_t,
    k_s_c,
    v_ptr,
    v_s_b,
    v_s_t,
    v_s_c,
    state_ptr,
    state_s_b,
    state_s_abe,
    state_s_t,
    state_s_c,
    gwkv_ptr,
    gwkv_s_b,
    gwkv_s_t,
    gwkv_s_c,
    gstate_out_ptr,
    gstate_out_s_b,
    gstate_out_s_abe,
    gstate_out_s_c,
    gw_ptr,
    gw_s_b,
    gw_s_c,
    gu_ptr,
    gu_s_b,
    gu_s_c,
    gk_ptr,
    gk_s_b,
    gk_s_t,
    gk_s_c,
    gv_ptr,
    gv_s_b,
    gv_s_t,
    gv_s_c,
    gstate_ptr,
    gstate_s_b,
    gstate_s_abe,
    gstate_s_c,
    tsz,
    chans,
    BLOCK_SIZE_C: tl.constexpr,
):
    c0_i32 = tl.full((), 0, tl.int32)
    cst = tl.full((128,), 2.000000e+00, tl.float32)
    cst_0 = tl.full((128,), 0.000000e+00, tl.float32)
    c1_i32 = tl.full((), 1, tl.int32)
    c2_i32 = tl.full((), 2, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 8, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 8)
    lp1 = tl.broadcast_to(lpBase, (8,))
    b_idx = lp1 + lpOffsets
    c_idx = tl.program_id(1)
    cs = c_idx * c128_i32
    cs_1 = tl.arange(0, 128)
    cs_2 = tl.broadcast_to(cs, (128,))
    cs_3 = cs_2 + cs_1
    cmask = tl.broadcast_to(chans, (128,))
    cmask_4 = cs_3 < cmask
    lp2 = tl.broadcast_to(k_s_b, (8,))
    k_ptr_5 = b_idx * lp2
    lp3 = tl.broadcast_to(k_ptr, (8,))
    k_ptr_6 = (lp3 + k_ptr_5)
    lp4 = tl.broadcast_to(v_s_b, (8,))
    v_ptr_7 = b_idx * lp4
    lp5 = tl.broadcast_to(v_ptr, (8,))
    v_ptr_8 = (lp5 + v_ptr_7)
    lp6 = tl.broadcast_to(state_s_b, (8,))
    alpha_ptr = b_idx * lp6
    lp7 = tl.broadcast_to(state_ptr, (8,))
    alpha_ptr_9 = (lp7 + alpha_ptr)
    lp8 = tl.broadcast_to(state_s_abe, (8,))
    beta_ptr = (alpha_ptr_9 + lp8)
    eps_ptr = state_s_abe * c2_i32
    lp9 = tl.broadcast_to(eps_ptr, (8,))
    eps_ptr_10 = (alpha_ptr_9 + lp9)
    lp10 = tl.broadcast_to(gk_s_b, (8,))
    gk_ptr_11 = b_idx * lp10
    lp11 = tl.broadcast_to(gk_ptr, (8,))
    gk_ptr_12 = (lp11 + gk_ptr_11)
    lp12 = tl.broadcast_to(gv_s_b, (8,))
    gv_ptr_13 = b_idx * lp12
    lp13 = tl.broadcast_to(gv_ptr, (8,))
    gv_ptr_14 = (lp13 + gv_ptr_13)
    lp14 = tl.broadcast_to(gwkv_s_b, (8,))
    gwkv_ptr_15 = b_idx * lp14
    lp15 = tl.broadcast_to(gwkv_ptr, (8,))
    gwkv_ptr_16 = (lp15 + gwkv_ptr_15)
    lp16 = tl.broadcast_to(gstate_out_s_b, (8,))
    galpha_out_ptr = b_idx * lp16
    lp17 = tl.broadcast_to(gstate_out_ptr, (8,))
    galpha_out_ptr_17 = (lp17 + galpha_out_ptr)
    lp18 = tl.broadcast_to(gstate_out_s_abe, (8,))
    gbeta_out_ptr = (galpha_out_ptr_17 + lp18)
    geps_out_ptr = gstate_out_s_abe * c2_i32
    lp19 = tl.broadcast_to(geps_out_ptr, (8,))
    geps_out_ptr_18 = (galpha_out_ptr_17 + lp19)
    lp20 = tl.expand_dims(galpha_out_ptr_17, 1)
    galpha = tl.broadcast_to(lp20, (8, 128))
    lp22 = tl.expand_dims(cs_3, 0)
    lp21 = tl.broadcast_to(lp22, (8, 128))
    galpha_19 = (galpha + lp21)
    lp24 = tl.expand_dims(cmask_4, 0)
    lp23 = tl.broadcast_to(lp24, (8, 128))
    lp26 = tl.expand_dims(cst_0, 0)
    lp25 = tl.broadcast_to(lp26, (8, 128))
    galpha_20 = tl.load(galpha_19, mask=lp23, other=lp25)
    lp27 = tl.expand_dims(gbeta_out_ptr, 1)
    gbeta = tl.broadcast_to(lp27, (8, 128))
    lp29 = tl.expand_dims(cs_3, 0)
    lp28 = tl.broadcast_to(lp29, (8, 128))
    gbeta_21 = (gbeta + lp28)
    lp31 = tl.expand_dims(cmask_4, 0)
    lp30 = tl.broadcast_to(lp31, (8, 128))
    lp33 = tl.expand_dims(cst_0, 0)
    lp32 = tl.broadcast_to(lp33, (8, 128))
    gbeta_22 = tl.load(gbeta_21, mask=lp30, other=lp32)
    lp34 = tl.expand_dims(geps_out_ptr_18, 1)
    geps = tl.broadcast_to(lp34, (8, 128))
    lp36 = tl.expand_dims(cs_3, 0)
    lp35 = tl.broadcast_to(lp36, (8, 128))
    geps_23 = (geps + lp35)
    lp38 = tl.expand_dims(cmask_4, 0)
    lp37 = tl.broadcast_to(lp38, (8, 128))
    lp40 = tl.expand_dims(cst_0, 0)
    lp39 = tl.broadcast_to(lp40, (8, 128))
    geps_24 = tl.load(geps_23, mask=lp37, other=lp39)
    w = tl.broadcast_to(w_ptr, (128,))
    w_25 = (w + cs_3)
    w_26 = tl.load(w_25, mask=cmask_4, other=cst_0)
    u = tl.broadcast_to(u_ptr, (128,))
    u_27 = (u + cs_3)
    u_28 = tl.load(u_27, mask=cmask_4, other=cst_0)
    alpha_prev = tsz * state_s_t
    lp41 = tl.broadcast_to(alpha_prev, (8,))
    alpha_prev_29 = (alpha_ptr_9 + lp41)
    lp42 = tl.expand_dims(alpha_prev_29, 1)
    alpha_prev_30 = tl.broadcast_to(lp42, (8, 128))
    lp44 = tl.expand_dims(cs_3, 0)
    lp43 = tl.broadcast_to(lp44, (8, 128))
    alpha_prev_31 = (alpha_prev_30 + lp43)
    lp46 = tl.expand_dims(cmask_4, 0)
    lp45 = tl.broadcast_to(lp46, (8, 128))
    lp48 = tl.expand_dims(cst_0, 0)
    lp47 = tl.broadcast_to(lp48, (8, 128))
    alpha_prev_32 = tl.load(alpha_prev_31, mask=lp45, other=lp47)
    lp49 = tl.broadcast_to(alpha_prev, (8,))
    beta_prev = (beta_ptr + lp49)
    lp50 = tl.expand_dims(beta_prev, 1)
    beta_prev_33 = tl.broadcast_to(lp50, (8, 128))
    lp52 = tl.expand_dims(cs_3, 0)
    lp51 = tl.broadcast_to(lp52, (8, 128))
    beta_prev_34 = (beta_prev_33 + lp51)
    lp54 = tl.expand_dims(cmask_4, 0)
    lp53 = tl.broadcast_to(lp54, (8, 128))
    lp56 = tl.expand_dims(cst_0, 0)
    lp55 = tl.broadcast_to(lp56, (8, 128))
    beta_prev_35 = tl.load(beta_prev_34, mask=lp53, other=lp55)
    lp57 = tl.broadcast_to(alpha_prev, (8,))
    eps_prev = (eps_ptr_10 + lp57)
    lp58 = tl.expand_dims(eps_prev, 1)
    eps_prev_36 = tl.broadcast_to(lp58, (8, 128))
    lp60 = tl.expand_dims(cs_3, 0)
    lp59 = tl.broadcast_to(lp60, (8, 128))
    eps_prev_37 = (eps_prev_36 + lp59)
    lp62 = tl.expand_dims(cmask_4, 0)
    lp61 = tl.broadcast_to(lp62, (8, 128))
    lp64 = tl.expand_dims(cst_0, 0)
    lp63 = tl.broadcast_to(lp64, (8, 128))
    eps_prev_38 = tl.load(eps_prev_37, mask=lp61, other=lp63)
    lp66 = tl.expand_dims(cst_0, 0)
    lp65 = tl.broadcast_to(lp66, (8, 128))
    lp68 = tl.expand_dims(cst_0, 0)
    lp67 = tl.broadcast_to(lp68, (8, 128))
    galpha_42, gbeta_43, geps_44, gw, gu, alpha_prev_45, beta_prev_46, eps_prev_47 = galpha_20, gbeta_22, geps_24, lp65, lp67, alpha_prev_32, beta_prev_35, eps_prev_38
    for t in tl.range(c0_i32, tsz, c1_i32):
        tc = tsz - t
        tc_48 = tc - c1_i32
        kt = tc_48 * k_s_t
        lp69 = tl.broadcast_to(kt, (8,))
        kt_49 = (k_ptr_6 + lp69)
        lp70 = tl.expand_dims(kt_49, 1)
        kt_50 = tl.broadcast_to(lp70, (8, 128))
        lp72 = tl.expand_dims(cs_3, 0)
        lp71 = tl.broadcast_to(lp72, (8, 128))
        kt_51 = (kt_50 + lp71)
        lp74 = tl.expand_dims(cmask_4, 0)
        lp73 = tl.broadcast_to(lp74, (8, 128))
        lp76 = tl.expand_dims(cst_0, 0)
        lp75 = tl.broadcast_to(lp76, (8, 128))
        kt_52 = tl.load(kt_51, mask=lp73, other=lp75)
        vt = tc_48 * v_s_t
        lp77 = tl.broadcast_to(vt, (8,))
        vt_53 = (v_ptr_8 + lp77)
        lp78 = tl.expand_dims(vt_53, 1)
        vt_54 = tl.broadcast_to(lp78, (8, 128))
        lp80 = tl.expand_dims(cs_3, 0)
        lp79 = tl.broadcast_to(lp80, (8, 128))
        vt_55 = (vt_54 + lp79)
        lp82 = tl.expand_dims(cmask_4, 0)
        lp81 = tl.broadcast_to(lp82, (8, 128))
        lp84 = tl.expand_dims(cst_0, 0)
        lp83 = tl.broadcast_to(lp84, (8, 128))
        vt_56 = tl.load(vt_55, mask=lp81, other=lp83)
        alpha_prev_57 = tc_48 * state_s_t
        lp85 = tl.broadcast_to(alpha_prev_57, (8,))
        alpha_prev_58 = (alpha_ptr_9 + lp85)
        lp86 = tl.expand_dims(alpha_prev_58, 1)
        alpha_prev_59 = tl.broadcast_to(lp86, (8, 128))
        lp88 = tl.expand_dims(cs_3, 0)
        lp87 = tl.broadcast_to(lp88, (8, 128))
        alpha_prev_60 = (alpha_prev_59 + lp87)
        lp90 = tl.expand_dims(cmask_4, 0)
        lp89 = tl.broadcast_to(lp90, (8, 128))
        lp92 = tl.expand_dims(cst_0, 0)
        lp91 = tl.broadcast_to(lp92, (8, 128))
        alpha_prev_61 = tl.load(alpha_prev_60, mask=lp89, other=lp91)
        lp93 = tl.broadcast_to(alpha_prev_57, (8,))
        beta_prev_62 = (beta_ptr + lp93)
        lp94 = tl.expand_dims(beta_prev_62, 1)
        beta_prev_63 = tl.broadcast_to(lp94, (8, 128))
        lp96 = tl.expand_dims(cs_3, 0)
        lp95 = tl.broadcast_to(lp96, (8, 128))
        beta_prev_64 = (beta_prev_63 + lp95)
        lp98 = tl.expand_dims(cmask_4, 0)
        lp97 = tl.broadcast_to(lp98, (8, 128))
        lp100 = tl.expand_dims(cst_0, 0)
        lp99 = tl.broadcast_to(lp100, (8, 128))
        beta_prev_65 = tl.load(beta_prev_64, mask=lp97, other=lp99)
        lp101 = tl.broadcast_to(alpha_prev_57, (8,))
        eps_prev_66 = (eps_ptr_10 + lp101)
        lp102 = tl.expand_dims(eps_prev_66, 1)
        eps_prev_67 = tl.broadcast_to(lp102, (8, 128))
        lp104 = tl.expand_dims(cs_3, 0)
        lp103 = tl.broadcast_to(lp104, (8, 128))
        eps_prev_68 = (eps_prev_67 + lp103)
        lp106 = tl.expand_dims(cmask_4, 0)
        lp105 = tl.broadcast_to(lp106, (8, 128))
        lp108 = tl.expand_dims(cst_0, 0)
        lp107 = tl.broadcast_to(lp108, (8, 128))
        eps_prev_69 = tl.load(eps_prev_68, mask=lp105, other=lp107)
        lp110 = tl.expand_dims(u_28, 0)
        lp109 = tl.broadcast_to(lp110, (8, 128))
        ukt = lp109 + kt_52
        tau = tl.maximum(ukt, eps_prev_69)
        e1 = eps_prev_69 - tau
        e1_70 = tl.exp(e1)
        e2 = ukt - tau
        e2_71 = tl.exp(e2)
        euke = ukt + eps_prev_69
        lp112 = tl.expand_dims(cst, 0)
        lp111 = tl.broadcast_to(lp112, (8, 128))
        euke_72 = tau * lp111
        euke_73 = euke - euke_72
        euke_74 = tl.exp(euke_73)
        denom = e1_70 * beta_prev_65
        denom_75 = denom + e2_71
        denom_sq = denom_75 * denom_75
        gwkvt = tc_48 * gwkv_s_t
        lp113 = tl.broadcast_to(gwkvt, (8,))
        gwkvt_76 = (gwkv_ptr_16 + lp113)
        lp114 = tl.expand_dims(gwkvt_76, 1)
        gwkvt_77 = tl.broadcast_to(lp114, (8, 128))
        lp116 = tl.expand_dims(cs_3, 0)
        lp115 = tl.broadcast_to(lp116, (8, 128))
        gwkvt_78 = (gwkvt_77 + lp115)
        lp118 = tl.expand_dims(cmask_4, 0)
        lp117 = tl.broadcast_to(lp118, (8, 128))
        lp120 = tl.expand_dims(cst_0, 0)
        lp119 = tl.broadcast_to(lp120, (8, 128))
        gwkvt_79 = tl.load(gwkvt_78, mask=lp117, other=lp119)
        guk = gwkvt_79 * e2_71
        guk_80 = denom * vt_56
        guk_81 = e1_70 * alpha_prev_61
        guk_82 = guk_80 - guk_81
        guk_83 = guk * guk_82
        guk_84 = guk_83 / denom_sq
        gu_85 = gu + guk_84
        gv = guk / denom_75
        galpha_wkv = gwkvt_79 * e1_70
        galpha_wkv_86 = galpha_wkv / denom_75
        lp122 = tl.expand_dims(cst_0, 0)
        lp121 = tl.broadcast_to(lp122, (8, 128))
        gbeta_wkv = lp121 - gwkvt_79
        gbeta_wkv_87 = gbeta_wkv * e1_70
        gbeta_wkv_88 = e2_71 * vt_56
        gbeta_wkv_89 = gbeta_wkv_88 + guk_81
        gbeta_wkv_90 = gbeta_wkv_87 * gbeta_wkv_89
        gbeta_wkv_91 = gbeta_wkv_90 / denom_sq
        geps_wkv = gwkvt_79 * euke_74
        geps_wkv_92 = vt_56 * beta_prev_65
        geps_wkv_93 = alpha_prev_61 - geps_wkv_92
        geps_wkv_94 = geps_wkv * geps_wkv_93
        geps_wkv_95 = geps_wkv_94 / denom_sq
        lp124 = tl.expand_dims(w_26, 0)
        lp123 = tl.broadcast_to(lp124, (8, 128))
        e1_96 = lp123 + eps_prev_69
        e1_97 = e1_96 - eps_prev_47
        e1_98 = tl.exp(e1_97)
        e2_99 = kt_52 - eps_prev_47
        e2_100 = tl.exp(e2_99)
        galpha_we = galpha_42 * e1_98
        galpha_we_101 = galpha_we * alpha_prev_61
        gw_102 = gw + galpha_we_101
        gk = galpha_42 * e2_100
        gk_103 = gk * vt_56
        gk_104 = guk_84 + gk_103
        gv_105 = gv + gk
        lp126 = tl.expand_dims(cst_0, 0)
        lp125 = tl.broadcast_to(lp126, (8, 128))
        geps_106 = lp125 - alpha_prev_45
        geps_107 = galpha_42 * geps_106
        geps_108 = geps_44 + geps_107
        gbeta_we = gbeta_43 * e1_98
        gbeta_we_109 = gbeta_we * beta_prev_65
        gw_110 = gw_102 + gbeta_we_109
        gk_111 = gbeta_43 * e2_100
        gk_112 = gk_104 + gk_111
        lp128 = tl.expand_dims(cst_0, 0)
        lp127 = tl.broadcast_to(lp128, (8, 128))
        geps_113 = lp127 - beta_prev_46
        geps_114 = gbeta_43 * geps_113
        geps_115 = geps_108 + geps_114
        geps_mask = e1_96 > kt_52
        lp130 = tl.expand_dims(cst_0, 0)
        lp129 = tl.broadcast_to(lp130, (8, 128))
        geps_we = tl.where(geps_mask, geps_115, lp129)
        gw_116 = gw_110 + geps_we
        lp132 = tl.expand_dims(cst_0, 0)
        lp131 = tl.broadcast_to(lp132, (8, 128))
        gk_117 = tl.where(geps_mask, lp131, geps_115)
        gk_118 = gk_112 + gk_117
        v15 = tc_48 * gk_s_t
        lp133 = tl.broadcast_to(v15, (8,))
        v16 = (gk_ptr_12 + lp133)
        lp134 = tl.expand_dims(v16, 1)
        v17 = tl.broadcast_to(lp134, (8, 128))
        lp136 = tl.expand_dims(cs_3, 0)
        lp135 = tl.broadcast_to(lp136, (8, 128))
        v18 = (v17 + lp135)
        lp138 = tl.expand_dims(cmask_4, 0)
        lp137 = tl.broadcast_to(lp138, (8, 128))
        tl.store(v18, gk_118, mask=lp137)
        v19 = tc_48 * gv_s_t
        lp139 = tl.broadcast_to(v19, (8,))
        v20 = (gv_ptr_14 + lp139)
        lp140 = tl.expand_dims(v20, 1)
        v21 = tl.broadcast_to(lp140, (8, 128))
        lp142 = tl.expand_dims(cs_3, 0)
        lp141 = tl.broadcast_to(lp142, (8, 128))
        v22 = (v21 + lp141)
        lp144 = tl.expand_dims(cmask_4, 0)
        lp143 = tl.broadcast_to(lp144, (8, 128))
        tl.store(v22, gv_105, mask=lp143)
        galpha_119 = galpha_we + galpha_wkv_86
        gbeta_120 = gbeta_we + gbeta_wkv_91
        geps_121 = galpha_we_101 + gbeta_we_109
        geps_122 = geps_121 + geps_we
        geps_123 = geps_122 + geps_wkv_95
        galpha_42, gbeta_43, geps_44, gw, gu, alpha_prev_45, beta_prev_46, eps_prev_47 = galpha_119, gbeta_120, geps_123, gw_116, gu_85, alpha_prev_61, beta_prev_65, eps_prev_69
    eps_prev_39_result0, eps_prev_39_result1, eps_prev_39_result2, eps_prev_39_result3, eps_prev_39_result4, eps_prev_39_result5, eps_prev_39_result6, eps_prev_39_result7 = galpha_42, gbeta_43, geps_44, gw, gu, alpha_prev_45, beta_prev_46, eps_prev_47
    lp145 = tl.broadcast_to(gstate_s_b, (8,))
    galpha_ptr = b_idx * lp145
    lp146 = tl.broadcast_to(gstate_ptr, (8,))
    galpha_ptr_40 = (lp146 + galpha_ptr)
    lp147 = tl.broadcast_to(gstate_s_abe, (8,))
    gbeta_ptr = (galpha_ptr_40 + lp147)
    geps_ptr = gstate_s_abe * c2_i32
    lp148 = tl.broadcast_to(geps_ptr, (8,))
    geps_ptr_41 = (galpha_ptr_40 + lp148)
    lp149 = tl.expand_dims(galpha_ptr_40, 1)
    v0 = tl.broadcast_to(lp149, (8, 128))
    lp151 = tl.expand_dims(cs_3, 0)
    lp150 = tl.broadcast_to(lp151, (8, 128))
    v1 = (v0 + lp150)
    lp153 = tl.expand_dims(cmask_4, 0)
    lp152 = tl.broadcast_to(lp153, (8, 128))
    tl.store(v1, eps_prev_39_result0, mask=lp152)
    lp154 = tl.expand_dims(gbeta_ptr, 1)
    v2 = tl.broadcast_to(lp154, (8, 128))
    lp156 = tl.expand_dims(cs_3, 0)
    lp155 = tl.broadcast_to(lp156, (8, 128))
    v3 = (v2 + lp155)
    lp158 = tl.expand_dims(cmask_4, 0)
    lp157 = tl.broadcast_to(lp158, (8, 128))
    tl.store(v3, eps_prev_39_result1, mask=lp157)
    lp159 = tl.expand_dims(geps_ptr_41, 1)
    v4 = tl.broadcast_to(lp159, (8, 128))
    lp161 = tl.expand_dims(cs_3, 0)
    lp160 = tl.broadcast_to(lp161, (8, 128))
    v5 = (v4 + lp160)
    lp163 = tl.expand_dims(cmask_4, 0)
    lp162 = tl.broadcast_to(lp163, (8, 128))
    tl.store(v5, eps_prev_39_result2, mask=lp162)
    lp164 = tl.broadcast_to(gw_s_b, (8,))
    v6 = lp164 * b_idx
    lp165 = tl.broadcast_to(gw_ptr, (8,))
    v7 = (lp165 + v6)
    lp166 = tl.expand_dims(v7, 1)
    v8 = tl.broadcast_to(lp166, (8, 128))
    lp168 = tl.expand_dims(cs_3, 0)
    lp167 = tl.broadcast_to(lp168, (8, 128))
    v9 = (v8 + lp167)
    lp170 = tl.expand_dims(w_26, 0)
    lp169 = tl.broadcast_to(lp170, (8, 128))
    v10 = eps_prev_39_result3 * lp169
    lp172 = tl.expand_dims(cmask_4, 0)
    lp171 = tl.broadcast_to(lp172, (8, 128))
    tl.store(v9, v10, mask=lp171)
    lp173 = tl.broadcast_to(gu_s_b, (8,))
    v11 = lp173 * b_idx
    lp174 = tl.broadcast_to(gu_ptr, (8,))
    v12 = (lp174 + v11)
    lp175 = tl.expand_dims(v12, 1)
    v13 = tl.broadcast_to(lp175, (8, 128))
    lp177 = tl.expand_dims(cs_3, 0)
    lp176 = tl.broadcast_to(lp177, (8, 128))
    v14 = (v13 + lp176)
    lp179 = tl.expand_dims(cmask_4, 0)
    lp178 = tl.broadcast_to(lp179, (8, 128))
    tl.store(v14, eps_prev_39_result4, mask=lp178)
    return
