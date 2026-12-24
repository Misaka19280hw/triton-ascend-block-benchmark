"""Reconstructed from merged.ttir for gc091.

Specialized to spec.json and physical grid (56, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 a213d58fbf27ad2c6a276f53123f8720c15b332f677623c652d0178f8fa2ef3a
"""
import triton
import triton.language as tl


@triton.jit
def fused_recurrent_gsa_inference_kernel(
    q,
    k,
    v,
    s,
    g,
    o,
    hk0,
    hv0,
    hkt,
    hvt,
    scale,
    K: tl.constexpr,
    V: tl.constexpr,
    M: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NG: tl.constexpr,
):
    c64_i32 = tl.full((), 64, tl.int32)
    cst = tl.full((8,), 0.000000e+00, tl.float32)
    cst_0 = tl.full((8, 8), 0.000000e+00, tl.float32)
    cst_1 = tl.full((8,), 8, tl.int32)
    cst_2 = tl.full((1, 8), 8, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 16, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 16)
    lp1 = tl.broadcast_to(lpBase, (16,))
    i_bh = lp1 + lpOffsets
    lp2 = tl.broadcast_to(c8_i32, (16,))
    b_s = i_bh * lp2
    lp3 = tl.broadcast_to(s, (16,))
    b_s_3 = (lp3 + b_s)
    b_s_4 = tl.arange(0, 8)
    lp4 = tl.expand_dims(b_s_3, 1)
    b_s_5 = tl.broadcast_to(lp4, (16, 8))
    lp6 = tl.expand_dims(b_s_4, 0)
    lp5 = tl.broadcast_to(lp6, (16, 8))
    b_s_6 = (b_s_5 + lp5)
    b_s_7 = tl.load(b_s_6)
    lp7 = tl.broadcast_to(g, (16,))
    b_g = (lp7 + b_s)
    lp8 = tl.expand_dims(b_g, 1)
    b_g_8 = tl.broadcast_to(lp8, (16, 8))
    lp10 = tl.expand_dims(b_s_4, 0)
    lp9 = tl.broadcast_to(lp10, (16, 8))
    b_g_9 = (b_g_8 + lp9)
    b_g_10 = tl.load(b_g_9)
    b_g_11 = tl.exp(b_g_10)
    lp11 = tl.broadcast_to(c64_i32, (16,))
    p_hk0 = i_bh * lp11
    lp12 = tl.broadcast_to(hk0, (16,))
    p_hk0_12 = (lp12 + p_hk0)
    p_hk0_13 = tl.expand_dims(b_s_4, 0)
    p_hk0_14 = p_hk0_13 * cst_2
    lp13 = tl.expand_dims(p_hk0_12, 1)
    lp14 = tl.expand_dims(lp13, 2)
    p_hk0_15 = tl.broadcast_to(lp14, (16, 1, 8))
    lp16 = tl.expand_dims(p_hk0_14, 0)
    lp15 = tl.broadcast_to(lp16, (16, 1, 8))
    p_hk0_16 = (p_hk0_15 + lp15)
    p_hk0_17 = tl.expand_dims(b_s_4, 1)
    p_hk0_18 = tl.broadcast_to(p_hk0_16, (16, 8, 8))
    p_hk0_19 = tl.broadcast_to(p_hk0_17, (8, 8))
    lp18 = tl.expand_dims(p_hk0_19, 0)
    lp17 = tl.broadcast_to(lp18, (16, 8, 8))
    p_hk0_20 = (p_hk0_18 + lp17)
    mask_k = b_s_4 < cst_1
    mask_hk = tl.expand_dims(mask_k, 1)
    mask_hk_21 = tl.expand_dims(mask_k, 0)
    mask_hk_22 = tl.broadcast_to(mask_hk, (8, 8))
    mask_hk_23 = tl.broadcast_to(mask_hk_21, (8, 8))
    mask_hk_24 = mask_hk_22 & mask_hk_23
    lp20 = tl.expand_dims(mask_hk_24, 0)
    lp19 = tl.broadcast_to(lp20, (16, 8, 8))
    lp22 = tl.expand_dims(cst_0, 0)
    lp21 = tl.broadcast_to(lp22, (16, 8, 8))
    b_hk = tl.load(p_hk0_20, mask=lp19, other=lp21)
    lp23 = tl.broadcast_to(q, (16,))
    b_q = (lp23 + b_s)
    lp24 = tl.expand_dims(b_q, 1)
    b_q_25 = tl.broadcast_to(lp24, (16, 8))
    lp26 = tl.expand_dims(b_s_4, 0)
    lp25 = tl.broadcast_to(lp26, (16, 8))
    b_q_26 = (b_q_25 + lp25)
    lp28 = tl.expand_dims(mask_k, 0)
    lp27 = tl.broadcast_to(lp28, (16, 8))
    lp30 = tl.expand_dims(cst, 0)
    lp29 = tl.broadcast_to(lp30, (16, 8))
    b_q_27 = tl.load(b_q_26, mask=lp27, other=lp29)
    b_q_28 = tl.broadcast_to(scale, (8,))
    lp32 = tl.expand_dims(b_q_28, 0)
    lp31 = tl.broadcast_to(lp32, (16, 8))
    b_q_29 = b_q_27 * lp31
    lp33 = tl.broadcast_to(k, (16,))
    b_k = (lp33 + b_s)
    lp34 = tl.expand_dims(b_k, 1)
    b_k_30 = tl.broadcast_to(lp34, (16, 8))
    lp36 = tl.expand_dims(b_s_4, 0)
    lp35 = tl.broadcast_to(lp36, (16, 8))
    b_k_31 = (b_k_30 + lp35)
    lp38 = tl.expand_dims(mask_k, 0)
    lp37 = tl.broadcast_to(lp38, (16, 8))
    lp40 = tl.expand_dims(cst, 0)
    lp39 = tl.broadcast_to(lp40, (16, 8))
    b_k_32 = tl.load(b_k_31, mask=lp37, other=lp39)
    b_hk_33 = tl.expand_dims(b_g_11, 2)
    b_hk_34 = tl.broadcast_to(b_hk_33, (16, 8, 8))
    b_hk_35 = b_hk * b_hk_34
    b_hk_36 = tl.expand_dims(b_k_32, 1)
    b_hk_37 = tl.expand_dims(b_s_7, 2)
    b_hk_38 = tl.broadcast_to(b_hk_36, (16, 8, 8))
    b_hk_39 = tl.broadcast_to(b_hk_37, (16, 8, 8))
    b_hk_40 = b_hk_38 * b_hk_39
    b_hk_41 = b_hk_35 + b_hk_40
    b_ok = tl.expand_dims(b_q_29, 1)
    b_ok_42 = tl.broadcast_to(b_ok, (16, 8, 8))
    b_ok_43 = b_hk_41 * b_ok_42
    b_ok_44 = tl.sum(b_ok_43, axis=2)
    lp42 = tl.expand_dims(cst, 0)
    lp41 = tl.broadcast_to(lp42, (16, 8))
    b_ok_45 = b_ok_44 + lp41
    lp43 = tl.broadcast_to(hkt, (16,))
    p_hkt = (lp43 + p_hk0)
    lp44 = tl.expand_dims(p_hkt, 1)
    lp45 = tl.expand_dims(lp44, 2)
    p_hkt_46 = tl.broadcast_to(lp45, (16, 1, 8))
    lp47 = tl.expand_dims(p_hk0_14, 0)
    lp46 = tl.broadcast_to(lp47, (16, 1, 8))
    p_hkt_47 = (p_hkt_46 + lp46)
    p_hkt_48 = tl.broadcast_to(p_hkt_47, (16, 8, 8))
    lp49 = tl.expand_dims(p_hk0_19, 0)
    lp48 = tl.broadcast_to(lp49, (16, 8, 8))
    p_hkt_49 = (p_hkt_48 + lp48)
    lp51 = tl.expand_dims(mask_hk_24, 0)
    lp50 = tl.broadcast_to(lp51, (16, 8, 8))
    tl.store(p_hkt_49, b_hk_41, mask=lp50)
    z = tl.max(b_ok_45, axis=1)
    lp52 = tl.expand_dims(z, 1)
    z_50 = tl.broadcast_to(lp52, (16, 8))
    z_51 = b_ok_45 - z_50
    num = tl.exp(z_51)
    den = tl.sum(num, axis=1)
    lp53 = tl.expand_dims(den, 1)
    b_qv = tl.broadcast_to(lp53, (16, 8))
    b_qv_52 = num / b_qv
    lp54 = tl.broadcast_to(hv0, (16,))
    p_hv0 = (lp54 + p_hk0)
    lp55 = tl.expand_dims(p_hv0, 1)
    lp56 = tl.expand_dims(lp55, 2)
    p_hv0_53 = tl.broadcast_to(lp56, (16, 1, 8))
    lp58 = tl.expand_dims(p_hk0_14, 0)
    lp57 = tl.broadcast_to(lp58, (16, 1, 8))
    p_hv0_54 = (p_hv0_53 + lp57)
    p_hv0_55 = tl.broadcast_to(p_hv0_54, (16, 8, 8))
    lp60 = tl.expand_dims(p_hk0_19, 0)
    lp59 = tl.broadcast_to(lp60, (16, 8, 8))
    p_hv0_56 = (p_hv0_55 + lp59)
    lp62 = tl.expand_dims(mask_hk_24, 0)
    lp61 = tl.broadcast_to(lp62, (16, 8, 8))
    lp64 = tl.expand_dims(cst_0, 0)
    lp63 = tl.broadcast_to(lp64, (16, 8, 8))
    b_hv = tl.load(p_hv0_56, mask=lp61, other=lp63)
    lp65 = tl.broadcast_to(v, (16,))
    b_v = (lp65 + b_s)
    lp66 = tl.expand_dims(b_v, 1)
    b_v_57 = tl.broadcast_to(lp66, (16, 8))
    lp68 = tl.expand_dims(b_s_4, 0)
    lp67 = tl.broadcast_to(lp68, (16, 8))
    b_v_58 = (b_v_57 + lp67)
    lp70 = tl.expand_dims(mask_k, 0)
    lp69 = tl.broadcast_to(lp70, (16, 8))
    lp72 = tl.expand_dims(cst, 0)
    lp71 = tl.broadcast_to(lp72, (16, 8))
    b_v_59 = tl.load(b_v_58, mask=lp69, other=lp71)
    b_hv_60 = tl.expand_dims(b_g_11, 1)
    b_hv_61 = tl.broadcast_to(b_hv_60, (16, 8, 8))
    b_hv_62 = b_hv * b_hv_61
    b_hv_63 = tl.expand_dims(b_s_7, 1)
    b_hv_64 = tl.expand_dims(b_v_59, 2)
    b_hv_65 = tl.broadcast_to(b_hv_63, (16, 8, 8))
    b_hv_66 = tl.broadcast_to(b_hv_64, (16, 8, 8))
    b_hv_67 = b_hv_65 * b_hv_66
    b_hv_68 = b_hv_62 + b_hv_67
    b_ov = tl.expand_dims(b_qv_52, 1)
    b_ov_69 = tl.broadcast_to(b_ov, (16, 8, 8))
    b_ov_70 = b_hv_68 * b_ov_69
    b_ov_71 = tl.sum(b_ov_70, axis=2)
    lp73 = tl.broadcast_to(o, (16,))
    v0 = (lp73 + b_s)
    lp74 = tl.expand_dims(v0, 1)
    v1 = tl.broadcast_to(lp74, (16, 8))
    lp76 = tl.expand_dims(b_s_4, 0)
    lp75 = tl.broadcast_to(lp76, (16, 8))
    v2 = (v1 + lp75)
    lp78 = tl.expand_dims(mask_k, 0)
    lp77 = tl.broadcast_to(lp78, (16, 8))
    tl.store(v2, b_ov_71, mask=lp77)
    lp79 = tl.broadcast_to(hvt, (16,))
    p_hvt = (lp79 + p_hk0)
    lp80 = tl.expand_dims(p_hvt, 1)
    lp81 = tl.expand_dims(lp80, 2)
    p_hvt_72 = tl.broadcast_to(lp81, (16, 1, 8))
    lp83 = tl.expand_dims(p_hk0_14, 0)
    lp82 = tl.broadcast_to(lp83, (16, 1, 8))
    p_hvt_73 = (p_hvt_72 + lp82)
    p_hvt_74 = tl.broadcast_to(p_hvt_73, (16, 8, 8))
    lp85 = tl.expand_dims(p_hk0_19, 0)
    lp84 = tl.broadcast_to(lp85, (16, 8, 8))
    p_hvt_75 = (p_hvt_74 + lp84)
    lp87 = tl.expand_dims(mask_hk_24, 0)
    lp86 = tl.broadcast_to(lp87, (16, 8, 8))
    tl.store(p_hvt_75, b_hv_68, mask=lp86)
    return
