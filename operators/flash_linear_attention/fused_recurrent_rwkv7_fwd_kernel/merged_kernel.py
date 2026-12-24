"""Reconstructed from merged.ttir for gc119.

Specialized to spec.json and physical grid (1, 112, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 ae4a7ddbe21ba07d1702a509ead2bf440f9e0ceb7ca3d2f0cfee126789ddecd4
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def fused_recurrent_rwkv7_fwd_kernel(
    r,
    w,
    k,
    v,
    kk,
    a,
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
    REVERSE: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_DECODE: tl.constexpr,
):
    b_h = tl.full((8, 256), 0.000000e+00, tl.float32)
    cst = tl.full((256,), 0.000000e+00, tl.float32)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    mask_v = tl.full((256,), 256, tl.int64)
    c2048_i64 = tl.full((), 2048, tl.int64)
    p_ht = tl.full((8, 1), 256, tl.int32)
    cst_0 = tl.full((256,), 2048, tl.int32)
    cst_1 = tl.full((8,), 64, tl.int32)
    cst_2 = tl.full((8,), 0.000000e+00, tl.float32)
    mask_k = tl.full((8,), 8, tl.int32)
    c256_i64 = tl.full((), 256, tl.int64)
    c64_i64 = tl.full((), 64, tl.int64)
    c8_i64 = tl.full((), 8, tl.int64)
    physical = tl.program_id(0)
    extent = tl.full((), 4, tl.int32)
    v0 = physical * extent
    v1 = v0.to(tl.int64)
    v2 = tl.program_id(1)
    v3 = v2.to(tl.int64)
    v4 = v3 // c8_i64
    v5 = v3 % c8_i64
    v6 = T.to(tl.int64)
    v7 = v4 * v6
    o_k = tl.arange(0, 8)
    o_v = v1 * c64_i64
    o_v_3 = tl.arange(0, 256)
    o_v_4 = o_v_3.to(tl.int64)
    o_v_5 = tl.broadcast_to(o_v, (256,))
    o_v_6 = o_v_5 + o_v_4
    p_r = v7 * c64_i64
    p_r_7 = v5 * c8_i64
    p_r_8 = p_r + p_r_7
    p_r_9 = (r + p_r_8)
    p_r_10 = tl.broadcast_to(p_r_9, (8,))
    p_r_11 = (p_r_10 + o_k)
    p_w = (w + p_r_8)
    p_w_12 = tl.broadcast_to(p_w, (8,))
    p_w_13 = (p_w_12 + o_k)
    p_k = (k + p_r_8)
    p_k_14 = tl.broadcast_to(p_k, (8,))
    p_k_15 = (p_k_14 + o_k)
    p_v = v7 * c2048_i64
    p_v_16 = v5 * c256_i64
    p_v_17 = p_v + p_v_16
    p_v_18 = (v + p_v_17)
    p_v_19 = tl.broadcast_to(p_v_18, (256,))
    p_v_20 = (p_v_19 + o_v_6)
    p_a = (a + p_r_8)
    p_a_21 = tl.broadcast_to(p_a, (8,))
    p_a_22 = (p_a_21 + o_k)
    p_kk = (kk + p_r_8)
    p_kk_23 = tl.broadcast_to(p_kk, (8,))
    p_kk_24 = (p_kk_23 + o_k)
    p_o = (o + p_v_17)
    p_o_25 = tl.broadcast_to(p_o, (256,))
    p_o_26 = (p_o_25 + o_v_6)
    mask_k_27 = o_k < mask_k
    mask_v_28 = o_v_6 < mask_v
    mask_h = tl.expand_dims(mask_k_27, 1)
    mask_h_29 = tl.expand_dims(mask_v_28, 0)
    mask_h_30 = tl.broadcast_to(mask_h, (8, 256))
    mask_h_31 = tl.broadcast_to(mask_h_29, (8, 256))
    mask_h_32 = mask_h_30 & mask_h_31
    b_r = tl.broadcast_to(scale, (8,))
    p_r_44, p_w_45, p_k_46, p_v_47, p_a_48, p_kk_49, p_o_50, b_h_51 = p_r_11, p_w_13, p_k_15, p_v_20, p_a_22, p_kk_24, p_o_26, b_h
    for _ in tl.range(c0_i32, T, c1_i32):
        b_r_52 = tl.load(p_r_44, mask=mask_k_27, other=cst_2)
        b_r_53 = b_r_52 * b_r
        b_w = tl.load(p_w_45, mask=mask_k_27, other=cst_2)
        b_k = tl.load(p_k_46, mask=mask_k_27, other=cst_2)
        b_v = tl.load(p_v_47, mask=mask_v_28, other=cst)
        b_a = tl.load(p_a_48, mask=mask_k_27, other=cst_2)
        b_kk = tl.load(p_kk_49, mask=mask_k_27, other=cst_2)
        b_act_a = cst_2 - b_kk
        b_b = b_kk * b_a
        b_h_54 = tl.exp(b_w)
        b_h_55 = tl.expand_dims(b_h_54, 1)
        b_h_56 = tl.broadcast_to(b_h_55, (8, 256))
        b_h_57 = b_h_56 * b_h_51
        b_h_58 = tl.expand_dims(b_b, 1)
        b_h_59 = tl.expand_dims(b_act_a, 1)
        b_h_60 = tl.broadcast_to(b_h_59, (8, 256))
        b_h_61 = b_h_60 * b_h_51
        b_h_62 = tl.sum(b_h_61, axis=0)
        b_h_63 = tl.expand_dims(b_h_62, 0)
        b_h_64 = tl.broadcast_to(b_h_58, (8, 256))
        b_h_65 = tl.broadcast_to(b_h_63, (8, 256))
        b_h_66 = b_h_64 * b_h_65
        b_h_67 = b_h_57 + b_h_66
        b_h_68 = tl.expand_dims(b_k, 1)
        b_h_69 = tl.expand_dims(b_v, 0)
        b_h_70 = tl.broadcast_to(b_h_68, (8, 256))
        b_h_71 = tl.broadcast_to(b_h_69, (8, 256))
        b_h_72 = b_h_70 * b_h_71
        b_h_73 = b_h_67 + b_h_72
        b_o = tl.expand_dims(b_r_53, 1)
        b_o_74 = tl.broadcast_to(b_o, (8, 256))
        b_o_75 = b_h_73 * b_o_74
        b_o_76 = tl.sum(b_o_75, axis=0)
        tl.store(p_o_50, b_o_76, mask=mask_v_28)
        p_r_77 = (p_r_44 + cst_1)
        p_w_78 = (p_w_45 + cst_1)
        p_k_79 = (p_k_46 + cst_1)
        p_v_80 = (p_v_47 + cst_0)
        p_a_81 = (p_a_48 + cst_1)
        p_kk_82 = (p_kk_49 + cst_1)
        p_o_83 = (p_o_50 + cst_0)
        p_r_44, p_w_45, p_k_46, p_v_47, p_a_48, p_kk_49, p_o_50, b_h_51 = p_r_77, p_w_78, p_k_79, p_v_80, p_a_81, p_kk_82, p_o_83, b_h_73
    b_h_33_result0, b_h_33_result1, b_h_33_result2, b_h_33_result3, b_h_33_result4, b_h_33_result5, b_h_33_result6, b_h_33_result7 = p_r_44, p_w_45, p_k_46, p_v_47, p_a_48, p_kk_49, p_o_50, b_h_51
    p_ht_34 = v3 * c2048_i64
    p_ht_35 = (ht + p_ht_34)
    p_ht_36 = tl.expand_dims(o_k, 1)
    p_ht_37 = p_ht_36 * p_ht
    p_ht_38 = tl.broadcast_to(p_ht_35, (8, 1))
    p_ht_39 = (p_ht_38 + p_ht_37)
    p_ht_40 = tl.expand_dims(o_v_6, 0)
    p_ht_41 = tl.broadcast_to(p_ht_39, (8, 256))
    p_ht_42 = tl.broadcast_to(p_ht_40, (8, 256))
    p_ht_43 = (p_ht_41 + p_ht_42)
    tl.store(p_ht_43, b_h_33_result7, mask=mask_h_32)
    return
