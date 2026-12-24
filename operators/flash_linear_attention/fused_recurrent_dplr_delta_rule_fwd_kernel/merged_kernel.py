"""Reconstructed from merged.ttir for gc086.

Specialized to spec.json and physical grid (1, 224, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 4273b121b9c9fdbf4a54f62ef2aa1ed155b142aef439b71d9cf6ea2f0879927f
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def fused_recurrent_dplr_delta_rule_fwd_kernel(
    q,
    k,
    v,
    a,
    b,
    gk,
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
):
    cst = tl.full((256,), 0.000000e+00, tl.float32)
    cst_0 = tl.full((8,), 0.000000e+00, tl.float32)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst_1 = tl.full((8, 256), 0.000000e+00, tl.float32)
    c2048_i64 = tl.full((), 2048, tl.int64)
    mask_v = tl.full((256,), 256, tl.int64)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c32_i64 = tl.full((), 32, tl.int64)
    cst_2 = tl.full((256,), 1024, tl.int32)
    cst_3 = tl.full((8,), 32, tl.int32)
    cst_4 = tl.full((8, 1), 256, tl.int32)
    mask_k = tl.full((8,), 8, tl.int32)
    c256_i64 = tl.full((), 256, tl.int64)
    c8_i64 = tl.full((), 8, tl.int64)
    o_v = tl.full((), 64, tl.int64)
    c4_i64 = tl.full((), 4, tl.int64)
    physical = tl.program_id(0)
    extent = tl.full((), 4, tl.int32)
    v0 = physical * extent
    v1 = v0.to(tl.int64)
    v2 = tl.program_id(1)
    v3 = v2.to(tl.int64)
    v4 = v3 // c4_i64
    v5 = v3 % c4_i64
    v6 = T.to(tl.int64)
    v7 = v4 * v6
    o_k = tl.arange(0, 8)
    o_v_5 = v1 * o_v
    o_v_6 = tl.arange(0, 256)
    o_v_7 = o_v_6.to(tl.int64)
    o_v_8 = tl.broadcast_to(o_v_5, (256,))
    o_v_9 = o_v_8 + o_v_7
    p_q = v7 * c32_i64
    p_q_10 = v5 * c8_i64
    p_q_11 = p_q + p_q_10
    p_q_12 = (q + p_q_11)
    p_q_13 = tl.broadcast_to(p_q_12, (8,))
    p_q_14 = (p_q_13 + o_k)
    p_k = (k + p_q_11)
    p_k_15 = tl.broadcast_to(p_k, (8,))
    p_k_16 = (p_k_15 + o_k)
    p_a = (a + p_q_11)
    p_a_17 = tl.broadcast_to(p_a, (8,))
    p_a_18 = (p_a_17 + o_k)
    p_b = (b + p_q_11)
    p_b_19 = tl.broadcast_to(p_b, (8,))
    p_b_20 = (p_b_19 + o_k)
    p_gk = (gk + p_q_11)
    p_gk_21 = tl.broadcast_to(p_gk, (8,))
    p_gk_22 = (p_gk_21 + o_k)
    p_v = v7 * c1024_i64
    p_v_23 = v5 * c256_i64
    p_v_24 = p_v + p_v_23
    p_v_25 = (v + p_v_24)
    p_v_26 = tl.broadcast_to(p_v_25, (256,))
    p_v_27 = (p_v_26 + o_v_9)
    p_o = (o + p_v_24)
    p_o_28 = tl.broadcast_to(p_o, (256,))
    p_o_29 = (p_o_28 + o_v_9)
    mask_k_30 = o_k < mask_k
    mask_v_31 = o_v_9 < mask_v
    mask_h = tl.expand_dims(mask_k_30, 1)
    mask_h_32 = tl.expand_dims(mask_v_31, 0)
    mask_h_33 = tl.broadcast_to(mask_h, (8, 256))
    mask_h_34 = tl.broadcast_to(mask_h_32, (8, 256))
    mask_h_35 = mask_h_33 & mask_h_34
    p_h0 = v3 * c2048_i64
    p_h0_36 = (h0 + p_h0)
    p_h0_37 = tl.expand_dims(o_k, 1)
    p_h0_38 = p_h0_37 * cst_4
    p_h0_39 = tl.broadcast_to(p_h0_36, (8, 1))
    p_h0_40 = (p_h0_39 + p_h0_38)
    p_h0_41 = tl.expand_dims(o_v_9, 0)
    p_h0_42 = tl.broadcast_to(p_h0_40, (8, 256))
    p_h0_43 = tl.broadcast_to(p_h0_41, (8, 256))
    p_h0_44 = (p_h0_42 + p_h0_43)
    b_h = tl.load(p_h0_44, mask=mask_h_35, other=cst_1)
    b_h_45 = b_h + cst_1
    b_q = tl.broadcast_to(scale, (8,))
    p_q_51, p_k_52, p_a_53, p_b_54, p_gk_55, p_v_56, p_o_57, b_h_58 = p_q_14, p_k_16, p_a_18, p_b_20, p_gk_22, p_v_27, p_o_29, b_h_45
    for _ in tl.range(c0_i32, T, c1_i32):
        b_q_59 = tl.load(p_q_51, mask=mask_k_30, other=cst_0)
        b_q_60 = b_q_59 * b_q
        b_k = tl.load(p_k_52, mask=mask_k_30, other=cst_0)
        b_a = tl.load(p_a_53, mask=mask_k_30, other=cst_0)
        b_b = tl.load(p_b_54, mask=mask_k_30, other=cst_0)
        b_gk = tl.load(p_gk_55, mask=mask_k_30, other=cst_0)
        b_v = tl.load(p_v_56, mask=mask_v_31, other=cst)
        b_h_61 = tl.exp(b_gk)
        b_h_62 = tl.expand_dims(b_h_61, 1)
        b_h_63 = tl.broadcast_to(b_h_62, (8, 256))
        b_h_64 = b_h_63 * b_h_58
        b_h_65 = tl.expand_dims(b_b, 1)
        b_h_66 = tl.expand_dims(b_a, 1)
        b_h_67 = tl.broadcast_to(b_h_66, (8, 256))
        b_h_68 = b_h_67 * b_h_58
        b_h_69 = tl.sum(b_h_68, axis=0)
        b_h_70 = tl.expand_dims(b_h_69, 0)
        b_h_71 = tl.broadcast_to(b_h_65, (8, 256))
        b_h_72 = tl.broadcast_to(b_h_70, (8, 256))
        b_h_73 = b_h_71 * b_h_72
        b_h_74 = b_h_64 + b_h_73
        b_h_75 = tl.expand_dims(b_k, 1)
        b_h_76 = tl.expand_dims(b_v, 0)
        b_h_77 = tl.broadcast_to(b_h_75, (8, 256))
        b_h_78 = tl.broadcast_to(b_h_76, (8, 256))
        b_h_79 = b_h_77 * b_h_78
        b_h_80 = b_h_74 + b_h_79
        b_o = tl.expand_dims(b_q_60, 1)
        b_o_81 = tl.broadcast_to(b_o, (8, 256))
        b_o_82 = b_h_80 * b_o_81
        b_o_83 = tl.sum(b_o_82, axis=0)
        tl.store(p_o_57, b_o_83, mask=mask_v_31)
        p_q_84 = (p_q_51 + cst_3)
        p_k_85 = (p_k_52 + cst_3)
        p_a_86 = (p_a_53 + cst_3)
        p_b_87 = (p_b_54 + cst_3)
        p_gk_88 = (p_gk_55 + cst_3)
        p_v_89 = (p_v_56 + cst_2)
        p_o_90 = (p_o_57 + cst_2)
        p_q_51, p_k_52, p_a_53, p_b_54, p_gk_55, p_v_56, p_o_57, b_h_58 = p_q_84, p_k_85, p_a_86, p_b_87, p_gk_88, p_v_89, p_o_90, b_h_80
    b_h_46_result0, b_h_46_result1, b_h_46_result2, b_h_46_result3, b_h_46_result4, b_h_46_result5, b_h_46_result6, b_h_46_result7 = p_q_51, p_k_52, p_a_53, p_b_54, p_gk_55, p_v_56, p_o_57, b_h_58
    p_ht = (ht + p_h0)
    p_ht_47 = tl.broadcast_to(p_ht, (8, 1))
    p_ht_48 = (p_ht_47 + p_h0_38)
    p_ht_49 = tl.broadcast_to(p_ht_48, (8, 256))
    p_ht_50 = (p_ht_49 + p_h0_43)
    tl.store(p_ht_50, b_h_46_result7, mask=mask_h_35)
    return
