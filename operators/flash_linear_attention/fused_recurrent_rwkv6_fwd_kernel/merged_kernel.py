"""Reconstructed from merged.ttir for gc107.

Specialized to spec.json and physical grid (2, 1, 16).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 2a9bc024e151f221e75137f2fee2c2118b4df158622849457ca9bd85d57fc4b2
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def fused_recurrent_rwkv6_fwd_kernel(
    q,
    k,
    v,
    w,
    u,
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
    b_h = tl.full((16, 128), 0.000000e+00, tl.float32)
    cst = tl.full((128,), 0.000000e+00, tl.float16)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    b_h_0 = tl.full((16, 128), 0.000000e+00, tl.float16)
    c4096_i64 = tl.full((), 4096, tl.int64)
    cst_1 = tl.full((16,), 0.000000e+00, tl.float16)
    mask_v = tl.full((128,), 256, tl.int64)
    mask_k = tl.full((16,), 16, tl.int64)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c64_i64 = tl.full((), 64, tl.int64)
    cst_2 = tl.full((128,), 1024, tl.int32)
    cst_3 = tl.full((16,), 64, tl.int32)
    cst_4 = tl.full((16, 1), 256, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    o_v = tl.full((), 32, tl.int64)
    c16_i64 = tl.full((), 16, tl.int64)
    c4_i64 = tl.full((), 4, tl.int64)
    c4_i32 = tl.full((), 4, tl.int32)
    adjRoot = tl.program_id(0)
    adjFactor = tl.full((), 4, tl.int32)
    v0 = adjRoot * adjFactor
    v1 = v0.to(tl.int64)
    v2 = tl.program_id(1)
    v3 = v2.to(tl.int64)
    v4 = tl.program_id(2)
    v5 = v4.to(tl.int64)
    v6 = v5 // c4_i64
    v7 = v5 % c4_i64
    v8 = T.to(tl.int64)
    v9 = v6 * v8
    all = T * c4_i32
    o_k = v3 * c16_i64
    o_k_5 = tl.arange(0, 16)
    o_k_6 = o_k_5.to(tl.int64)
    o_k_7 = tl.broadcast_to(o_k, (16,))
    o_k_8 = o_k_7 + o_k_6
    o_v_9 = v1 * o_v
    o_v_10 = tl.arange(0, 128)
    o_v_11 = o_v_10.to(tl.int64)
    o_v_12 = tl.broadcast_to(o_v_9, (128,))
    o_v_13 = o_v_12 + o_v_11
    p_q = v9 * c64_i64
    p_q_14 = v7 * c16_i64
    p_q_15 = p_q + p_q_14
    p_q_16 = (q + p_q_15)
    p_q_17 = tl.broadcast_to(p_q_16, (16,))
    p_q_18 = (p_q_17 + o_k_8)
    p_k = (k + p_q_15)
    p_k_19 = tl.broadcast_to(p_k, (16,))
    p_k_20 = (p_k_19 + o_k_8)
    p_v = v9 * c1024_i64
    p_v_21 = v7 * c256_i64
    p_v_22 = p_v + p_v_21
    p_v_23 = (v + p_v_22)
    p_v_24 = tl.broadcast_to(p_v_23, (128,))
    p_v_25 = (p_v_24 + o_v_13)
    p_w = (w + p_q_15)
    p_w_26 = tl.broadcast_to(p_w, (16,))
    p_w_27 = (p_w_26 + o_k_8)
    p_o = all.to(tl.int64)
    p_o_28 = v3 * p_o
    p_o_29 = p_o_28 + v9
    p_o_30 = p_o_29 * c1024_i64
    p_o_31 = p_o_30 + p_v_21
    p_o_32 = (o + p_o_31)
    p_o_33 = tl.broadcast_to(p_o_32, (128,))
    p_o_34 = (p_o_33 + o_v_13)
    p_u = (u + p_q_14)
    p_u_35 = tl.broadcast_to(p_u, (16,))
    p_u_36 = (p_u_35 + o_k_8)
    mask_k_37 = o_k_8 < mask_k
    mask_v_38 = o_v_13 < mask_v
    mask_h = tl.expand_dims(mask_k_37, 1)
    mask_h_39 = tl.expand_dims(mask_v_38, 0)
    mask_h_40 = tl.broadcast_to(mask_h, (16, 128))
    mask_h_41 = tl.broadcast_to(mask_h_39, (16, 128))
    mask_h_42 = mask_h_40 & mask_h_41
    b_u = tl.load(p_u_36, mask=mask_k_37, other=cst_1)
    b_u_43 = b_u.to(tl.float32)
    p_h0 = v5 * c4096_i64
    p_h0_44 = (h0 + p_h0)
    p_h0_45 = tl.expand_dims(o_k_8, 1)
    p_h0_46 = p_h0_45 * cst_4
    p_h0_47 = tl.broadcast_to(p_h0_44, (16, 1))
    p_h0_48 = (p_h0_47 + p_h0_46)
    p_h0_49 = tl.expand_dims(o_v_13, 0)
    p_h0_50 = tl.broadcast_to(p_h0_48, (16, 128))
    p_h0_51 = tl.broadcast_to(p_h0_49, (16, 128))
    p_h0_52 = (p_h0_50 + p_h0_51)
    b_h_53 = tl.load(p_h0_52, mask=mask_h_42, other=b_h_0)
    b_h_54 = b_h_53.to(tl.float32)
    b_h_55 = b_h_54 + b_h
    b_q = tl.broadcast_to(scale, (16,))
    b_o = tl.expand_dims(b_u_43, 1)
    b_o_56 = tl.broadcast_to(b_o, (16, 128))
    p_q_62, p_k_63, p_v_64, p_w_65, p_o_66, b_h_67 = p_q_18, p_k_20, p_v_25, p_w_27, p_o_34, b_h_55
    for _ in tl.range(c0_i32, T, c1_i32):
        b_q_68 = tl.load(p_q_62, mask=mask_k_37, other=cst_1)
        b_q_69 = b_q_68.to(tl.float32)
        b_q_70 = b_q_69 * b_q
        b_k = tl.load(p_k_63, mask=mask_k_37, other=cst_1)
        b_k_71 = b_k.to(tl.float32)
        b_v = tl.load(p_v_64, mask=mask_v_38, other=cst)
        b_v_72 = b_v.to(tl.float32)
        b_w = tl.load(p_w_65, mask=mask_k_37, other=cst_1)
        b_w_73 = b_w.to(tl.float32)
        b_kv = tl.expand_dims(b_k_71, 1)
        b_kv_74 = tl.expand_dims(b_v_72, 0)
        b_kv_75 = tl.broadcast_to(b_kv, (16, 128))
        b_kv_76 = tl.broadcast_to(b_kv_74, (16, 128))
        b_kv_77 = b_kv_75 * b_kv_76
        b_o_78 = b_kv_77 * b_o_56
        b_o_79 = b_h_67 + b_o_78
        b_o_80 = tl.expand_dims(b_q_70, 1)
        b_o_81 = tl.broadcast_to(b_o_80, (16, 128))
        b_o_82 = b_o_79 * b_o_81
        b_o_83 = tl.sum(b_o_82, axis=0)
        b_h_84 = tl.exp(b_w_73)
        b_h_85 = tl.expand_dims(b_h_84, 1)
        b_h_86 = tl.broadcast_to(b_h_85, (16, 128))
        b_h_87 = b_h_67 * b_h_86
        b_h_88 = b_h_87 + b_kv_77
        tl.store(p_o_66, b_o_83, mask=mask_v_38)
        p_q_89 = (p_q_62 + cst_3)
        p_k_90 = (p_k_63 + cst_3)
        p_v_91 = (p_v_64 + cst_2)
        p_w_92 = (p_w_65 + cst_3)
        p_o_93 = (p_o_66 + cst_2)
        p_q_62, p_k_63, p_v_64, p_w_65, p_o_66, b_h_67 = p_q_89, p_k_90, p_v_91, p_w_92, p_o_93, b_h_88
    b_h_57_result0, b_h_57_result1, b_h_57_result2, b_h_57_result3, b_h_57_result4, b_h_57_result5 = p_q_62, p_k_63, p_v_64, p_w_65, p_o_66, b_h_67
    p_ht = (ht + p_h0)
    p_ht_58 = tl.broadcast_to(p_ht, (16, 1))
    p_ht_59 = (p_ht_58 + p_h0_46)
    p_ht_60 = tl.broadcast_to(p_ht_59, (16, 128))
    p_ht_61 = (p_ht_60 + p_h0_51)
    tl.store(p_ht_61, b_h_57_result5, mask=mask_h_42)
    return
