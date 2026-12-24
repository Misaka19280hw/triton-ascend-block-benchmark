"""Reconstructed from merged.ttir for gc106.

Specialized to spec.json and physical grid (4, 4, 16).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 4cb5c445c6b07ab63fece0824ac886332c7b7f60573c3fc71b8d6b1197d67f41
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def fused_recurrent_rwkv6_bwd_kernel_dq(
    k,
    v,
    w,
    u,
    do,
    dq,
    dq1,
    h0,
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
    IS_VARLEN: tl.constexpr,
):
    b_h = tl.full((64, 64), 0.000000e+00, tl.float32)
    cst = tl.full((64,), 0.000000e+00, tl.float32)
    cst_0 = tl.full((64,), 0.000000e+00, tl.float16)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    b_h_1 = tl.full((64, 64), 0.000000e+00, tl.float16)
    p_h0 = tl.full((), 65536, tl.int64)
    cst_2 = tl.full((64,), 0.000000e+00, tl.float16)
    mask_v = tl.full((64,), 256, tl.int64)
    mask_k = tl.full((64,), 256, tl.int64)
    c1024_i64 = tl.full((), 1024, tl.int64)
    cst_3 = tl.full((64,), 1024, tl.int32)
    cst_4 = tl.full((64,), 1024, tl.int32)
    p_h0_5 = tl.full((64, 1), 256, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    o_v = tl.full((), 64, tl.int64)
    o_k = tl.full((), 16, tl.int64)
    c4_i64 = tl.full((), 4, tl.int64)
    c4_i32 = tl.full((), 4, tl.int32)
    v0 = tl.program_id(0)
    v1 = v0.to(tl.int64)
    adjRoot = tl.program_id(1)
    adjFactor = tl.full((), 4, tl.int32)
    v2 = adjRoot * adjFactor
    v3 = v2.to(tl.int64)
    v4 = tl.program_id(2)
    v5 = v4.to(tl.int64)
    v6 = v5 // c4_i64
    v7 = v5 % c4_i64
    v8 = T.to(tl.int64)
    v9 = v6 * v8
    all = T * c4_i32
    o_k_6 = v3 * o_k
    o_k_7 = tl.arange(0, 64)
    o_k_8 = o_k_7.to(tl.int64)
    o_k_9 = tl.broadcast_to(o_k_6, (64,))
    o_k_10 = o_k_9 + o_k_8
    o_v_11 = v1 * o_v
    o_v_12 = tl.arange(0, 64)
    o_v_13 = o_v_12.to(tl.int64)
    o_v_14 = tl.broadcast_to(o_v_11, (64,))
    o_v_15 = o_v_14 + o_v_13
    p_k = v9 * c1024_i64
    p_k_16 = v7 * c256_i64
    p_k_17 = p_k + p_k_16
    p_k_18 = (k + p_k_17)
    p_k_19 = tl.broadcast_to(p_k_18, (64,))
    p_k_20 = (p_k_19 + o_k_10)
    p_v = (v + p_k_17)
    p_v_21 = tl.broadcast_to(p_v, (64,))
    p_v_22 = (p_v_21 + o_v_15)
    p_w = (w + p_k_17)
    p_w_23 = tl.broadcast_to(p_w, (64,))
    p_w_24 = (p_w_23 + o_k_10)
    p_do = (do + p_k_17)
    p_do_25 = tl.broadcast_to(p_do, (64,))
    p_do_26 = (p_do_25 + o_v_15)
    p_dq = all.to(tl.int64)
    p_dq_27 = v1 * p_dq
    p_dq_28 = p_dq_27 + v9
    p_dq_29 = p_dq_28 * c1024_i64
    p_dq_30 = p_dq_29 + p_k_16
    p_dq_31 = (dq + p_dq_30)
    p_dq_32 = tl.broadcast_to(p_dq_31, (64,))
    p_dq_33 = (p_dq_32 + o_k_10)
    p_dq1 = (dq1 + p_dq_30)
    p_dq1_34 = tl.broadcast_to(p_dq1, (64,))
    p_dq1_35 = (p_dq1_34 + o_k_10)
    p_u = (u + p_k_16)
    p_u_36 = tl.broadcast_to(p_u, (64,))
    p_u_37 = (p_u_36 + o_k_10)
    mask_k_38 = o_k_10 < mask_k
    mask_v_39 = o_v_15 < mask_v
    mask_h = tl.expand_dims(mask_k_38, 1)
    mask_h_40 = tl.expand_dims(mask_v_39, 0)
    mask_h_41 = tl.broadcast_to(mask_h, (64, 64))
    mask_h_42 = tl.broadcast_to(mask_h_40, (64, 64))
    mask_h_43 = mask_h_41 & mask_h_42
    b_u = tl.load(p_u_37, mask=mask_k_38, other=cst_2)
    b_u_44 = b_u.to(tl.float32)
    p_h0_45 = v5 * p_h0
    p_h0_46 = (h0 + p_h0_45)
    p_h0_47 = tl.expand_dims(o_k_10, 1)
    p_h0_48 = p_h0_47 * p_h0_5
    p_h0_49 = tl.broadcast_to(p_h0_46, (64, 1))
    p_h0_50 = (p_h0_49 + p_h0_48)
    p_h0_51 = tl.expand_dims(o_v_15, 0)
    p_h0_52 = tl.broadcast_to(p_h0_50, (64, 64))
    p_h0_53 = tl.broadcast_to(p_h0_51, (64, 64))
    p_h0_54 = (p_h0_52 + p_h0_53)
    b_h_55 = tl.load(p_h0_54, mask=mask_h_43, other=b_h_1)
    b_h_56 = b_h_55.to(tl.float32)
    b_h_57 = b_h_56 + b_h
    b_dq = tl.expand_dims(b_u_44, 1)
    b_dq_58 = tl.broadcast_to(b_dq, (64, 64))
    b_dq_59 = tl.broadcast_to(scale, (64,))
    p_k_61, p_v_62, p_w_63, p_do_64, p_dq_65, p_dq1_66, b_h_67 = p_k_20, p_v_22, p_w_24, p_do_26, p_dq_33, p_dq1_35, b_h_57
    for _ in tl.range(c0_i32, T, c1_i32):
        b_k = tl.load(p_k_61, mask=mask_k_38, other=cst_2)
        b_k_68 = b_k.to(tl.float32)
        b_v = tl.load(p_v_62, mask=mask_v_39, other=cst_0)
        b_v_69 = b_v.to(tl.float32)
        b_w = tl.load(p_w_63, mask=mask_k_38, other=cst)
        b_do = tl.load(p_do_64, mask=mask_v_39, other=cst_0)
        b_do_70 = b_do.to(tl.float32)
        b_kv = tl.expand_dims(b_k_68, 1)
        b_kv_71 = tl.expand_dims(b_v_69, 0)
        b_kv_72 = tl.broadcast_to(b_kv, (64, 64))
        b_kv_73 = tl.broadcast_to(b_kv_71, (64, 64))
        b_kv_74 = b_kv_72 * b_kv_73
        b_hq = tl.expand_dims(b_do_70, 0)
        b_hq_75 = tl.broadcast_to(b_hq, (64, 64))
        b_hq_76 = b_h_67 * b_hq_75
        b_dq_77 = b_kv_74 * b_dq_58
        b_dq_78 = b_dq_77 * b_hq_75
        b_dq_79 = b_hq_76 + b_dq_78
        b_dq_80 = tl.sum(b_dq_79, axis=1)
        b_dq_81 = b_dq_80 * b_dq_59
        b_dq1 = tl.sum(b_hq_76, axis=1)
        b_h_82 = tl.exp(b_w)
        b_h_83 = tl.expand_dims(b_h_82, 1)
        b_h_84 = tl.broadcast_to(b_h_83, (64, 64))
        b_h_85 = b_h_67 * b_h_84
        b_h_86 = b_h_85 + b_kv_74
        tl.store(p_dq_65, b_dq_81, mask=mask_k_38)
        tl.store(p_dq1_66, b_dq1, mask=mask_k_38)
        p_k_87 = (p_k_61 + cst_4)
        p_v_88 = (p_v_62 + cst_3)
        p_w_89 = (p_w_63 + cst_4)
        p_do_90 = (p_do_64 + cst_3)
        p_dq_91 = (p_dq_65 + cst_4)
        p_dq1_92 = (p_dq1_66 + cst_4)
        p_k_61, p_v_62, p_w_63, p_do_64, p_dq_65, p_dq1_66, b_h_67 = p_k_87, p_v_88, p_w_89, p_do_90, p_dq_91, p_dq1_92, b_h_86
    b_h_60_result0, b_h_60_result1, b_h_60_result2, b_h_60_result3, b_h_60_result4, b_h_60_result5, b_h_60_result6 = p_k_61, p_v_62, p_w_63, p_do_64, p_dq_65, p_dq1_66, b_h_67
    return
