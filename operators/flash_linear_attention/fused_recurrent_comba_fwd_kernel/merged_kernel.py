"""Reconstructed from merged.ttir for fl016.

Specialized to spec.json and physical grid (1, 4, 8).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 5221d88374ccb288cdafc6aafd5dd8e38eedd812cf99baabf34a7953b35d67a9
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def fused_recurrent_comba_fwd_kernel(
    q,
    k,
    p,
    v,
    g,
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
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    b_h = tl.full((64, 16), 0.000000e+00, tl.float32)
    cst = tl.full((16,), 0.000000e+00, tl.float16)
    cst_0 = tl.full((64,), 0.000000e+00, tl.float16)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst_1 = tl.full((16,), 256, tl.int32)
    cst_2 = tl.full((64,), 256, tl.int32)
    mask_v = tl.full((16,), 64, tl.int32)
    mask_k = tl.full((64,), 64, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c2_i32 = tl.full((), 2, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    v0 = tl.program_id(0)
    adjRoot = tl.program_id(1)
    adjFactor = tl.full((), 2, tl.int32)
    v1 = adjRoot * adjFactor
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    v5 = v3 * T
    all = T * c2_i32
    o_k = v0 * c64_i32
    o_k_3 = tl.arange(0, 64)
    o_k_4 = tl.broadcast_to(o_k, (64,))
    o_k_5 = o_k_4 + o_k_3
    o_v = v1 * c8_i32
    o_v_6 = tl.arange(0, 16)
    o_v_7 = tl.broadcast_to(o_v, (16,))
    o_v_8 = o_v_7 + o_v_6
    p_q = v5 * c4_i32
    p_q_9 = p_q + v4
    p_q_10 = p_q_9 * c64_i32
    p_q_11 = (q + p_q_10)
    p_q_12 = tl.broadcast_to(p_q_11, (64,))
    p_q_13 = (p_q_12 + o_k_5)
    p_k = (k + p_q_10)
    p_k_14 = tl.broadcast_to(p_k, (64,))
    p_k_15 = (p_k_14 + o_k_5)
    p_v = (v + p_q_10)
    p_v_16 = tl.broadcast_to(p_v, (16,))
    p_v_17 = (p_v_16 + o_v_8)
    p_p = (p + p_q_10)
    p_p_18 = tl.broadcast_to(p_p, (64,))
    p_p_19 = (p_p_18 + o_k_5)
    p_beta = (beta + p_q)
    p_beta_20 = (p_beta + v4)
    p_g = (g + p_q)
    p_g_21 = (p_g + v4)
    p_o = v0 * all
    p_o_22 = p_o + v5
    p_o_23 = p_o_22 * c4_i32
    p_o_24 = p_o_23 + v4
    p_o_25 = p_o_24 * c64_i32
    p_o_26 = (o + p_o_25)
    p_o_27 = tl.broadcast_to(p_o_26, (16,))
    p_o_28 = (p_o_27 + o_v_8)
    mask_k_29 = o_k_5 < mask_k
    mask_v_30 = o_v_8 < mask_v
    b_q = tl.broadcast_to(scale, (64,))
    p_q_32, p_k_33, p_v_34, p_p_35, p_beta_36, p_g_37, p_o_38, b_h_39 = p_q_13, p_k_15, p_v_17, p_p_19, p_beta_20, p_g_21, p_o_28, b_h
    for _ in tl.range(c0_i32, T, c1_i32):
        b_q_40 = tl.load(p_q_32, mask=mask_k_29, other=cst_0)
        b_q_41 = b_q_40.to(tl.float32)
        b_k = tl.load(p_k_33, mask=mask_k_29, other=cst_0)
        b_k_42 = b_k.to(tl.float32)
        b_v = tl.load(p_v_34, mask=mask_v_30, other=cst)
        b_v_43 = b_v.to(tl.float32)
        b_p = tl.load(p_p_35, mask=mask_k_29, other=cst_0)
        b_p_44 = b_p.to(tl.float32)
        b_g = tl.load(p_g_37)
        b_q_45 = b_q_41 * b_q
        b_v_46 = tl.expand_dims(b_p_44, 1)
        b_v_47 = tl.broadcast_to(b_v_46, (64, 16))
        b_v_48 = b_h_39 * b_v_47
        b_v_49 = tl.sum(b_v_48, axis=0)
        b_v_50 = b_v_43 - b_v_49
        b_h_51 = tl.exp(b_g)
        b_h_52 = tl.broadcast_to(b_h_51, (64, 16))
        b_h_53 = b_h_39 * b_h_52
        b_beta = tl.load(p_beta_36)
        b_v_54 = tl.broadcast_to(b_beta, (16,))
        b_v_55 = b_v_50 * b_v_54
        b_h_56 = tl.expand_dims(b_k_42, 1)
        b_h_57 = tl.expand_dims(b_v_55, 0)
        b_h_58 = tl.broadcast_to(b_h_56, (64, 16))
        b_h_59 = tl.broadcast_to(b_h_57, (64, 16))
        b_h_60 = b_h_58 * b_h_59
        b_h_61 = b_h_53 + b_h_60
        b_o = tl.expand_dims(b_q_45, 1)
        b_o_62 = tl.broadcast_to(b_o, (64, 16))
        b_o_63 = b_h_61 * b_o_62
        b_o_64 = tl.sum(b_o_63, axis=0)
        v6 = b_o_64.to(tl.float16)
        tl.store(p_o_38, v6, mask=mask_v_30)
        p_q_65 = (p_q_32 + cst_2)
        p_k_66 = (p_k_33 + cst_2)
        p_o_67 = (p_o_38 + cst_1)
        p_v_68 = (p_v_34 + cst_1)
        p_p_69 = (p_p_35 + cst_2)
        p_g_70 = (p_g_37 + c4_i32)
        p_beta_71 = (p_beta_36 + c4_i32)
        p_q_32, p_k_33, p_v_34, p_p_35, p_beta_36, p_g_37, p_o_38, b_h_39 = p_q_65, p_k_66, p_v_68, p_p_69, p_beta_71, p_g_70, p_o_67, b_h_61
    b_h_31_result0, b_h_31_result1, b_h_31_result2, b_h_31_result3, b_h_31_result4, b_h_31_result5, b_h_31_result6, b_h_31_result7 = p_q_32, p_k_33, p_v_34, p_p_35, p_beta_36, p_g_37, p_o_38, b_h_39
    return
