"""Reconstructed from merged.ttir for fl046.

Specialized to spec.json and physical grid (4, 8, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 b2b0a1c28dc73f456fa7e0a22ad43b95562f20b6dec820457b9b8361ad297d56
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def fused_recurrent_gated_delta_rule_fwd_kernel(
    q,
    k,
    v,
    g,
    gk,
    gv,
    beta,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    cu_seqlens,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_GV: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_GATE_IN_KERNEL: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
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
    c64_i32 = tl.full((), 64, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    adjRoot = tl.program_id(0)
    adjFactor = tl.full((), 2, tl.int32)
    v0 = adjRoot * adjFactor
    v1 = tl.program_id(1)
    v2 = v1 // c4_i32
    v3 = v1 % c4_i32
    v4 = v2 * T
    o_k = tl.arange(0, 64)
    o_v = v0 * c8_i32
    o_v_3 = tl.arange(0, 16)
    o_v_4 = tl.broadcast_to(o_v, (16,))
    o_v_5 = o_v_4 + o_v_3
    p_q = v4 * c4_i32
    p_q_6 = p_q + v3
    p_q_7 = p_q_6 * c64_i32
    p_q_8 = (q + p_q_7)
    p_q_9 = tl.broadcast_to(p_q_8, (64,))
    p_q_10 = (p_q_9 + o_k)
    p_k = (k + p_q_7)
    p_k_11 = tl.broadcast_to(p_k, (64,))
    p_k_12 = (p_k_11 + o_k)
    p_v = (v + p_q_7)
    p_v_13 = tl.broadcast_to(p_v, (16,))
    p_v_14 = (p_v_13 + o_v_5)
    p_g = (g + p_q)
    p_g_15 = (p_g + v3)
    p_beta = (beta + p_q)
    p_beta_16 = (p_beta + v3)
    p_o = (o + p_q_7)
    p_o_17 = tl.broadcast_to(p_o, (16,))
    p_o_18 = (p_o_17 + o_v_5)
    mask_k_19 = o_k < mask_k
    mask_v_20 = o_v_5 < mask_v
    b_q = tl.broadcast_to(scale, (64,))
    p_q_22, p_k_23, p_v_24, p_g_25, p_beta_26, p_o_27, b_h_28 = p_q_10, p_k_12, p_v_14, p_g_15, p_beta_16, p_o_18, b_h
    for _ in tl.range(c0_i32, T, c1_i32):
        b_q_29 = tl.load(p_q_22, mask=mask_k_19, other=cst_0)
        b_q_30 = b_q_29.to(tl.float32)
        b_k = tl.load(p_k_23, mask=mask_k_19, other=cst_0)
        b_k_31 = b_k.to(tl.float32)
        b_v = tl.load(p_v_24, mask=mask_v_20, other=cst)
        b_v_32 = b_v.to(tl.float32)
        b_q_33 = b_q_30 * b_q
        b_beta = tl.load(p_beta_26)
        b_g = tl.load(p_g_25)
        b_h_34 = tl.exp(b_g)
        b_h_35 = tl.broadcast_to(b_h_34, (64, 16))
        b_h_36 = b_h_28 * b_h_35
        b_v_37 = tl.expand_dims(b_k_31, 1)
        b_v_38 = tl.broadcast_to(b_v_37, (64, 16))
        b_v_39 = b_h_36 * b_v_38
        b_v_40 = tl.sum(b_v_39, axis=0)
        b_v_41 = b_v_32 - b_v_40
        b_v_42 = tl.broadcast_to(b_beta, (16,))
        b_v_43 = b_v_42 * b_v_41
        b_h_44 = tl.expand_dims(b_v_43, 0)
        b_h_45 = tl.broadcast_to(b_h_44, (64, 16))
        b_h_46 = b_v_38 * b_h_45
        b_h_47 = b_h_36 + b_h_46
        b_o = tl.expand_dims(b_q_33, 1)
        b_o_48 = tl.broadcast_to(b_o, (64, 16))
        b_o_49 = b_h_47 * b_o_48
        b_o_50 = tl.sum(b_o_49, axis=0)
        v5 = b_o_50.to(tl.float16)
        tl.store(p_o_27, v5, mask=mask_v_20)
        p_q_51 = (p_q_22 + cst_2)
        p_k_52 = (p_k_23 + cst_2)
        p_v_53 = (p_v_24 + cst_1)
        p_g_54 = (p_g_25 + c4_i32)
        p_beta_55 = (p_beta_26 + c4_i32)
        p_o_56 = (p_o_27 + cst_1)
        p_q_22, p_k_23, p_v_24, p_g_25, p_beta_26, p_o_27, b_h_28 = p_q_51, p_k_52, p_v_53, p_g_54, p_beta_55, p_o_56, b_h_47
    b_h_21_result0, b_h_21_result1, b_h_21_result2, b_h_21_result3, b_h_21_result4, b_h_21_result5, b_h_21_result6 = p_q_22, p_k_23, p_v_24, p_g_25, p_beta_26, p_o_27, b_h_28
    return
