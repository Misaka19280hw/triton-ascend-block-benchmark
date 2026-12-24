"""Reconstructed from merged.ttir for fl103.

Specialized to spec.json and physical grid (224, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 515f1c3dacb8668c61b6873fb61265fcc0e24ed5b291b87a6ad48b41a99b2026
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['N', 'T'])
def fused_recurrent_kda_fwd_kernel(
    q,
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    cu_seqlens,
    ssm_state_indices,
    num_accepted_tokens,
    lower_bound,
    scale: tl.constexpr,
    N: tl.int64,
    T: tl.int64,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    stride_indices_tok: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    INPLACE_FINAL_STATE: tl.constexpr,
    IS_BETA_HEADWISE: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    HAS_DT_BIAS: tl.constexpr,
    USE_GATE_IN_KERNEL: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
    APPLY_BETA_SIGMOID: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    num_stages: tl.constexpr,
):
    cst = tl.full((8, 256), 0.000000e+00, tl.float32)
    cst_0 = tl.full((256,), 0.000000e+00, tl.float16)
    cst_1 = tl.full((8,), 0.000000e+00, tl.float16)
    c1_i64 = tl.full((), 1, tl.int64)
    c0_i64 = tl.full((), 0, tl.int64)
    cst_2 = tl.full((256,), 1024, tl.int32)
    cst_3 = tl.full((8,), 32, tl.int32)
    cst_4 = tl.full((8,), 0.353553385, tl.float32)
    cst_5 = tl.full((256,), 256, tl.int32)
    cst_6 = tl.full((8,), 8, tl.int32)
    c256_i64 = tl.full((), 256, tl.int64)
    c8_i64 = tl.full((), 8, tl.int64)
    c4_i64 = tl.full((), 4, tl.int64)
    c32_i32 = tl.full((), 32, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    physical = tl.program_id(0)
    extent = tl.full((), 8, tl.int32)
    pid = physical * extent
    i_v = pid % c8_i32
    i_nh = pid // c8_i32
    v0 = i_nh // c4_i32
    v1 = i_nh % c4_i32
    v2 = v0.to(tl.int64)
    v3 = v2 * T
    v4 = T == c0_i64
    if v4:
        return
    else:
        o_k = tl.arange(0, 8)
        o_v = i_v * c32_i32
        o_v_7 = tl.arange(0, 256)
        o_v_8 = tl.broadcast_to(o_v, (256,))
        o_v_9 = o_v_8 + o_v_7
        p_q = v3 * c4_i64
        p_q_10 = v1.to(tl.int64)
        p_q_11 = p_q + p_q_10
        p_q_12 = p_q_11 * c8_i64
        p_q_13 = (q + p_q_12)
        p_q_14 = tl.broadcast_to(p_q_13, (8,))
        p_q_15 = (p_q_14 + o_k)
        p_k = (k + p_q_12)
        p_k_16 = tl.broadcast_to(p_k, (8,))
        p_k_17 = (p_k_16 + o_k)
        p_v = p_q_11 * c256_i64
        p_v_18 = (v + p_v)
        p_v_19 = tl.broadcast_to(p_v_18, (256,))
        p_v_20 = (p_v_19 + o_v_9)
        p_beta = (beta + p_q)
        p_beta_21 = (p_beta + v1)
        p_g = (g + p_q_12)
        p_g_22 = tl.broadcast_to(p_g, (8,))
        p_g_23 = (p_g_22 + o_k)
        p_o = (o + p_v)
        p_o_24 = tl.broadcast_to(p_o, (256,))
        p_o_25 = (p_o_24 + o_v_9)
        mask_k = o_k < cst_6
        mask_v = o_v_9 < cst_5
        p_q_26, p_k_27, p_v_28, p_beta_29, p_g_30, p_o_31, b_h_32 = p_q_15, p_k_17, p_v_20, p_beta_21, p_g_23, p_o_25, cst
        for i_t in tl.range(c0_i64, T, c1_i64, num_stages=2):
            b_q = tl.load(p_q_26, mask=mask_k, other=cst_1, eviction_policy='evict_last')
            b_q_33 = b_q.to(tl.float32)
            b_k = tl.load(p_k_27, mask=mask_k, other=cst_1, eviction_policy='evict_last')
            b_k_34 = b_k.to(tl.float32)
            b_v = tl.load(p_v_28, mask=mask_v, other=cst_0, eviction_policy='evict_first')
            b_v_35 = b_v.to(tl.float32)
            b_q_36 = b_q_33 * cst_4
            b_g = tl.load(p_g_30, eviction_policy='evict_last')
            b_h_37 = tl.expand_dims(b_g, 1)
            b_h_38 = tl.exp(b_h_37)
            b_h_39 = tl.broadcast_to(b_h_38, (8, 256))
            b_h_40 = b_h_32 * b_h_39
            b_v_41 = tl.expand_dims(b_k_34, 1)
            b_v_42 = tl.broadcast_to(b_v_41, (8, 256))
            b_v_43 = b_h_40 * b_v_42
            b_v_44 = tl.sum(b_v_43, axis=0)
            b_v_45 = b_v_35 - b_v_44
            b_beta = tl.load(p_beta_29, eviction_policy='evict_last')
            b_v_46 = tl.broadcast_to(b_beta, (256,))
            b_v_47 = b_v_45 * b_v_46
            b_h_48 = tl.expand_dims(b_v_47, 0)
            b_h_49 = tl.broadcast_to(b_h_48, (8, 256))
            b_h_50 = b_v_42 * b_h_49
            b_h_51 = b_h_40 + b_h_50
            b_o = tl.expand_dims(b_q_36, 1)
            b_o_52 = tl.broadcast_to(b_o, (8, 256))
            b_o_53 = b_h_51 * b_o_52
            b_o_54 = tl.sum(b_o_53, axis=0)
            v5 = b_o_54.to(tl.float16)
            tl.store(p_o_31, v5, mask=mask_v, eviction_policy='evict_first')
            p_q_55 = (p_q_26 + cst_3)
            p_k_56 = (p_k_27 + cst_3)
            p_o_57 = (p_o_31 + cst_2)
            p_v_58 = (p_v_28 + cst_2)
            p_g_59 = (p_g_30 + cst_3)
            p_beta_60 = (p_beta_29 + c4_i32)
            p_q_26, p_k_27, p_v_28, p_beta_29, p_g_30, p_o_31, b_h_32 = p_q_55, p_k_56, p_v_58, p_beta_60, p_g_59, p_o_57, b_h_51
        b_h_result0, b_h_result1, b_h_result2, b_h_result3, b_h_result4, b_h_result5, b_h_result6 = p_q_26, p_k_27, p_v_28, p_beta_29, p_g_30, p_o_31, b_h_32
        return
