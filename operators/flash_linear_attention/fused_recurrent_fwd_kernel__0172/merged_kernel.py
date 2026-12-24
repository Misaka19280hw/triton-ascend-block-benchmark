"""Reconstructed from merged.ttir for fl031.

Specialized to spec.json and physical grid (1, 1, 224).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 65bd5923e44f0a255f4b501b18c2d3c249844fd140ff8dde09ced6d06426d701
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['B', 'T'])
def fused_recurrent_fwd_kernel(
    q,
    k,
    v,
    g,
    g_gamma,
    gk,
    gv,
    o,
    h0,
    ht,
    cu_seqlens,
    scale,
    B,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    REVERSE: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_GV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
):
    b_h = tl.full((8, 256), 0.000000e+00, tl.float32)
    cst = tl.full((256,), 0.000000e+00, tl.float16)
    cst_0 = tl.full((8,), 0.000000e+00, tl.float16)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    m_v = tl.full((256,), 256, tl.int64)
    m_k = tl.full((8,), 8, tl.int64)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c32_i64 = tl.full((), 32, tl.int64)
    cst_1 = tl.full((256,), 1024, tl.int32)
    cst_2 = tl.full((8,), 32, tl.int32)
    c256_i64 = tl.full((), 256, tl.int64)
    o_v = tl.full((), 64, tl.int64)
    c8_i64 = tl.full((), 8, tl.int64)
    c4_i64 = tl.full((), 4, tl.int64)
    c4_i32 = tl.full((), 4, tl.int32)
    physical = tl.program_id(0)
    extent = tl.full((), 4, tl.int32)
    v0 = physical * extent
    v1 = v0.to(tl.int64)
    v2 = tl.program_id(1)
    v3 = v2.to(tl.int64)
    v4 = tl.program_id(2)
    v5 = v4.to(tl.int64)
    v6 = v5 // c4_i64
    v7 = v5 % c4_i64
    all = B * T
    v8 = T.to(tl.int64)
    v9 = v6 * v8
    o_k = v3 * c8_i64
    o_k_3 = tl.arange(0, 8)
    o_k_4 = o_k_3.to(tl.int64)
    o_k_5 = tl.broadcast_to(o_k, (8,))
    o_k_6 = o_k_5 + o_k_4
    o_v_7 = v1 * o_v
    o_v_8 = tl.arange(0, 256)
    o_v_9 = o_v_8.to(tl.int64)
    o_v_10 = tl.broadcast_to(o_v_7, (256,))
    o_v_11 = o_v_10 + o_v_9
    p_q = v9 * c32_i64
    p_q_12 = v7 * c8_i64
    p_q_13 = p_q + p_q_12
    p_q_14 = (q + p_q_13)
    p_q_15 = tl.broadcast_to(p_q_14, (8,))
    p_q_16 = (p_q_15 + o_k_6)
    p_k = (k + p_q_13)
    p_k_17 = tl.broadcast_to(p_k, (8,))
    p_k_18 = (p_k_17 + o_k_6)
    p_v = v9 * c1024_i64
    p_v_19 = v7 * c256_i64
    p_v_20 = p_v + p_v_19
    p_v_21 = (v + p_v_20)
    p_v_22 = tl.broadcast_to(p_v_21, (256,))
    p_v_23 = (p_v_22 + o_v_11)
    p_o = all.to(tl.int64)
    p_o_24 = v3 * p_o
    p_o_25 = p_o_24 + v9
    p_o_26 = p_o_25 * c1024_i64
    p_o_27 = p_o_26 + p_v_19
    p_o_28 = (o + p_o_27)
    p_o_29 = tl.broadcast_to(p_o_28, (256,))
    p_o_30 = (p_o_29 + o_v_11)
    p_g = v9 * c4_i64
    p_g_31 = p_g + v7
    p_g_32 = (g + p_g_31)
    m_k_33 = o_k_6 < m_k
    m_v_34 = o_v_11 < m_v
    b_q = tl.broadcast_to(scale, (8,))
    p_q_36, p_k_37, p_v_38, p_o_39, p_g_40, b_h_41 = p_q_16, p_k_18, p_v_23, p_o_30, p_g_32, b_h
    for _ in tl.range(c0_i32, T, c1_i32):
        b_q_42 = tl.load(p_q_36, mask=m_k_33, other=cst_0)
        b_q_43 = b_q_42.to(tl.float32)
        b_q_44 = b_q_43 * b_q
        b_k = tl.load(p_k_37, mask=m_k_33, other=cst_0)
        b_k_45 = b_k.to(tl.float32)
        b_v = tl.load(p_v_38, mask=m_v_34, other=cst)
        b_v_46 = b_v.to(tl.float32)
        b_g = tl.load(p_g_40)
        b_h_47 = tl.exp(b_g)
        b_h_48 = tl.broadcast_to(b_h_47, (8, 256))
        b_h_49 = b_h_41 * b_h_48
        b_h_50 = tl.expand_dims(b_k_45, 1)
        b_h_51 = tl.expand_dims(b_v_46, 0)
        b_h_52 = tl.broadcast_to(b_h_50, (8, 256))
        b_h_53 = tl.broadcast_to(b_h_51, (8, 256))
        b_h_54 = b_h_52 * b_h_53
        b_h_55 = b_h_49 + b_h_54
        b_o = tl.expand_dims(b_q_44, 1)
        b_o_56 = tl.broadcast_to(b_o, (8, 256))
        b_o_57 = b_h_55 * b_o_56
        b_o_58 = tl.sum(b_o_57, axis=0)
        tl.store(p_o_39, b_o_58, mask=m_v_34)
        p_q_59 = (p_q_36 + cst_2)
        p_k_60 = (p_k_37 + cst_2)
        p_v_61 = (p_v_38 + cst_1)
        p_o_62 = (p_o_39 + cst_1)
        p_g_63 = (p_g_40 + c4_i32)
        p_q_36, p_k_37, p_v_38, p_o_39, p_g_40, b_h_41 = p_q_59, p_k_60, p_v_61, p_o_62, p_g_63, b_h_55
    b_h_35_result0, b_h_35_result1, b_h_35_result2, b_h_35_result3, b_h_35_result4, b_h_35_result5 = p_q_36, p_k_37, p_v_38, p_o_39, p_g_40, b_h_41
    return
