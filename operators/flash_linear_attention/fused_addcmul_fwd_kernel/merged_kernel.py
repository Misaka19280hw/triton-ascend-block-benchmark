"""Reconstructed from merged.ttir for gc114.

Specialized to spec.json and physical grid (8, 32, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 b73f7931a500d41df39e667ae14fbe651de7174dce4d889a585591c5b9a6e60a
"""
import triton
import triton.language as tl


@triton.jit
def fused_addcmul_fwd_kernel(
    hidden,
    delta,
    ixr,
    ixw,
    ixk,
    ixv,
    ixa,
    ixg,
    oxr,
    oxw,
    oxk,
    oxv,
    oxa,
    oxg,
    use_xg: tl.constexpr,
    T,
    T_OFFSET,
    BT: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
):
    cst = tl.full((1, 64), 0.000000e+00, tl.float32)
    cst_0 = tl.full((32, 64), 0.000000e+00, tl.float32)
    m_d = tl.full((1, 64), 64, tl.int32)
    off_vec = tl.full((32, 1), 64, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    v0 = tl.program_id(0)
    physical = tl.program_id(1)
    extent = tl.full((), 4, tl.int32)
    v1 = physical * extent
    v2 = v1 * c8_i32
    bos = T + T_OFFSET
    bos_1 = v0 * bos
    t_vec = v2 + T_OFFSET
    t_vec_2 = tl.arange(0, 32)
    t_vec_3 = tl.broadcast_to(t_vec, (32,))
    t_vec_4 = t_vec_3 + t_vec_2
    mask_t = tl.broadcast_to(bos, (32,))
    mask_t_5 = t_vec_4 < mask_t
    o_d = tl.arange(0, 64)
    o_d_6 = tl.expand_dims(o_d, 0)
    off_vec_7 = tl.broadcast_to(bos_1, (32,))
    off_vec_8 = off_vec_7 + t_vec_4
    off_vec_9 = tl.expand_dims(off_vec_8, 1)
    off_vec_10 = off_vec_9 * off_vec
    off_vec_11 = tl.broadcast_to(off_vec_10, (32, 64))
    off_vec_12 = tl.broadcast_to(o_d_6, (32, 64))
    off_vec_13 = off_vec_11 + off_vec_12
    m_d_14 = o_d_6 < m_d
    mask = tl.expand_dims(mask_t_5, 1)
    mask_15 = tl.broadcast_to(mask, (32, 64))
    mask_16 = tl.broadcast_to(m_d_14, (32, 64))
    mask_17 = mask_15 & mask_16
    b_h = tl.broadcast_to(hidden, (32, 64))
    b_h_18 = (b_h + off_vec_13)
    b_h_19 = tl.load(b_h_18, mask=mask_17, other=cst_0)
    b_x = tl.broadcast_to(delta, (32, 64))
    b_x_20 = (b_x + off_vec_13)
    b_x_21 = tl.load(b_x_20, mask=mask_17, other=cst_0)
    b_r = tl.broadcast_to(ixr, (1, 64))
    b_r_22 = (b_r + o_d_6)
    b_r_23 = tl.load(b_r_22, mask=m_d_14, other=cst)
    b_w = tl.broadcast_to(ixw, (1, 64))
    b_w_24 = (b_w + o_d_6)
    b_w_25 = tl.load(b_w_24, mask=m_d_14, other=cst)
    b_k = tl.broadcast_to(ixk, (1, 64))
    b_k_26 = (b_k + o_d_6)
    b_k_27 = tl.load(b_k_26, mask=m_d_14, other=cst)
    b_v = tl.broadcast_to(ixv, (1, 64))
    b_v_28 = (b_v + o_d_6)
    b_v_29 = tl.load(b_v_28, mask=m_d_14, other=cst)
    b_a = tl.broadcast_to(ixa, (1, 64))
    b_a_30 = (b_a + o_d_6)
    b_a_31 = tl.load(b_a_30, mask=m_d_14, other=cst)
    o_r = tl.broadcast_to(b_r_23, (32, 64))
    o_r_32 = tl.fma(b_x_21, o_r, b_h_19)
    o_w = tl.broadcast_to(b_w_25, (32, 64))
    o_w_33 = tl.fma(b_x_21, o_w, b_h_19)
    o_k = tl.broadcast_to(b_k_27, (32, 64))
    o_k_34 = tl.fma(b_x_21, o_k, b_h_19)
    o_v = tl.broadcast_to(b_v_29, (32, 64))
    o_v_35 = tl.fma(b_x_21, o_v, b_h_19)
    o_a = tl.broadcast_to(b_a_31, (32, 64))
    o_a_36 = tl.fma(b_x_21, o_a, b_h_19)
    v3 = tl.broadcast_to(oxr, (32, 64))
    v4 = (v3 + off_vec_13)
    tl.store(v4, o_r_32, mask=mask_17)
    v5 = tl.broadcast_to(oxw, (32, 64))
    v6 = (v5 + off_vec_13)
    tl.store(v6, o_w_33, mask=mask_17)
    v7 = tl.broadcast_to(oxk, (32, 64))
    v8 = (v7 + off_vec_13)
    tl.store(v8, o_k_34, mask=mask_17)
    v9 = tl.broadcast_to(oxv, (32, 64))
    v10 = (v9 + off_vec_13)
    tl.store(v10, o_v_35, mask=mask_17)
    v11 = tl.broadcast_to(oxa, (32, 64))
    v12 = (v11 + off_vec_13)
    tl.store(v12, o_a_36, mask=mask_17)
    b_g = tl.broadcast_to(ixg, (1, 64))
    b_g_37 = (b_g + o_d_6)
    b_g_38 = tl.load(b_g_37, mask=m_d_14, other=cst)
    o_g = tl.broadcast_to(b_g_38, (32, 64))
    o_g_39 = tl.fma(b_x_21, o_g, b_h_19)
    v13 = tl.broadcast_to(oxg, (32, 64))
    v14 = (v13 + off_vec_13)
    tl.store(v14, o_g_39, mask=mask_17)
    return
