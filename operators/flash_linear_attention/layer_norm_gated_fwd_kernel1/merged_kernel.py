"""Reconstructed from merged.ttir for gc024.

Specialized to spec.json and physical grid (2048, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 3f5d91ca85bd7f01cf3ac585efdcfcbf75c000d85eb47fb6e3bcc07a4cef8eb4
"""
import triton
import triton.language as tl


@triton.jit
def layer_norm_gated_fwd_kernel1(
    x,
    g,
    y,
    w,
    b,
    residual,
    residual_out,
    mean,
    rstd,
    eps,
    D: tl.constexpr,
    BD: tl.constexpr,
    ACTIVATION: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    STORE_RESIDUAL_OUT: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    b_y = tl.full((2048,), 1.000000e+00, tl.float32)
    b_rstd = tl.full((), 1.000000e+00, tl.float32)
    cst = tl.full((), 1.200000e+03, tl.float32)
    cst_0 = tl.full((2048,), 0.000000e+00, tl.float32)
    m_d = tl.full((2048,), 1200, tl.int32)
    c1200_i32 = tl.full((), 1200, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 4, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 4)
    lpInitial = tl.broadcast_to(lpBase, (4,))
    i_t = lpInitial + lpOffsets
    lp1 = tl.broadcast_to(c1200_i32, (4,))
    x_1 = i_t * lp1
    lp2 = tl.broadcast_to(x, (4,))
    x_2 = (lp2 + x_1)
    lp3 = tl.broadcast_to(y, (4,))
    y_3 = (lp3 + x_1)
    lp4 = tl.broadcast_to(g, (4,))
    g_4 = (lp4 + x_1)
    o_d = tl.arange(0, 2048)
    m_d_5 = o_d < m_d
    lp5 = tl.expand_dims(x_2, 1)
    b_x = tl.broadcast_to(lp5, (4, 2048))
    lp7 = tl.expand_dims(o_d, 0)
    lp6 = tl.broadcast_to(lp7, (4, 2048))
    b_x_6 = (b_x + lp6)
    lp9 = tl.expand_dims(m_d_5, 0)
    lp8 = tl.broadcast_to(lp9, (4, 2048))
    lp11 = tl.expand_dims(cst_0, 0)
    lp10 = tl.broadcast_to(lp11, (4, 2048))
    b_x_7 = tl.load(b_x_6, mask=lp8, other=lp10)
    b_mean = tl.sum(b_x_7, axis=1)
    lp12 = tl.broadcast_to(cst, (4,))
    b_mean_8 = b_mean / lp12
    lp13 = tl.broadcast_to(mean, (4,))
    v0 = (lp13 + i_t)
    tl.store(v0, b_mean_8)
    lp14 = tl.expand_dims(b_mean_8, 1)
    b_xbar = tl.broadcast_to(lp14, (4, 2048))
    b_xbar_9 = b_x_7 - b_xbar
    lp16 = tl.expand_dims(m_d_5, 0)
    lp15 = tl.broadcast_to(lp16, (4, 2048))
    lp18 = tl.expand_dims(cst_0, 0)
    lp17 = tl.broadcast_to(lp18, (4, 2048))
    b_xbar_10 = tl.where(lp15, b_xbar_9, lp17)
    b_var = b_xbar_10 * b_xbar_10
    b_var_11 = tl.sum(b_var, axis=1)
    lp19 = tl.broadcast_to(cst, (4,))
    b_var_12 = b_var_11 / lp19
    lp20 = tl.broadcast_to(eps, (4,))
    b_rstd_13 = b_var_12 + lp20
    b_rstd_14 = tl.sqrt(b_rstd_13)
    lp21 = tl.broadcast_to(b_rstd, (4,))
    b_rstd_15 = lp21 / b_rstd_14
    lp22 = tl.broadcast_to(rstd, (4,))
    v1 = (lp22 + i_t)
    tl.store(v1, b_rstd_15)
    b_w = tl.broadcast_to(w, (2048,))
    b_w_16 = (b_w + o_d)
    b_w_17 = tl.load(b_w_16, mask=m_d_5, other=cst_0)
    b_b = tl.broadcast_to(b, (2048,))
    b_b_18 = (b_b + o_d)
    b_b_19 = tl.load(b_b_18, mask=m_d_5, other=cst_0)
    lp23 = tl.expand_dims(b_rstd_15, 1)
    b_x_hat = tl.broadcast_to(lp23, (4, 2048))
    b_x_hat_20 = b_xbar_9 * b_x_hat
    lp25 = tl.expand_dims(b_w_17, 0)
    lp24 = tl.broadcast_to(lp25, (4, 2048))
    b_y_21 = b_x_hat_20 * lp24
    lp27 = tl.expand_dims(b_b_19, 0)
    lp26 = tl.broadcast_to(lp27, (4, 2048))
    b_y_22 = b_y_21 + lp26
    lp28 = tl.expand_dims(g_4, 1)
    b_g = tl.broadcast_to(lp28, (4, 2048))
    lp30 = tl.expand_dims(o_d, 0)
    lp29 = tl.broadcast_to(lp30, (4, 2048))
    b_g_23 = (b_g + lp29)
    lp32 = tl.expand_dims(m_d_5, 0)
    lp31 = tl.broadcast_to(lp32, (4, 2048))
    lp34 = tl.expand_dims(cst_0, 0)
    lp33 = tl.broadcast_to(lp34, (4, 2048))
    b_g_24 = tl.load(b_g_23, mask=lp31, other=lp33)
    b_y_25 = b_y_22 * b_g_24
    lp36 = tl.expand_dims(cst_0, 0)
    lp35 = tl.broadcast_to(lp36, (4, 2048))
    b_y_26 = lp35 - b_g_24
    b_y_27 = tl.exp(b_y_26)
    lp38 = tl.expand_dims(b_y, 0)
    lp37 = tl.broadcast_to(lp38, (4, 2048))
    b_y_28 = b_y_27 + lp37
    lp40 = tl.expand_dims(b_y, 0)
    lp39 = tl.broadcast_to(lp40, (4, 2048))
    b_y_29 = lp39 / b_y_28
    b_y_30 = b_y_25 * b_y_29
    lp41 = tl.expand_dims(y_3, 1)
    v2 = tl.broadcast_to(lp41, (4, 2048))
    lp43 = tl.expand_dims(o_d, 0)
    lp42 = tl.broadcast_to(lp43, (4, 2048))
    v3 = (v2 + lp42)
    lp45 = tl.expand_dims(m_d_5, 0)
    lp44 = tl.broadcast_to(lp45, (4, 2048))
    tl.store(v3, b_y_30, mask=lp44)
    return
