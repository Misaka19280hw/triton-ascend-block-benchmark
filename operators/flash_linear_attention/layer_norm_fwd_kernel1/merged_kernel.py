"""Reconstructed from merged.ttir for gc035.

Specialized to spec.json and physical grid (512, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 496c6151399c12565ec458bd85ed2aba51f56075838456163988926697b0bbc5
"""
import triton
import triton.language as tl


@triton.jit
def layer_norm_fwd_kernel1(
    x,
    y,
    w,
    b,
    res,
    res_out,
    mean,
    rstd,
    eps,
    G: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    STORE_RESIDUAL_OUT: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    b_rstd = tl.full((), 1.000000e+00, tl.float32)
    cst = tl.full((), 1.024000e+03, tl.float32)
    cst_0 = tl.full((1024,), 0.000000e+00, tl.float32)
    m_d = tl.full((1024,), 1024, tl.int32)
    c1024_i32 = tl.full((), 1024, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 4, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 4)
    lpInitial = tl.broadcast_to(lpBase, (4,))
    i_t = lpInitial + lpOffsets
    lp1 = tl.broadcast_to(c1024_i32, (4,))
    x_1 = i_t * lp1
    lp2 = tl.broadcast_to(x, (4,))
    x_2 = (lp2 + x_1)
    lp3 = tl.broadcast_to(y, (4,))
    y_3 = (lp3 + x_1)
    o_d = tl.arange(0, 1024)
    m_d_4 = o_d < m_d
    lp4 = tl.expand_dims(x_2, 1)
    b_x = tl.broadcast_to(lp4, (4, 1024))
    lp6 = tl.expand_dims(o_d, 0)
    lp5 = tl.broadcast_to(lp6, (4, 1024))
    b_x_5 = (b_x + lp5)
    lp8 = tl.expand_dims(m_d_4, 0)
    lp7 = tl.broadcast_to(lp8, (4, 1024))
    lp10 = tl.expand_dims(cst_0, 0)
    lp9 = tl.broadcast_to(lp10, (4, 1024))
    b_x_6 = tl.load(b_x_5, mask=lp7, other=lp9)
    b_mean = tl.sum(b_x_6, axis=1)
    lp11 = tl.broadcast_to(cst, (4,))
    b_mean_7 = b_mean / lp11
    lp12 = tl.broadcast_to(mean, (4,))
    v0 = (lp12 + i_t)
    tl.store(v0, b_mean_7)
    lp13 = tl.expand_dims(b_mean_7, 1)
    b_xbar = tl.broadcast_to(lp13, (4, 1024))
    b_xbar_8 = b_x_6 - b_xbar
    lp15 = tl.expand_dims(m_d_4, 0)
    lp14 = tl.broadcast_to(lp15, (4, 1024))
    lp17 = tl.expand_dims(cst_0, 0)
    lp16 = tl.broadcast_to(lp17, (4, 1024))
    b_xbar_9 = tl.where(lp14, b_xbar_8, lp16)
    b_var = b_xbar_9 * b_xbar_9
    b_var_10 = tl.sum(b_var, axis=1)
    lp18 = tl.broadcast_to(cst, (4,))
    b_var_11 = b_var_10 / lp18
    lp19 = tl.broadcast_to(eps, (4,))
    b_rstd_12 = b_var_11 + lp19
    b_rstd_13 = tl.sqrt(b_rstd_12)
    lp20 = tl.broadcast_to(b_rstd, (4,))
    b_rstd_14 = lp20 / b_rstd_13
    lp21 = tl.broadcast_to(rstd, (4,))
    v1 = (lp21 + i_t)
    tl.store(v1, b_rstd_14)
    b_w = tl.broadcast_to(w, (1024,))
    b_w_15 = (b_w + o_d)
    b_w_16 = tl.load(b_w_15, mask=m_d_4, other=cst_0)
    b_b = tl.broadcast_to(b, (1024,))
    b_b_17 = (b_b + o_d)
    b_b_18 = tl.load(b_b_17, mask=m_d_4, other=cst_0)
    lp22 = tl.expand_dims(b_rstd_14, 1)
    b_x_hat = tl.broadcast_to(lp22, (4, 1024))
    b_x_hat_19 = b_xbar_8 * b_x_hat
    lp24 = tl.expand_dims(b_w_16, 0)
    lp23 = tl.broadcast_to(lp24, (4, 1024))
    b_y = b_x_hat_19 * lp23
    lp26 = tl.expand_dims(b_b_18, 0)
    lp25 = tl.broadcast_to(lp26, (4, 1024))
    b_y_20 = b_y + lp25
    lp27 = tl.expand_dims(y_3, 1)
    v2 = tl.broadcast_to(lp27, (4, 1024))
    lp29 = tl.expand_dims(o_d, 0)
    lp28 = tl.broadcast_to(lp29, (4, 1024))
    v3 = (v2 + lp28)
    lp31 = tl.expand_dims(m_d_4, 0)
    lp30 = tl.broadcast_to(lp31, (4, 1024))
    tl.store(v3, b_y_20, mask=lp30)
    return
