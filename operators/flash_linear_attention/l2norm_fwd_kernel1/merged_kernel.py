"""Reconstructed from merged.ttir for gc031.

Specialized to spec.json and physical grid (2048, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 a93aa7f7ca58671a99580202f81dd3f91a04084220fc50c2242617fdb0920eab
"""
import triton
import triton.language as tl


@triton.jit
def l2norm_fwd_kernel1(
    x,
    y,
    rstd,
    eps,
    D,
    BD: tl.constexpr,
):
    b_rstd = tl.full((), 1.000000e+00, tl.float32)
    b_x = tl.full((1024,), 0.000000e+00, tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 4, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 4)
    lpInitial = tl.broadcast_to(lpBase, (4,))
    i_t = lpInitial + lpOffsets
    lp1 = tl.broadcast_to(D, (4,))
    x_0 = i_t * lp1
    lp2 = tl.broadcast_to(x, (4,))
    x_1 = (lp2 + x_0)
    lp3 = tl.broadcast_to(y, (4,))
    y_2 = (lp3 + x_0)
    cols = tl.arange(0, 1024)
    mask = tl.broadcast_to(D, (1024,))
    mask_3 = cols < mask
    lp4 = tl.expand_dims(x_1, 1)
    b_x_4 = tl.broadcast_to(lp4, (4, 1024))
    lp6 = tl.expand_dims(cols, 0)
    lp5 = tl.broadcast_to(lp6, (4, 1024))
    b_x_5 = (b_x_4 + lp5)
    lp8 = tl.expand_dims(mask_3, 0)
    lp7 = tl.broadcast_to(lp8, (4, 1024))
    lp10 = tl.expand_dims(b_x, 0)
    lp9 = tl.broadcast_to(lp10, (4, 1024))
    b_x_6 = tl.load(b_x_5, mask=lp7, other=lp9)
    b_rstd_7 = b_x_6 * b_x_6
    b_rstd_8 = tl.reshape(b_rstd_7, (4, 1024), can_reorder=True)
    b_rstd_9 = tl.sum(b_rstd_8, axis=1)
    lp11 = tl.broadcast_to(eps, (4,))
    b_rstd_10 = b_rstd_9 + lp11
    b_rstd_11 = tl.sqrt(b_rstd_10)
    lp12 = tl.broadcast_to(b_rstd, (4,))
    b_rstd_12 = lp12 / b_rstd_11
    lp13 = tl.expand_dims(b_rstd_12, 1)
    b_y = tl.broadcast_to(lp13, (4, 1024))
    b_y_13 = b_x_6 * b_y
    lp14 = tl.expand_dims(y_2, 1)
    v0 = tl.broadcast_to(lp14, (4, 1024))
    lp16 = tl.expand_dims(cols, 0)
    lp15 = tl.broadcast_to(lp16, (4, 1024))
    v1 = (v0 + lp15)
    lp18 = tl.expand_dims(mask_3, 0)
    lp17 = tl.broadcast_to(lp18, (4, 1024))
    tl.store(v1, b_y_13, mask=lp17)
    lp19 = tl.broadcast_to(rstd, (4,))
    v2 = (lp19 + i_t)
    tl.store(v2, b_rstd_12)
    return
