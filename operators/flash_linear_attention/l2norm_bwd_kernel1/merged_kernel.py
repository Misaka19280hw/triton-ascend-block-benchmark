"""Reconstructed from merged.ttir for gc032.

Specialized to spec.json and physical grid (1024, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 62c2ca86e979e012a18d3b56dd7ca84389157db783c444bac325b1bf38f8cd81
"""
import triton
import triton.language as tl


@triton.jit
def l2norm_bwd_kernel1(
    y,
    rstd,
    dy,
    dx,
    eps,
    D,
    BD: tl.constexpr,
):
    cst = tl.full((1024,), 0.000000e+00, tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 8, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 8)
    lpInitial = tl.broadcast_to(lpBase, (8,))
    i_t = lpInitial + lpOffsets
    lp1 = tl.broadcast_to(D, (8,))
    y_0 = i_t * lp1
    lp2 = tl.broadcast_to(y, (8,))
    y_1 = (lp2 + y_0)
    lp3 = tl.broadcast_to(dx, (8,))
    dx_2 = (lp3 + y_0)
    lp4 = tl.broadcast_to(dy, (8,))
    dy_3 = (lp4 + y_0)
    cols = tl.arange(0, 1024)
    mask = tl.broadcast_to(D, (1024,))
    mask_4 = cols < mask
    lp5 = tl.expand_dims(y_1, 1)
    b_y = tl.broadcast_to(lp5, (8, 1024))
    lp7 = tl.expand_dims(cols, 0)
    lp6 = tl.broadcast_to(lp7, (8, 1024))
    b_y_5 = (b_y + lp6)
    lp9 = tl.expand_dims(mask_4, 0)
    lp8 = tl.broadcast_to(lp9, (8, 1024))
    lp11 = tl.expand_dims(cst, 0)
    lp10 = tl.broadcast_to(lp11, (8, 1024))
    b_y_6 = tl.load(b_y_5, mask=lp8, other=lp10)
    lp12 = tl.broadcast_to(rstd, (8,))
    b_rstd = (lp12 + i_t)
    b_rstd_7 = tl.load(b_rstd)
    lp13 = tl.expand_dims(dy_3, 1)
    b_dy = tl.broadcast_to(lp13, (8, 1024))
    lp15 = tl.expand_dims(cols, 0)
    lp14 = tl.broadcast_to(lp15, (8, 1024))
    b_dy_8 = (b_dy + lp14)
    lp17 = tl.expand_dims(mask_4, 0)
    lp16 = tl.broadcast_to(lp17, (8, 1024))
    lp19 = tl.expand_dims(cst, 0)
    lp18 = tl.broadcast_to(lp19, (8, 1024))
    b_dy_9 = tl.load(b_dy_8, mask=lp16, other=lp18)
    lp20 = tl.expand_dims(b_rstd_7, 1)
    b_dx = tl.broadcast_to(lp20, (8, 1024))
    b_dx_10 = b_dy_9 * b_dx
    b_dx_11 = b_dy_9 * b_y_6
    b_dx_12 = tl.reshape(b_dx_11, (8, 1024), can_reorder=True)
    b_dx_13 = tl.sum(b_dx_12, axis=1)
    lp21 = tl.expand_dims(b_dx_13, 1)
    b_dx_14 = tl.broadcast_to(lp21, (8, 1024))
    b_dx_15 = b_dx_14 * b_y_6
    b_dx_16 = b_dx_15 * b_dx
    b_dx_17 = b_dx_10 - b_dx_16
    lp22 = tl.expand_dims(dx_2, 1)
    v0 = tl.broadcast_to(lp22, (8, 1024))
    lp24 = tl.expand_dims(cols, 0)
    lp23 = tl.broadcast_to(lp24, (8, 1024))
    v1 = (v0 + lp23)
    lp26 = tl.expand_dims(mask_4, 0)
    lp25 = tl.broadcast_to(lp26, (8, 1024))
    tl.store(v1, b_dx_17, mask=lp25)
    return
