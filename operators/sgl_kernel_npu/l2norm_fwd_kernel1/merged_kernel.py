"""Reconstructed from merged.ttir for l2.

Specialized to spec.json and physical grid (1024, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 2baf5391756e6e399ffe26bf1bd04209ad8a8ad66a5d122a62cb9026f032c0bf
"""
import triton
import triton.language as tl


@triton.jit
def l2norm_fwd_kernel1(
    x,
    y,
    D,
    BD: tl.constexpr,
    eps,
):
    b_x = tl.full((4, 1024), 0.000000e+00, tl.bfloat16)
    b_rstd = tl.full((), 1.000000e+00, tl.float32)
    group = tl.program_id(0)
    factor = tl.full((), 4, tl.int32)
    i_t = group * factor
    lane = tl.arange(0, 4)
    row_stride = tl.broadcast_to(D, (4,))
    row_offsets = lane * row_stride
    row_offsets_expanded = tl.expand_dims(row_offsets, 1)
    row_offsets_wide = tl.broadcast_to(row_offsets_expanded, (4, 1024))
    x_0 = i_t * D
    x_1 = (x + x_0)
    y_2 = (y + x_0)
    cols = tl.arange(0, 1024)
    cols_expanded = tl.expand_dims(cols, 0)
    cols_wide = tl.broadcast_to(cols_expanded, (4, 1024))
    offsets = row_offsets_wide + cols_wide
    mask = tl.broadcast_to(D, (4, 1024))
    mask_3 = cols_wide < mask
    b_x_4 = tl.broadcast_to(x_1, (4, 1024))
    b_x_5 = (b_x_4 + offsets)
    b_x_6 = tl.load(b_x_5, mask=mask_3, other=b_x)
    b_x_7 = b_x_6.to(tl.float32)
    b_var = b_x_7 * b_x_7
    b_var_8 = tl.sum(b_var, axis=1)
    eps_lane = tl.broadcast_to(eps, (4,))
    one_lane = tl.broadcast_to(b_rstd, (4,))
    b_rstd_9 = b_var_8 + eps_lane
    b_rstd_10 = tl.sqrt(b_rstd_9)
    b_rstd_11 = one_lane / b_rstd_10
    b_rstd_11_expanded = tl.expand_dims(b_rstd_11, 1)
    b_y = tl.broadcast_to(b_rstd_11_expanded, (4, 1024))
    b_y_12 = b_x_7 * b_y
    v0 = tl.broadcast_to(y_2, (4, 1024))
    v1 = (v0 + offsets)
    v2 = b_y_12.to(tl.bfloat16)
    tl.store(v1, v2, mask=mask_3)
    return
