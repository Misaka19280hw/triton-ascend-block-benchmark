"""Reconstructed from merged.ttir for lk060.

Specialized to spec.json and physical grid (128, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 2b9435786734218b27f3e017901b143fc38f601217b12550aa1e8c5e04cb7511
"""
import triton
import triton.language as tl


@triton.jit
def _rms_norm_forward_kernel(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    W_row_stride,
    RSTD_ptr,
    RSTD_row_stride,
    n_cols,
    eps,
    offset,
    casting_mode: tl.constexpr,
    elementwise_affine: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    cst = tl.full((1024,), 0.000000e+00, tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 4, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 4)
    lpInitial = tl.broadcast_to(lpBase, (4,))
    row_idx = lpInitial + lpOffsets
    row_idx_0 = row_idx.to(tl.int64)
    col_offsets = tl.arange(0, 1024)
    mask = tl.broadcast_to(n_cols, (1024,))
    mask_1 = col_offsets < mask
    y_base = Y_row_stride.to(tl.int64)
    lp1 = tl.broadcast_to(y_base, (4,))
    y_base_2 = row_idx_0 * lp1
    lp2 = tl.broadcast_to(Y_ptr, (4,))
    y_base_3 = (lp2 + y_base_2)
    x_base = X_row_stride.to(tl.int64)
    lp3 = tl.broadcast_to(x_base, (4,))
    x_base_4 = row_idx_0 * lp3
    lp4 = tl.broadcast_to(X_ptr, (4,))
    x_base_5 = (lp4 + x_base_4)
    lp5 = tl.broadcast_to(RSTD_ptr, (4,))
    rstd_base = (lp5 + row_idx_0)
    lp6 = tl.expand_dims(x_base_5, 1)
    X_row = tl.broadcast_to(lp6, (4, 1024))
    lp8 = tl.expand_dims(col_offsets, 0)
    lp7 = tl.broadcast_to(lp8, (4, 1024))
    X_row_6 = (X_row + lp7)
    lp10 = tl.expand_dims(mask_1, 0)
    lp9 = tl.broadcast_to(lp10, (4, 1024))
    lp12 = tl.expand_dims(cst, 0)
    lp11 = tl.broadcast_to(lp12, (4, 1024))
    X_row_7 = tl.load(X_row_6, mask=lp9, other=lp11)
    W_row = tl.broadcast_to(W_ptr, (1024,))
    W_row_8 = (W_row + col_offsets)
    W_row_9 = tl.load(W_row_8, mask=mask_1, other=cst)
    mean_square = X_row_7 * X_row_7
    mean_square_10 = tl.sum(mean_square, axis=1)
    mean_square_11 = n_cols.to(tl.float32)
    lp13 = tl.broadcast_to(mean_square_11, (4,))
    mean_square_12 = mean_square_10 / lp13
    lp14 = tl.broadcast_to(eps, (4,))
    rstd = mean_square_12 + lp14
    rstd_13 = tl.rsqrt(rstd)
    tl.store(rstd_base, rstd_13)
    lp15 = tl.expand_dims(rstd_13, 1)
    X_row_14 = tl.broadcast_to(lp15, (4, 1024))
    X_row_15 = X_row_7 * X_row_14
    Y_row = tl.broadcast_to(offset, (1024,))
    Y_row_16 = Y_row + W_row_9
    lp17 = tl.expand_dims(Y_row_16, 0)
    lp16 = tl.broadcast_to(lp17, (4, 1024))
    Y_row_17 = X_row_15 * lp16
    lp18 = tl.expand_dims(y_base_3, 1)
    v0 = tl.broadcast_to(lp18, (4, 1024))
    lp20 = tl.expand_dims(col_offsets, 0)
    lp19 = tl.broadcast_to(lp20, (4, 1024))
    v1 = (v0 + lp19)
    lp22 = tl.expand_dims(mask_1, 0)
    lp21 = tl.broadcast_to(lp22, (4, 1024))
    tl.store(v1, Y_row_17, mask=lp21)
    return
