"""Reconstructed from merged.ttir for lk062.

Specialized to spec.json and physical grid (256, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 926ef21708103bac0ca5b80005968febe5ba39519a75c95dd8679d7eb8a673f8
"""
import triton
import triton.language as tl


@triton.jit
def _block_rms_norm_forward_kernel(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    W_row_stride,
    RSTD_ptr,
    RSTD_row_stride,
    n_rows,
    n_cols,
    eps,
    offset,
    casting_mode: tl.constexpr,
    elementwise_affine: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_ROW: tl.constexpr,
):
    W_row = tl.full((128,), 0.000000e+00, tl.float32)
    X_row = tl.full((128, 128), 0.000000e+00, tl.float32)
    c32_i32 = tl.full((), 128, tl.int32)
    row_idx = tl.program_id(0)
    row_idx_0 = row_idx * c32_i32
    row_idx_1 = tl.arange(0, 128)
    row_idx_2 = tl.broadcast_to(row_idx_0, (128,))
    row_idx_3 = row_idx_2 + row_idx_1
    col_offsets = tl.arange(0, 128)
    row_mask = tl.broadcast_to(n_rows, (128,))
    row_mask_4 = row_idx_3 < row_mask
    col_mask = tl.broadcast_to(n_cols, (128,))
    col_mask_5 = col_offsets < col_mask
    X_row_6 = tl.expand_dims(row_mask_4, 1)
    X_row_7 = tl.expand_dims(col_mask_5, 0)
    X_row_8 = tl.broadcast_to(X_row_6, (128, 128))
    X_row_9 = tl.broadcast_to(X_row_7, (128, 128))
    X_row_10 = X_row_8 & X_row_9
    X_row_11 = tl.expand_dims(row_idx_3, 1)
    X_row_12 = tl.broadcast_to(X_row_stride, (128, 1))
    X_row_13 = X_row_11 * X_row_12
    X_row_14 = tl.broadcast_to(X_ptr, (128, 1))
    X_row_15 = (X_row_14 + X_row_13)
    X_row_16 = tl.expand_dims(col_offsets, 0)
    X_row_17 = tl.broadcast_to(X_row_15, (128, 128))
    X_row_18 = tl.broadcast_to(X_row_16, (128, 128))
    X_row_19 = (X_row_17 + X_row_18)
    X_row_20 = tl.load(X_row_19, mask=X_row_10, other=X_row)
    W_row_21 = tl.broadcast_to(W_ptr, (128,))
    W_row_22 = (W_row_21 + col_offsets)
    W_row_23 = tl.load(W_row_22, mask=col_mask_5, other=W_row)
    mean_square = X_row_20 * X_row_20
    mean_square_24 = tl.sum(mean_square, axis=1)
    mean_square_25 = n_cols.to(tl.float32)
    mean_square_26 = tl.broadcast_to(mean_square_25, (128,))
    mean_square_27 = mean_square_24 / mean_square_26
    rstd = tl.broadcast_to(eps, (128,))
    rstd_28 = mean_square_27 + rstd
    rstd_29 = tl.rsqrt(rstd_28)
    v0 = tl.broadcast_to(RSTD_ptr, (128,))
    v1 = (v0 + row_idx_3)
    tl.store(v1, rstd_29, mask=row_mask_4)
    X_row_30 = tl.expand_dims(rstd_29, 1)
    X_row_31 = tl.broadcast_to(X_row_30, (128, 128))
    X_row_32 = X_row_20 * X_row_31
    Y_row = tl.broadcast_to(offset, (128,))
    Y_row_33 = Y_row + W_row_23
    Y_row_34 = tl.expand_dims(Y_row_33, 0)
    Y_row_35 = tl.broadcast_to(Y_row_34, (128, 128))
    Y_row_36 = X_row_32 * Y_row_35
    v2 = tl.broadcast_to(Y_row_stride, (128, 1))
    v3 = X_row_11 * v2
    v4 = tl.broadcast_to(Y_ptr, (128, 1))
    v5 = (v4 + v3)
    v6 = tl.broadcast_to(v5, (128, 128))
    v7 = (v6 + X_row_18)
    tl.store(v7, Y_row_36, mask=X_row_10)
    return
