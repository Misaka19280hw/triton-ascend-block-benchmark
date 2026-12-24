"""Reconstructed from merged.ttir for lk052.

Specialized to spec.json and physical grid (128, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 5cb02e37207b45e7c2afc5418c246df222d71d903cc354cce8f13035398b27c3
"""
import triton
import triton.language as tl


@triton.jit
def _layer_norm_forward_kernel(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    W_row_stride,
    B_ptr,
    B_row_stride,
    Mean_ptr,
    Mean_row_stride,
    RSTD_ptr,
    RSTD_row_stride,
    n_cols,
    eps,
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
    W_row = tl.broadcast_to(W_ptr, (1024,))
    W_row_2 = (W_row + col_offsets)
    W_row_3 = tl.load(W_row_2, mask=mask_1, other=cst)
    B_row = tl.broadcast_to(B_ptr, (1024,))
    B_row_4 = (B_row + col_offsets)
    B_row_5 = tl.load(B_row_4, mask=mask_1, other=cst)
    row_X_ptr = X_row_stride.to(tl.int64)
    lp1 = tl.broadcast_to(row_X_ptr, (4,))
    row_X_ptr_6 = row_idx_0 * lp1
    lp2 = tl.broadcast_to(X_ptr, (4,))
    row_X_ptr_7 = (lp2 + row_X_ptr_6)
    row_Y_ptr = Y_row_stride.to(tl.int64)
    lp3 = tl.broadcast_to(row_Y_ptr, (4,))
    row_Y_ptr_8 = row_idx_0 * lp3
    lp4 = tl.broadcast_to(Y_ptr, (4,))
    row_Y_ptr_9 = (lp4 + row_Y_ptr_8)
    lp5 = tl.broadcast_to(Mean_ptr, (4,))
    row_Mean_ptr = (lp5 + row_idx_0)
    lp6 = tl.broadcast_to(RSTD_ptr, (4,))
    row_RSTD_ptr = (lp6 + row_idx_0)
    lp7 = tl.expand_dims(row_X_ptr_7, 1)
    X_row = tl.broadcast_to(lp7, (4, 1024))
    lp9 = tl.expand_dims(col_offsets, 0)
    lp8 = tl.broadcast_to(lp9, (4, 1024))
    X_row_10 = (X_row + lp8)
    lp11 = tl.expand_dims(mask_1, 0)
    lp10 = tl.broadcast_to(lp11, (4, 1024))
    lp13 = tl.expand_dims(cst, 0)
    lp12 = tl.broadcast_to(lp13, (4, 1024))
    X_row_11 = tl.load(X_row_10, mask=lp10, other=lp12)
    mean = tl.sum(X_row_11, axis=1)
    mean_12 = n_cols.to(tl.float32)
    lp14 = tl.broadcast_to(mean_12, (4,))
    mean_13 = mean / lp14
    lp15 = tl.expand_dims(mean_13, 1)
    X_centered = tl.broadcast_to(lp15, (4, 1024))
    X_centered_14 = X_row_11 - X_centered
    lp17 = tl.expand_dims(mask_1, 0)
    lp16 = tl.broadcast_to(lp17, (4, 1024))
    lp19 = tl.expand_dims(cst, 0)
    lp18 = tl.broadcast_to(lp19, (4, 1024))
    X_centered_masked = tl.where(lp16, X_centered_14, lp18)
    var = X_centered_masked * X_centered_masked
    var_15 = tl.sum(var, axis=1)
    lp20 = tl.broadcast_to(mean_12, (4,))
    var_16 = var_15 / lp20
    lp21 = tl.broadcast_to(eps, (4,))
    rstd = var_16 + lp21
    rstd_17 = tl.rsqrt(rstd)
    tl.store(row_Mean_ptr, mean_13)
    tl.store(row_RSTD_ptr, rstd_17)
    lp22 = tl.expand_dims(rstd_17, 1)
    Y_f32 = tl.broadcast_to(lp22, (4, 1024))
    Y_f32_18 = X_centered_14 * Y_f32
    lp24 = tl.expand_dims(W_row_3, 0)
    lp23 = tl.broadcast_to(lp24, (4, 1024))
    Y_f32_19 = Y_f32_18 * lp23
    lp26 = tl.expand_dims(B_row_5, 0)
    lp25 = tl.broadcast_to(lp26, (4, 1024))
    Y_f32_20 = Y_f32_19 + lp25
    lp27 = tl.expand_dims(row_Y_ptr_9, 1)
    v0 = tl.broadcast_to(lp27, (4, 1024))
    lp29 = tl.expand_dims(col_offsets, 0)
    lp28 = tl.broadcast_to(lp29, (4, 1024))
    v1 = (v0 + lp28)
    lp31 = tl.expand_dims(mask_1, 0)
    lp30 = tl.broadcast_to(lp31, (4, 1024))
    tl.store(v1, Y_f32_20, mask=lp30)
    return
