"""Reconstructed from merged.ttir for lk057.

Specialized to spec.json and physical grid (224, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 0b8bcada0731d1ee597107e4e0038d13fe8d32381691bec9e2b8ad246f83cb05
"""
import triton
import triton.language as tl


@triton.jit
def _poly_norm_forward_kernel(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    B_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    c2_i32 = tl.full((), 2, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    X_row = tl.full((128,), 0.000000e+00, tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 16, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 16)
    lp1 = tl.broadcast_to(lpBase, (16,))
    row_idx = lp1 + lpOffsets
    row_idx_0 = row_idx.to(tl.int64)
    col_offsets = tl.arange(0, 128)
    mask = tl.broadcast_to(n_cols, (128,))
    mask_1 = col_offsets < mask
    Y_ptr_2 = Y_row_stride.to(tl.int64)
    lp2 = tl.broadcast_to(Y_ptr_2, (16,))
    Y_ptr_3 = row_idx_0 * lp2
    lp3 = tl.broadcast_to(Y_ptr, (16,))
    Y_ptr_4 = (lp3 + Y_ptr_3)
    X_ptr_5 = X_row_stride.to(tl.int64)
    lp4 = tl.broadcast_to(X_ptr_5, (16,))
    X_ptr_6 = row_idx_0 * lp4
    lp5 = tl.broadcast_to(X_ptr, (16,))
    X_ptr_7 = (lp5 + X_ptr_6)
    RSTD_ptr_8 = RSTD_row_stride.to(tl.int64)
    lp6 = tl.broadcast_to(RSTD_ptr_8, (16,))
    RSTD_ptr_9 = row_idx_0 * lp6
    lp7 = tl.broadcast_to(RSTD_ptr, (16,))
    RSTD_ptr_10 = (lp7 + RSTD_ptr_9)
    lp8 = tl.expand_dims(X_ptr_7, 1)
    X_row_11 = tl.broadcast_to(lp8, (16, 128))
    lp10 = tl.expand_dims(col_offsets, 0)
    lp9 = tl.broadcast_to(lp10, (16, 128))
    X_row_12 = (X_row_11 + lp9)
    lp12 = tl.expand_dims(mask_1, 0)
    lp11 = tl.broadcast_to(lp12, (16, 128))
    lp14 = tl.expand_dims(X_row, 0)
    lp13 = tl.broadcast_to(lp14, (16, 128))
    X_row_13 = tl.load(X_row_12, mask=lp11, other=lp13)
    w0 = tl.load(W_ptr)
    w1 = (W_ptr + c1_i32)
    w1_14 = tl.load(w1)
    w2 = (W_ptr + c2_i32)
    w2_15 = tl.load(w2)
    b = tl.load(B_ptr)
    X_pow3 = X_row_13 * X_row_13
    X_pow3_16 = X_pow3 * X_row_13
    mean_square_3 = X_pow3_16 * X_pow3_16
    mean_square_3_17 = tl.sum(mean_square_3, axis=1)
    mean_square_3_18 = n_cols.to(tl.float32)
    lp15 = tl.broadcast_to(mean_square_3_18, (16,))
    mean_square_3_19 = mean_square_3_17 / lp15
    lp16 = tl.broadcast_to(eps, (16,))
    rstd_3 = mean_square_3_19 + lp16
    rstd_3_20 = tl.rsqrt(rstd_3)
    lp17 = tl.expand_dims(rstd_3_20, 1)
    norm_x3 = tl.broadcast_to(lp17, (16, 128))
    norm_x3_21 = X_pow3_16 * norm_x3
    mean_square_2 = X_pow3 * X_pow3
    mean_square_2_22 = tl.sum(mean_square_2, axis=1)
    lp18 = tl.broadcast_to(mean_square_3_18, (16,))
    mean_square_2_23 = mean_square_2_22 / lp18
    lp19 = tl.broadcast_to(eps, (16,))
    rstd_2 = mean_square_2_23 + lp19
    rstd_2_24 = tl.rsqrt(rstd_2)
    lp20 = tl.expand_dims(rstd_2_24, 1)
    norm_x2 = tl.broadcast_to(lp20, (16, 128))
    norm_x2_25 = X_pow3 * norm_x2
    mean_square_1 = tl.sum(X_pow3, axis=1)
    lp21 = tl.broadcast_to(mean_square_3_18, (16,))
    mean_square_1_26 = mean_square_1 / lp21
    lp22 = tl.broadcast_to(eps, (16,))
    rstd_1 = mean_square_1_26 + lp22
    rstd_1_27 = tl.rsqrt(rstd_1)
    lp23 = tl.expand_dims(rstd_1_27, 1)
    norm_x1 = tl.broadcast_to(lp23, (16, 128))
    norm_x1_28 = X_row_13 * norm_x1
    tl.store(RSTD_ptr_10, rstd_3_20)
    lp24 = tl.broadcast_to(c1_i32, (16,))
    v0 = (RSTD_ptr_10 + lp24)
    tl.store(v0, rstd_2_24)
    lp25 = tl.broadcast_to(c2_i32, (16,))
    v1 = (RSTD_ptr_10 + lp25)
    tl.store(v1, rstd_1_27)
    Y_row = tl.broadcast_to(w0, (128,))
    lp27 = tl.expand_dims(Y_row, 0)
    lp26 = tl.broadcast_to(lp27, (16, 128))
    Y_row_29 = lp26 * norm_x3_21
    Y_row_30 = tl.broadcast_to(w1_14, (128,))
    lp29 = tl.expand_dims(Y_row_30, 0)
    lp28 = tl.broadcast_to(lp29, (16, 128))
    Y_row_31 = lp28 * norm_x2_25
    Y_row_32 = Y_row_29 + Y_row_31
    Y_row_33 = tl.broadcast_to(w2_15, (128,))
    lp31 = tl.expand_dims(Y_row_33, 0)
    lp30 = tl.broadcast_to(lp31, (16, 128))
    Y_row_34 = lp30 * norm_x1_28
    Y_row_35 = Y_row_32 + Y_row_34
    Y_row_36 = tl.broadcast_to(b, (128,))
    lp33 = tl.expand_dims(Y_row_36, 0)
    lp32 = tl.broadcast_to(lp33, (16, 128))
    Y_row_37 = Y_row_35 + lp32
    lp34 = tl.expand_dims(Y_ptr_4, 1)
    v2 = tl.broadcast_to(lp34, (16, 128))
    lp36 = tl.expand_dims(col_offsets, 0)
    lp35 = tl.broadcast_to(lp36, (16, 128))
    v3 = (v2 + lp35)
    lp38 = tl.expand_dims(mask_1, 0)
    lp37 = tl.broadcast_to(lp38, (16, 128))
    tl.store(v3, Y_row_37, mask=lp37)
    return
