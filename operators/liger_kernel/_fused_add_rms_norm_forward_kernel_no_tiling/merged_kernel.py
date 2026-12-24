"""Reconstructed from merged.ttir for lk003_4.

Specialized to spec.json and physical grid (28, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 4ff2af75adcff27c058c4849efeb20705634a421c7b908debb1874433692e6a6
"""
import triton
import triton.language as tl


@triton.jit
def _fused_add_rms_norm_forward_kernel_no_tiling(
    Y_ptr,
    Y_row_stride,
    S_ptr,
    S_row_stride,
    X_ptr,
    X_row_stride,
    R_ptr,
    R_row_stride,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    n_rows,
    n_cols,
    eps,
    offset,
    casting_mode: tl.constexpr,
    X_DTYPE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst = tl.full((1, 2048), 0.000000e+00, tl.float32)
    W_row = tl.full((2048,), 0.000000e+00, tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 4, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 4)
    lp1 = tl.broadcast_to(lpBase, (4,))
    pid = lp1 + lpOffsets
    lpCount = tl.num_programs(0)
    num_progs = lpCount * lpFactor
    num_iterations = num_progs - c1_i32
    num_iterations_0 = n_rows + num_iterations
    num_iterations_1 = num_iterations_0 // num_progs
    col_offsets = tl.arange(0, 2048)
    col_mask = tl.broadcast_to(n_cols, (2048,))
    col_mask_2 = col_offsets < col_mask
    W_row_3 = tl.broadcast_to(W_ptr, (2048,))
    W_row_4 = (W_row_3 + col_offsets)
    W_row_5 = tl.load(W_row_4, mask=col_mask_2, other=W_row)
    block_mask = tl.expand_dims(col_mask_2, 0)
    X_rows = tl.expand_dims(col_offsets, 0)
    mean_squares = n_cols.to(tl.float32)
    mean_squares_6 = tl.broadcast_to(mean_squares, (1,))
    rstd_rows = tl.broadcast_to(eps, (1,))
    Y_rows = tl.expand_dims(W_row_5, 0)
    Y_rows_7 = tl.broadcast_to(offset, (1, 2048))
    Y_rows_8 = Y_rows_7 + Y_rows
    for i in tl.range(c0_i32, num_iterations_1, c1_i32):
        row_idx = i * num_progs
        lp2 = tl.broadcast_to(row_idx, (4,))
        row_idx_9 = lp2 + pid
        lp3 = tl.broadcast_to(n_rows, (4,))
        row_mask = row_idx_9 < lp3
        lp4 = tl.expand_dims(row_mask, 1)
        row_mask_10 = tl.broadcast_to(lp4, (4, 1))
        lp5 = tl.expand_dims(row_mask, 1)
        lp6 = tl.expand_dims(lp5, 2)
        block_mask_11 = tl.broadcast_to(lp6, (4, 1, 2048))
        lp8 = tl.expand_dims(block_mask, 0)
        lp7 = tl.broadcast_to(lp8, (4, 1, 2048))
        block_mask_12 = block_mask_11 & lp7
        lp9 = tl.broadcast_to(X_row_stride, (4,))
        X_rows_13 = row_idx_9 * lp9
        lp10 = tl.broadcast_to(X_ptr, (4,))
        X_rows_14 = (lp10 + X_rows_13)
        lp11 = tl.expand_dims(X_rows_14, 1)
        lp12 = tl.expand_dims(lp11, 2)
        X_rows_15 = tl.broadcast_to(lp12, (4, 1, 2048))
        lp14 = tl.expand_dims(X_rows, 0)
        lp13 = tl.broadcast_to(lp14, (4, 1, 2048))
        X_rows_16 = (X_rows_15 + lp13)
        lp16 = tl.expand_dims(cst, 0)
        lp15 = tl.broadcast_to(lp16, (4, 1, 2048))
        X_rows_17 = tl.load(X_rows_16, mask=block_mask_12, other=lp15)
        lp17 = tl.broadcast_to(R_row_stride, (4,))
        R_rows = row_idx_9 * lp17
        lp18 = tl.broadcast_to(R_ptr, (4,))
        R_rows_18 = (lp18 + R_rows)
        lp19 = tl.expand_dims(R_rows_18, 1)
        lp20 = tl.expand_dims(lp19, 2)
        R_rows_19 = tl.broadcast_to(lp20, (4, 1, 2048))
        lp22 = tl.expand_dims(X_rows, 0)
        lp21 = tl.broadcast_to(lp22, (4, 1, 2048))
        R_rows_20 = (R_rows_19 + lp21)
        lp24 = tl.expand_dims(cst, 0)
        lp23 = tl.broadcast_to(lp24, (4, 1, 2048))
        R_rows_21 = tl.load(R_rows_20, mask=block_mask_12, other=lp23)
        S_rows = X_rows_17 + R_rows_21
        sum_squares = S_rows * S_rows
        lp26 = tl.expand_dims(cst, 0)
        lp25 = tl.broadcast_to(lp26, (4, 1, 2048))
        sum_squares_22 = tl.where(block_mask_12, sum_squares, lp25)
        sum_squares_23 = tl.sum(sum_squares_22, axis=2)
        lp28 = tl.expand_dims(mean_squares_6, 0)
        lp27 = tl.broadcast_to(lp28, (4, 1))
        mean_squares_24 = sum_squares_23 / lp27
        lp30 = tl.expand_dims(rstd_rows, 0)
        lp29 = tl.broadcast_to(lp30, (4, 1))
        rstd_rows_25 = mean_squares_24 + lp29
        rstd_rows_26 = tl.rsqrt(rstd_rows_25)
        lp31 = tl.broadcast_to(S_row_stride, (4,))
        v0 = row_idx_9 * lp31
        lp32 = tl.broadcast_to(S_ptr, (4,))
        v1 = (lp32 + v0)
        lp33 = tl.expand_dims(v1, 1)
        lp34 = tl.expand_dims(lp33, 2)
        v2 = tl.broadcast_to(lp34, (4, 1, 2048))
        lp36 = tl.expand_dims(X_rows, 0)
        lp35 = tl.broadcast_to(lp36, (4, 1, 2048))
        v3 = (v2 + lp35)
        tl.store(v3, S_rows, mask=block_mask_12)
        lp37 = tl.broadcast_to(RSTD_ptr, (4,))
        v4 = (lp37 + row_idx_9)
        lp38 = tl.expand_dims(v4, 1)
        v5 = tl.broadcast_to(lp38, (4, 1))
        tl.store(v5, rstd_rows_26, mask=row_mask_10)
        S_normalized = tl.expand_dims(rstd_rows_26, 2)
        S_normalized_27 = tl.broadcast_to(S_normalized, (4, 1, 2048))
        S_normalized_28 = S_rows * S_normalized_27
        lp40 = tl.expand_dims(Y_rows_8, 0)
        lp39 = tl.broadcast_to(lp40, (4, 1, 2048))
        Y_rows_29 = S_normalized_28 * lp39
        lp41 = tl.broadcast_to(Y_row_stride, (4,))
        v6 = row_idx_9 * lp41
        lp42 = tl.broadcast_to(Y_ptr, (4,))
        v7 = (lp42 + v6)
        lp43 = tl.expand_dims(v7, 1)
        lp44 = tl.expand_dims(lp43, 2)
        v8 = tl.broadcast_to(lp44, (4, 1, 2048))
        lp46 = tl.expand_dims(X_rows, 0)
        lp45 = tl.broadcast_to(lp46, (4, 1, 2048))
        v9 = (v8 + lp45)
        tl.store(v9, Y_rows_29, mask=block_mask_12)
    return
