"""Reconstructed from merged.ttir for lk015_0.

Specialized to spec.json and physical grid (28, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 82fb5f2da188d1d3d84720a743bf40a3b02555789d708788cb0199e280bc9fcb
"""
import triton
import triton.language as tl


@triton.jit
def _rms_norm_forward_kernel_no_tiling(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    n_rows: tl.constexpr,
    n_cols: tl.constexpr,
    eps,
    offset,
    casting_mode: tl.constexpr,
    elementwise_affine: tl.constexpr,
    X_DTYPE: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    num_iterations = tl.full((), 223, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst = tl.full((8,), 6.400000e+02, tl.float32)
    cst_0 = tl.full((8, 1024), 0.000000e+00, tl.float32)
    cst_1 = tl.full((8,), 224, tl.int32)
    W_row = tl.full((1024,), 0.000000e+00, tl.float32)
    col_mask = tl.full((1024,), 640, tl.int32)
    c2_i32 = tl.full((), 2, tl.int32)
    logicalFactor = tl.full((), 4, tl.int32)
    physicalPid = tl.program_id(0)
    pid = physicalPid * logicalFactor
    physicalGrid = tl.num_programs(0)
    num_progs = physicalGrid * logicalFactor
    grid_stride = num_progs * c2_i32
    num_iterations_2 = grid_stride + num_iterations
    num_iterations_3 = num_iterations_2 // grid_stride
    col_offsets = tl.arange(0, 1024)
    col_mask_4 = col_offsets < col_mask
    row_offsets = tl.arange(0, 8)
    W_row_5 = tl.broadcast_to(W_ptr, (1024,))
    W_row_6 = (W_row_5 + col_offsets)
    W_row_7 = tl.load(W_row_6, mask=col_mask_4, other=W_row)
    row_idx = pid * c2_i32
    block_mask = tl.expand_dims(col_mask_4, 0)
    block_mask_8 = tl.broadcast_to(block_mask, (8, 1024))
    X_rows = tl.broadcast_to(X_row_stride, (8, 1))
    X_rows_9 = tl.broadcast_to(X_ptr, (8, 1))
    X_rows_10 = tl.expand_dims(col_offsets, 0)
    X_rows_11 = tl.broadcast_to(X_rows_10, (8, 1024))
    rstd_rows = tl.broadcast_to(eps, (8,))
    v0 = tl.broadcast_to(RSTD_ptr, (8,))
    Y_rows = tl.expand_dims(W_row_7, 0)
    Y_rows_12 = tl.broadcast_to(offset, (1, 1024))
    Y_rows_13 = Y_rows_12 + Y_rows
    Y_rows_14 = tl.broadcast_to(Y_rows_13, (8, 1024))
    v1 = tl.broadcast_to(Y_row_stride, (8, 1))
    v2 = tl.broadcast_to(Y_ptr, (8, 1))
    for i in tl.range(c0_i32, num_iterations_3, c1_i32):
        row_idx_15 = i * grid_stride
        row_idx_16 = row_idx_15 + row_idx
        row_idx_17 = tl.broadcast_to(row_idx_16, (8,))
        row_idx_18 = row_idx_17 + row_offsets
        row_mask = row_idx_18 < cst_1
        block_mask_19 = tl.expand_dims(row_mask, 1)
        block_mask_20 = tl.broadcast_to(block_mask_19, (8, 1024))
        block_mask_21 = block_mask_20 & block_mask_8
        X_rows_22 = tl.expand_dims(row_idx_18, 1)
        X_rows_23 = X_rows_22 * X_rows
        X_rows_24 = (X_rows_9 + X_rows_23)
        X_rows_25 = tl.broadcast_to(X_rows_24, (8, 1024))
        X_rows_26 = (X_rows_25 + X_rows_11)
        X_rows_27 = tl.load(X_rows_26, mask=block_mask_21, other=cst_0, eviction_policy='evict_first')
        sum_squares = X_rows_27 * X_rows_27
        sum_squares_28 = tl.where(block_mask_21, sum_squares, cst_0)
        sum_squares_29 = tl.sum(sum_squares_28, axis=1)
        mean_squares = sum_squares_29 / cst
        rstd_rows_30 = mean_squares + rstd_rows
        rstd_rows_31 = tl.rsqrt(rstd_rows_30)
        v3 = (v0 + row_idx_18)
        tl.store(v3, rstd_rows_31, mask=row_mask)
        X_rows_32 = tl.expand_dims(rstd_rows_31, 1)
        X_rows_33 = tl.broadcast_to(X_rows_32, (8, 1024))
        X_rows_34 = X_rows_27 * X_rows_33
        Y_rows_35 = X_rows_34 * Y_rows_14
        v4 = X_rows_22 * v1
        v5 = (v2 + v4)
        v6 = tl.broadcast_to(v5, (8, 1024))
        v7 = (v6 + X_rows_11)
        tl.store(v7, Y_rows_35, mask=block_mask_21)
    return
