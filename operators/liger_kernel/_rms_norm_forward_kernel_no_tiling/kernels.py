# Extracted from TritonAscendTest/LigerKernel at 4f3092a0d783e9536a546b5271749484443fc0b5
# src/liger_kernel/ops/backends/_ascend/ops/rms_norm.py (definition line 31)
# Standalone F1 adapter with benchmark-specific imports and dependencies.

import triton
import triton.language as tl
from triton.language.math import rsqrt
_CASTING_MODE_NONE: tl.constexpr = tl.constexpr(-1)
_CASTING_MODE_LLAMA: tl.constexpr = tl.constexpr(0)
_CASTING_MODE_GEMMA: tl.constexpr = tl.constexpr(1)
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
    """
    NPU-optimized rms_norm forward kernel for small n_cols (< 2048).

    Performance optimizations:
    1. Use 2D vector loading to maximize UB utilization (e.g., (1,2048), (2,1024), (4,512))
    2. Process multiple rows at once using 2D indexing
    3. Keep data in registers, minimize conversions
    4. Use optimal cache policies

    Used when n_cols < 2048 to avoid the overhead of column blocking.
    """
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    if casting_mode == _CASTING_MODE_NONE:
        eps = eps.to(X_DTYPE)
        offset = offset.to(X_DTYPE)

    # Grid-stride loop setup for 2D blocks
    grid_stride = num_progs * BLOCK_SIZE_M
    num_iterations = tl.cdiv(n_rows, grid_stride)

    col_offsets = tl.arange(0, BLOCK_SIZE_N)
    col_mask = col_offsets < n_cols
    row_offsets = tl.arange(0, BLOCK_SIZE_M)

    if elementwise_affine:
        W_row = tl.load(W_ptr + col_offsets, mask=col_mask, other=0.0)

    # Grid-stride loop over row blocks
    for i in range(num_iterations):
        row_idx = i * grid_stride + pid * BLOCK_SIZE_M + row_offsets
        row_mask = row_idx < n_rows
        block_mask = row_mask[:, None] & col_mask[None, :]

        # Load multiple rows at once using 2D indexing
        X_rows = tl.load(
            X_ptr + row_idx[:, None] * X_row_stride + col_offsets[None, :],
            mask=block_mask,
            other=0.0,
            eviction_policy="evict_first",
        )

        # Compute sum_square for all rows
        if casting_mode == _CASTING_MODE_LLAMA or casting_mode == _CASTING_MODE_GEMMA:
            X_rows = X_rows.to(tl.float32)

        sum_squares = tl.sum(tl.where(block_mask, X_rows * X_rows, 0.0), axis=1)

        # Compute rstd for all rows
        mean_squares = sum_squares / n_cols
        rstd_rows = rsqrt(mean_squares + eps)

        # Store rstd_rows
        tl.store(RSTD_ptr + row_idx * RSTD_row_stride, rstd_rows, mask=row_mask)

        # Apply casting based on mode
        if casting_mode == _CASTING_MODE_GEMMA:
            X_rows = X_rows.to(tl.float32)
            if elementwise_affine:
                W_row_fp32 = W_row.to(tl.float32)
        elif casting_mode == _CASTING_MODE_LLAMA:
            X_rows = X_rows.to(tl.float32)

        # Normalize
        X_rows = X_rows * rstd_rows[:, None]

        # Cast back for Llama mode before weight multiplication
        if casting_mode == _CASTING_MODE_LLAMA:
            X_rows = X_rows.to(X_DTYPE)

        # Apply weight
        if elementwise_affine:
            if casting_mode == _CASTING_MODE_GEMMA:
                Y_rows = X_rows * (offset + W_row_fp32[None, :])
            else:
                Y_rows = X_rows * (offset + W_row[None, :])
        else:
            Y_rows = X_rows

        # Cast back for Gemma mode
        if casting_mode == _CASTING_MODE_GEMMA:
            Y_rows = Y_rows.to(X_DTYPE)

        # Store results
        tl.store(Y_ptr + row_idx[:, None] * Y_row_stride + col_offsets[None, :], Y_rows, mask=block_mask)
