# Extracted from TritonAscendTest/LigerKernel at 4f3092a0d783e9536a546b5271749484443fc0b5
# src/liger_kernel/ops/backends/_ascend/ops/poly_norm.py (definition line 24)
# Standalone F1 adapter with benchmark-specific imports and dependencies.

import triton
import triton.language as tl
from triton.language.math import rsqrt
@triton.jit
def _poly_norm_forward_kernel(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,  # weight: [3] for [w0, w1, w2]
    B_ptr,  # bias: scalar
    RSTD_ptr,  # cache rstd for backward: shape (n_rows, 3)
    RSTD_row_stride,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    """
    PolyNorm formula:
        y = w₀·norm(x³) + w₁·norm(x²) + w₂·norm(x) + b
        where norm(u) = u / sqrt(mean(u²) + ε)

    Reference:
    1. https://github.com/BryceZhuo/PolyCom/
    2. https://arxiv.org/pdf/2411.03884

    Cache rstd values for backward pass
    """
    row_idx = tl.program_id(0).to(tl.int64)

    # Load pointers
    Y_ptr += row_idx * Y_row_stride
    X_ptr += row_idx * X_row_stride
    RSTD_ptr += row_idx * RSTD_row_stride

    # Load weights and bias
    w0 = tl.load(W_ptr + 0)
    w1 = tl.load(W_ptr + 1)
    w2 = tl.load(W_ptr + 2)
    b = tl.load(B_ptr)

    # First pass: compute sum of squares for each power term
    sum_x6 = tl.zeros([], dtype=tl.float32)  # sum(x^6) for x^3 normalization
    sum_x4 = tl.zeros([], dtype=tl.float32)  # sum(x^4) for x^2 normalization
    sum_x2 = tl.zeros([], dtype=tl.float32)  # sum(x^2) for x normalization

    for start in range(0, n_cols, BLOCK_SIZE):
        col_offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols

        # Load input chunk
        X_chunk = tl.load(X_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)

        # Compute powers
        X_pow3 = X_chunk * X_chunk * X_chunk
        X_pow2 = X_chunk * X_chunk
        X_pow1 = X_chunk

        # Accumulate sum of squares for mean calculation
        sum_x6 += tl.sum(X_pow3 * X_pow3, axis=0)
        sum_x4 += tl.sum(X_pow2 * X_pow2, axis=0)
        sum_x2 += tl.sum(X_pow1 * X_pow1, axis=0)

    # Compute final means and rstds
    mean_square_3 = sum_x6 / n_cols.to(tl.float32)
    mean_square_2 = sum_x4 / n_cols.to(tl.float32)
    mean_square_1 = sum_x2 / n_cols.to(tl.float32)

    rstd_3 = rsqrt(mean_square_3 + eps)
    rstd_2 = rsqrt(mean_square_2 + eps)
    rstd_1 = rsqrt(mean_square_1 + eps)

    # Cache rstd values for backward
    tl.store(RSTD_ptr + 0, rstd_3)
    tl.store(RSTD_ptr + 1, rstd_2)
    tl.store(RSTD_ptr + 2, rstd_1)

    # Second pass: compute the actual output
    for start in range(0, n_cols, BLOCK_SIZE):
        col_offsets = start + tl.arange(0, BLOCK_SIZE)
        mask = col_offsets < n_cols

        # Load input chunk
        X_chunk = tl.load(X_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)

        # Compute normalized terms
        X_pow3 = X_chunk * X_chunk * X_chunk
        X_pow2 = X_chunk * X_chunk
        X_pow1 = X_chunk

        norm_x3 = X_pow3 * rstd_3
        norm_x2 = X_pow2 * rstd_2
        norm_x1 = X_pow1 * rstd_1

        # Compute output: y = w₀·norm(x³) + w₁·norm(x²) + w₂·norm(x) + b
        Y_chunk = w0 * norm_x3 + w1 * norm_x2 + w2 * norm_x1 + b

        # Store output
        tl.store(Y_ptr + col_offsets, Y_chunk, mask=mask)
