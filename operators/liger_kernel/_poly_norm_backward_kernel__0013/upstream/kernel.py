# Extracted from TritonAscendTest/LigerKernel at 4f3092a0d783e9536a546b5271749484443fc0b5
# src/liger_kernel/ops/backends/_ascend/ops/poly_norm.py (definition line 123)
# Source excerpt only. Imports and enclosing module are omitted.

@triton.jit
def _poly_norm_backward_kernel(
    dY_ptr,
    dY_row_stride,
    dX_ptr,
    dX_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    dW_ptr,  # shape: (n_programs, 3)
    dW_row_stride,
    dB_ptr,  # shape: (n_programs,)
    n_rows,
    n_cols,
    rows_per_program: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    PolyNorm Backward Kernel Gradient:
        ∂L/∂x_i = Σ_p w_p * [p*x_i^(p-1) * grad_i/D_p - (p/d)*x_i^(2p-1) * S_p/(D_p³)]

    where:
        - D_p = RMS(x^p) = 1/rstd_p
        - S_p = sum(grad * x^p) over the row
        - d = n_cols
        - p ∈ {3, 2, 1}
    """
    row_block_id = tl.program_id(0).to(tl.int64)
    row_start = row_block_id * rows_per_program
    row_end = min((row_block_id + 1) * rows_per_program, n_rows)

    col_offsets_base = tl.arange(0, BLOCK_SIZE)

    # Initialize accumulators for weight and bias gradients (scalars)
    dW0_acc = 0.0
    dW1_acc = 0.0
    dW2_acc = 0.0
    dB_acc = 0.0

    # Load weights
    w0 = tl.load(W_ptr + 0).to(tl.float32)
    w1 = tl.load(W_ptr + 1).to(tl.float32)
    w2 = tl.load(W_ptr + 2).to(tl.float32)

    for row_idx in range(row_start, row_end):
        dy_base = dY_ptr + row_idx * dY_row_stride
        x_base = X_ptr + row_idx * X_row_stride
        dx_base = dX_ptr + row_idx * dX_row_stride
        rstd_base = RSTD_ptr + row_idx * RSTD_row_stride

        col_start = 0
        total_S_3 = 0.0
        total_S_2 = 0.0
        total_S_1 = 0.0

        while col_start < n_cols:
            col_offsets = col_offsets_base + col_start
            mask = col_offsets < n_cols

            dY_row_chunk = tl.load(dy_base + col_offsets, mask=mask, other=0.0).to(tl.float32)
            X_row_chunk = tl.load(x_base + col_offsets, mask=mask, other=0.0).to(tl.float32)

            X_pow3_chunk = X_row_chunk * X_row_chunk * X_row_chunk
            X_pow2_chunk = X_row_chunk * X_row_chunk
            X_pow1_chunk = X_row_chunk

            total_S_3 += tl.sum(dY_row_chunk * X_pow3_chunk, axis=0)
            total_S_2 += tl.sum(dY_row_chunk * X_pow2_chunk, axis=0)
            total_S_1 += tl.sum(dY_row_chunk * X_pow1_chunk, axis=0)

            col_start += BLOCK_SIZE

        # Load cached rstd values
        rstd_3 = tl.load(rstd_base + 0).to(tl.float32)
        rstd_2 = tl.load(rstd_base + 1).to(tl.float32)
        rstd_1 = tl.load(rstd_base + 2).to(tl.float32)

        col_start = 0
        chunk_dB_acc = 0.0
        chunk_dW0_acc = 0.0
        chunk_dW1_acc = 0.0
        chunk_dW2_acc = 0.0

        while col_start < n_cols:
            col_offsets = col_offsets_base + col_start
            mask = col_offsets < n_cols

            dY_row = tl.load(dy_base + col_offsets, mask=mask, other=0.0).to(tl.float32)
            X_row = tl.load(x_base + col_offsets, mask=mask, other=0.0).to(tl.float32)

            X_pow3 = X_row * X_row * X_row
            X_pow2 = X_row * X_row
            X_pow1 = X_row

            chunk_dB_acc += tl.sum(dY_row, axis=0)

            grad_x_3 = w0 * (
                3.0 * X_pow2 * rstd_3 * dY_row
                - (3.0 / n_cols) * X_pow3 * X_pow2 * (rstd_3 * rstd_3 * rstd_3) * total_S_3
            )

            grad_x_2 = w1 * (
                2.0 * X_row * rstd_2 * dY_row
                - (2.0 / n_cols) * X_pow3 * (rstd_2 * rstd_2 * rstd_2) * total_S_2
            )

            grad_x_1 = w2 * (
                1.0 * rstd_1 * dY_row
                - (1.0 / n_cols) * X_row * (rstd_1 * rstd_1 * rstd_1) * total_S_1
            )

            chunk_dW0_acc += tl.sum(dY_row * X_pow3, axis=0) * rstd_3
            chunk_dW1_acc += tl.sum(dY_row * X_pow2, axis=0) * rstd_2
            chunk_dW2_acc += tl.sum(dY_row * X_pow1, axis=0) * rstd_1

            dX_row = grad_x_3 + grad_x_2 + grad_x_1

            tl.store(dx_base + col_offsets, dX_row, mask=mask)

            col_start += BLOCK_SIZE

        dB_acc += chunk_dB_acc
        dW0_acc += chunk_dW0_acc
        dW1_acc += chunk_dW1_acc
        dW2_acc += chunk_dW2_acc

    # Store accumulated gradients (scalars)
    tl.store(dW_ptr + row_block_id * dW_row_stride + 0, dW0_acc)
    tl.store(dW_ptr + row_block_id * dW_row_stride + 1, dW1_acc)
    tl.store(dW_ptr + row_block_id * dW_row_stride + 2, dW2_acc)
    tl.store(dB_ptr + row_block_id, dB_acc)
