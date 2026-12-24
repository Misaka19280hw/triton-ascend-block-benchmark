# Extracted from TritonAscendTest/LigerKernel at 4f3092a0d783e9536a546b5271749484443fc0b5
# src/liger_kernel/ops/softmax.py (definition line 68)
# Standalone F1 adapter with benchmark-specific imports and dependencies.

import triton
import triton.language as tl
@triton.jit
def _softmax_single_block_backward_kernel(
    dy_ptr,
    dy_stride,
    y_ptr,
    y_stride,
    dx_ptr,
    dx_stride,
    n_rows,
    n_cols,
    n_cores,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    col_offs = tl.arange(0, BLOCK_SIZE)
    col_mask = col_offs < n_cols

    for row_id in range(pid, n_rows, n_cores):
        dy = tl.load(
            dy_ptr + row_id * dy_stride + col_offs,
            mask=col_mask,
            other=0.0
        )
        y = tl.load(
            y_ptr + row_id * y_stride + col_offs,
            mask=col_mask,
            other=0.0,
            cache_modifier=".ca"
        )
        dot = tl.sum(dy * y, axis=0)
        dx = y * (dy - dot)
        tl.store(
            dx_ptr + row_id * dx_stride + col_offs,
            dx,
            mask=col_mask,
            cache_modifier=".wb"
        )
