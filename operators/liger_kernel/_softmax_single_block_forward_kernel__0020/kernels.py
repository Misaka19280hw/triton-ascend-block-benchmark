# Extracted from TritonAscendTest/LigerKernel at 4f3092a0d783e9536a546b5271749484443fc0b5
# src/liger_kernel/ops/backends/_ascend/ops/softmax.py (definition line 15)
# Standalone F1 adapter with benchmark-specific imports and dependencies.

import triton
import triton.language as tl
@triton.jit
def _softmax_single_block_forward_kernel(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    offs = tl.arange(0, BLOCK_SIZE)

    for row_id in tl.range(pid, n_rows, num_progs):
        mask = offs < n_cols
        x = tl.load(X_ptr + row_id * X_row_stride + offs, mask=mask, other=-float("inf"), cache_modifier=".ca")
        m = tl.max(x, axis=0)
        e = tl.exp(x - m)
        d = tl.sum(e, axis=0)
        y = e / d
        tl.store(Y_ptr + row_id * Y_row_stride + offs, y, mask=mask, cache_modifier=".cs")
