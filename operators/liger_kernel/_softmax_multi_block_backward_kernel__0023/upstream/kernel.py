# Extracted from TritonAscendTest/LigerKernel at 4f3092a0d783e9536a546b5271749484443fc0b5
# src/liger_kernel/ops/backends/_ascend/ops/softmax.py (definition line 121)
# Source excerpt only. Imports and enclosing module are omitted.

@triton.jit
def _softmax_multi_block_backward_kernel(
    dy_ptr,
    dy_stride,
    y_ptr,
    y_stride,
    dx_ptr,
    dx_stride,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)

    offs = tl.arange(0, BLOCK_SIZE)

    for row_id in tl.range(pid, n_rows, num_progs):
        acc = tl.zeros([], dtype=tl.float32)

        for start in tl.range(0, n_cols, BLOCK_SIZE):
            idx = start + offs
            mask = idx < n_cols
            dy_blk = tl.load(dy_ptr + row_id * dy_stride + idx, mask=mask, other=0.0)
            y_blk = tl.load(y_ptr + row_id * y_stride + idx, mask=mask, other=0.0, cache_modifier=".ca")
            acc += tl.sum(dy_blk * y_blk, axis=0)

        for start in tl.range(0, n_cols, BLOCK_SIZE):
            idx = start + offs
            mask = idx < n_cols
            dy_blk = tl.load(dy_ptr + row_id * dy_stride + idx, mask=mask, other=0.0)
            y_blk = tl.load(y_ptr + row_id * y_stride + idx, mask=mask, other=0.0, cache_modifier=".ca")
            dx_blk = y_blk * (dy_blk - acc)
            tl.store(dx_ptr + row_id * dx_stride + idx, dx_blk, mask=mask, cache_modifier=".wb")
