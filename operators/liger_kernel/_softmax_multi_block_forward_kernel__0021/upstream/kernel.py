# Extracted from TritonAscendTest/LigerKernel at 4f3092a0d783e9536a546b5271749484443fc0b5
# src/liger_kernel/ops/backends/_ascend/ops/softmax.py (definition line 40)
# Source excerpt only. Imports and enclosing module are omitted.

@triton.jit
def _softmax_multi_block_forward_kernel(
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
        m = tl.full([], -float("inf"), dtype=tl.float32)
        d = tl.zeros([], dtype=tl.float32)
        for start in tl.range(0, n_cols, BLOCK_SIZE):
            idx = start + offs
            mask = idx < n_cols
            xblk = tl.load(X_ptr + row_id * X_row_stride + idx, mask=mask, other=-float("inf"), cache_modifier=".ca")
            blk_max = tl.max(xblk, axis=0)

            if blk_max > m:
                correction = tl.exp(m - blk_max)
                d = d * correction
                m = blk_max

            # new_m = tl.maximum(m, blk_max)
            d = d + tl.sum(tl.exp(xblk - m), axis=0)
            # m = new_m

        for start in tl.range(0, n_cols, BLOCK_SIZE):
            idx = start + offs
            mask = idx < n_cols
            xblk = tl.load(X_ptr + row_id * X_row_stride + idx, mask=mask, other=-float("inf"), cache_modifier=".ca")
            yblk = tl.exp(xblk - m) / d
            tl.store(Y_ptr + row_id * Y_row_stride + idx, yblk, mask=mask, cache_modifier=".cs")
