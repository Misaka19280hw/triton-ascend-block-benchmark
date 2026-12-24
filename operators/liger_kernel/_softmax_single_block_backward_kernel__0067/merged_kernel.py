"""Reconstructed from merged.ttir for lk067.

Specialized to spec.json and physical grid (224, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 6ff7f3b3af202307122c6b5c84e8ae0bb57c34a5f689de55ed0ebde9dd7a8284
"""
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
    cst = tl.full((128,), 0.000000e+00, tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 16, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 16)
    lp1 = tl.broadcast_to(lpBase, (16,))
    pid = lp1 + lpOffsets
    col_offs = tl.arange(0, 128)
    col_mask = tl.broadcast_to(n_cols, (128,))
    col_mask_0 = col_offs < col_mask
    for lpStep in tl.range(lpBase, n_rows, n_cores):
        lp2 = tl.broadcast_to(lpStep, (16,))
        row_id = lp2 + lpOffsets
        lp3 = tl.broadcast_to(dy_stride, (16,))
        dy = row_id * lp3
        lp4 = tl.broadcast_to(dy_ptr, (16,))
        dy_1 = (lp4 + dy)
        lp5 = tl.expand_dims(dy_1, 1)
        dy_2 = tl.broadcast_to(lp5, (16, 128))
        lp7 = tl.expand_dims(col_offs, 0)
        lp6 = tl.broadcast_to(lp7, (16, 128))
        dy_3 = (dy_2 + lp6)
        lp9 = tl.expand_dims(col_mask_0, 0)
        lp8 = tl.broadcast_to(lp9, (16, 128))
        lp11 = tl.expand_dims(cst, 0)
        lp10 = tl.broadcast_to(lp11, (16, 128))
        dy_4 = tl.load(dy_3, mask=lp8, other=lp10)
        lp12 = tl.broadcast_to(y_stride, (16,))
        y = row_id * lp12
        lp13 = tl.broadcast_to(y_ptr, (16,))
        y_5 = (lp13 + y)
        lp14 = tl.expand_dims(y_5, 1)
        y_6 = tl.broadcast_to(lp14, (16, 128))
        lp16 = tl.expand_dims(col_offs, 0)
        lp15 = tl.broadcast_to(lp16, (16, 128))
        y_7 = (y_6 + lp15)
        lp18 = tl.expand_dims(col_mask_0, 0)
        lp17 = tl.broadcast_to(lp18, (16, 128))
        lp20 = tl.expand_dims(cst, 0)
        lp19 = tl.broadcast_to(lp20, (16, 128))
        y_8 = tl.load(y_7, mask=lp17, other=lp19, cache_modifier='.ca')
        dot = dy_4 * y_8
        dot_9 = tl.sum(dot, axis=1)
        lp21 = tl.expand_dims(dot_9, 1)
        dx = tl.broadcast_to(lp21, (16, 128))
        dx_10 = dy_4 - dx
        dx_11 = y_8 * dx_10
        lp22 = tl.broadcast_to(dx_stride, (16,))
        v0 = row_id * lp22
        lp23 = tl.broadcast_to(dx_ptr, (16,))
        v1 = (lp23 + v0)
        lp24 = tl.expand_dims(v1, 1)
        v2 = tl.broadcast_to(lp24, (16, 128))
        lp26 = tl.expand_dims(col_offs, 0)
        lp25 = tl.broadcast_to(lp26, (16, 128))
        v3 = (v2 + lp25)
        lp28 = tl.expand_dims(col_mask_0, 0)
        lp27 = tl.broadcast_to(lp28, (16, 128))
        tl.store(v3, dx_11, mask=lp27, cache_modifier='.wb')
    return
