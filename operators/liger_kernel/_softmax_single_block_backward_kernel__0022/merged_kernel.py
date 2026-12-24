"""Reconstructed from merged.ttir for lk022_0.

Specialized to spec.json and physical grid (7, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 00573c349e92cc32bd7b6c1a58b2db9b172d1742000fe17e1651260055c8361e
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
    BLOCK_SIZE: tl.constexpr,
):
    cst = tl.full((256,), 0.000000e+00, tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 8, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 8)
    lpCount = tl.num_programs(0)
    num_progs = lpCount * lpFactor
    col_offs = tl.arange(0, 256)
    col_mask = tl.broadcast_to(n_cols, (256,))
    col_mask_0 = col_offs < col_mask
    for lpStep in tl.range(lpBase, n_rows, num_progs):
        lpInitial = tl.broadcast_to(lpStep, (8,))
        row_id = lpInitial + lpOffsets
        lp1 = tl.broadcast_to(dy_stride, (8,))
        dy = row_id * lp1
        lp2 = tl.broadcast_to(dy_ptr, (8,))
        dy_1 = (lp2 + dy)
        lp3 = tl.expand_dims(dy_1, 1)
        dy_2 = tl.broadcast_to(lp3, (8, 256))
        lp5 = tl.expand_dims(col_offs, 0)
        lp4 = tl.broadcast_to(lp5, (8, 256))
        dy_3 = (dy_2 + lp4)
        lp7 = tl.expand_dims(col_mask_0, 0)
        lp6 = tl.broadcast_to(lp7, (8, 256))
        lp9 = tl.expand_dims(cst, 0)
        lp8 = tl.broadcast_to(lp9, (8, 256))
        dy_4 = tl.load(dy_3, mask=lp6, other=lp8)
        lp10 = tl.broadcast_to(y_stride, (8,))
        y = row_id * lp10
        lp11 = tl.broadcast_to(y_ptr, (8,))
        y_5 = (lp11 + y)
        lp12 = tl.expand_dims(y_5, 1)
        y_6 = tl.broadcast_to(lp12, (8, 256))
        lp14 = tl.expand_dims(col_offs, 0)
        lp13 = tl.broadcast_to(lp14, (8, 256))
        y_7 = (y_6 + lp13)
        lp16 = tl.expand_dims(col_mask_0, 0)
        lp15 = tl.broadcast_to(lp16, (8, 256))
        lp18 = tl.expand_dims(cst, 0)
        lp17 = tl.broadcast_to(lp18, (8, 256))
        y_8 = tl.load(y_7, mask=lp15, other=lp17, cache_modifier='.ca')
        dot = dy_4 * y_8
        dot_9 = tl.sum(dot, axis=1)
        lp19 = tl.expand_dims(dot_9, 1)
        dx = tl.broadcast_to(lp19, (8, 256))
        dx_10 = dy_4 - dx
        dx_11 = y_8 * dx_10
        lp20 = tl.broadcast_to(dx_stride, (8,))
        v0 = row_id * lp20
        lp21 = tl.broadcast_to(dx_ptr, (8,))
        v1 = (lp21 + v0)
        lp22 = tl.expand_dims(v1, 1)
        v2 = tl.broadcast_to(lp22, (8, 256))
        lp24 = tl.expand_dims(col_offs, 0)
        lp23 = tl.broadcast_to(lp24, (8, 256))
        v3 = (v2 + lp23)
        lp26 = tl.expand_dims(col_mask_0, 0)
        lp25 = tl.broadcast_to(lp26, (8, 256))
        tl.store(v3, dx_11, mask=lp25, cache_modifier='.wb')
    return
