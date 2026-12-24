"""Reconstructed from merged.ttir for lk020_9.

Specialized to spec.json and physical grid (7, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 11a90424714e6400ddf25256c639e5cc753c85add63b54b45092cbf82c84e295
"""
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
    cst = tl.full((256,), float("-inf"), tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 8, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 8)
    lpCount = tl.num_programs(0)
    num_progs = lpCount * lpFactor
    offs = tl.arange(0, 256)
    mask = tl.broadcast_to(n_cols, (256,))
    mask_0 = offs < mask
    for lpStep in tl.range(lpBase, n_rows, num_progs):
        lpInitial = tl.broadcast_to(lpStep, (8,))
        row_id = lpInitial + lpOffsets
        lp1 = tl.broadcast_to(X_row_stride, (8,))
        x = row_id * lp1
        lp2 = tl.broadcast_to(X_ptr, (8,))
        x_1 = (lp2 + x)
        lp3 = tl.expand_dims(x_1, 1)
        x_2 = tl.broadcast_to(lp3, (8, 256))
        lp5 = tl.expand_dims(offs, 0)
        lp4 = tl.broadcast_to(lp5, (8, 256))
        x_3 = (x_2 + lp4)
        lp7 = tl.expand_dims(mask_0, 0)
        lp6 = tl.broadcast_to(lp7, (8, 256))
        lp9 = tl.expand_dims(cst, 0)
        lp8 = tl.broadcast_to(lp9, (8, 256))
        x_4 = tl.load(x_3, mask=lp6, other=lp8, cache_modifier='.ca')
        m = tl.max(x_4, axis=1)
        lp10 = tl.expand_dims(m, 1)
        e = tl.broadcast_to(lp10, (8, 256))
        e_5 = x_4 - e
        e_6 = tl.exp(e_5)
        d = tl.sum(e_6, axis=1)
        lp11 = tl.expand_dims(d, 1)
        y = tl.broadcast_to(lp11, (8, 256))
        y_7 = e_6 / y
        lp12 = tl.broadcast_to(Y_row_stride, (8,))
        v0 = row_id * lp12
        lp13 = tl.broadcast_to(Y_ptr, (8,))
        v1 = (lp13 + v0)
        lp14 = tl.expand_dims(v1, 1)
        v2 = tl.broadcast_to(lp14, (8, 256))
        lp16 = tl.expand_dims(offs, 0)
        lp15 = tl.broadcast_to(lp16, (8, 256))
        v3 = (v2 + lp15)
        lp18 = tl.expand_dims(mask_0, 0)
        lp17 = tl.broadcast_to(lp18, (8, 256))
        tl.store(v3, y_7, mask=lp17, cache_modifier='.cs')
    return
