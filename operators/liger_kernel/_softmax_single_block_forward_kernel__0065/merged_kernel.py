"""Reconstructed from merged.ttir for lk065.

Specialized to spec.json and physical grid (224, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 ea967f1135d79fa47baceecec2866d092b1608882444a0ce9ed824818ac837b5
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
    n_cores,
    BLOCK_SIZE: tl.constexpr,
):
    cst = tl.full((128,), float("-inf"), tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 16, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 16)
    lp1 = tl.broadcast_to(lpBase, (16,))
    pid = lp1 + lpOffsets
    offs = tl.arange(0, 128)
    mask = tl.broadcast_to(n_cols, (128,))
    mask_0 = offs < mask
    for lpStep in tl.range(lpBase, n_rows, n_cores):
        lp2 = tl.broadcast_to(lpStep, (16,))
        row_id = lp2 + lpOffsets
        lp3 = tl.broadcast_to(X_row_stride, (16,))
        x = row_id * lp3
        lp4 = tl.broadcast_to(X_ptr, (16,))
        x_1 = (lp4 + x)
        lp5 = tl.expand_dims(x_1, 1)
        x_2 = tl.broadcast_to(lp5, (16, 128))
        lp7 = tl.expand_dims(offs, 0)
        lp6 = tl.broadcast_to(lp7, (16, 128))
        x_3 = (x_2 + lp6)
        lp9 = tl.expand_dims(mask_0, 0)
        lp8 = tl.broadcast_to(lp9, (16, 128))
        lp11 = tl.expand_dims(cst, 0)
        lp10 = tl.broadcast_to(lp11, (16, 128))
        x_4 = tl.load(x_3, mask=lp8, other=lp10, cache_modifier='.ca')
        m = tl.max(x_4, axis=1)
        lp12 = tl.expand_dims(m, 1)
        e = tl.broadcast_to(lp12, (16, 128))
        e_5 = x_4 - e
        e_6 = tl.exp(e_5)
        d = tl.sum(e_6, axis=1)
        lp13 = tl.expand_dims(d, 1)
        y = tl.broadcast_to(lp13, (16, 128))
        y_7 = e_6 / y
        lp14 = tl.broadcast_to(Y_row_stride, (16,))
        v0 = row_id * lp14
        lp15 = tl.broadcast_to(Y_ptr, (16,))
        v1 = (lp15 + v0)
        lp16 = tl.expand_dims(v1, 1)
        v2 = tl.broadcast_to(lp16, (16, 128))
        lp18 = tl.expand_dims(offs, 0)
        lp17 = tl.broadcast_to(lp18, (16, 128))
        v3 = (v2 + lp17)
        lp20 = tl.expand_dims(mask_0, 0)
        lp19 = tl.broadcast_to(lp20, (16, 128))
        tl.store(v3, y_7, mask=lp19, cache_modifier='.cs')
    return
