"""Reconstructed from merged.ttir for lk074.

Specialized to spec.json and physical grid (128, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 8bbee4832f1da08d38f208611be8e54b7d655122a9c79446770c1bab0e5ac1b5
"""
import triton
import triton.language as tl


@triton.jit
def element_mul_kernel(
    X_ptr,
    X_stride,
    grad_output_ptr,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    c1024_i32 = tl.full((), 1024, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst = tl.full((1024,), 0.000000e+00, tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 4, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 4)
    lpInitial = tl.broadcast_to(lpBase, (4,))
    program_id = lpInitial + lpOffsets
    program_id_0 = program_id.to(tl.int64)
    X_ptr_1 = X_stride.to(tl.int64)
    lp1 = tl.broadcast_to(X_ptr_1, (4,))
    X_ptr_2 = program_id_0 * lp1
    lp2 = tl.broadcast_to(X_ptr, (4,))
    X_ptr_3 = (lp2 + X_ptr_2)
    grad_output = tl.load(grad_output_ptr)
    X_offsets = tl.arange(0, 1024)
    X_block = tl.broadcast_to(n_cols, (1024,))
    lp3 = tl.expand_dims(X_ptr_3, 1)
    X_block_4 = tl.broadcast_to(lp3, (4, 1024))
    v0 = tl.broadcast_to(grad_output, (1024,))
    for i in tl.range(c0_i32, n_cols, c1024_i32):
        X_offsets_5 = tl.broadcast_to(i, (1024,))
        X_offsets_6 = X_offsets_5 + X_offsets
        X_block_7 = X_offsets_6 < X_block
        lp5 = tl.expand_dims(X_offsets_6, 0)
        lp4 = tl.broadcast_to(lp5, (4, 1024))
        X_block_8 = (X_block_4 + lp4)
        lp7 = tl.expand_dims(X_block_7, 0)
        lp6 = tl.broadcast_to(lp7, (4, 1024))
        lp9 = tl.expand_dims(cst, 0)
        lp8 = tl.broadcast_to(lp9, (4, 1024))
        X_block_9 = tl.load(X_block_8, mask=lp6, other=lp8)
        lp11 = tl.expand_dims(v0, 0)
        lp10 = tl.broadcast_to(lp11, (4, 1024))
        v1 = X_block_9 * lp10
        lp13 = tl.expand_dims(X_block_7, 0)
        lp12 = tl.broadcast_to(lp13, (4, 1024))
        tl.store(X_block_8, v1, mask=lp12)
    return
