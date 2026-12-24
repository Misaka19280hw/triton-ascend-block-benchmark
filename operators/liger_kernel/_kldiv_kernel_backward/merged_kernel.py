"""Reconstructed from merged.ttir for lk051.

Specialized to spec.json and physical grid (224, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 d3885cb76c910e8b96d813108c560e928c487e691c9ac31a5e95147fd7662cfb
"""
import triton
import triton.language as tl


@triton.jit
def _kldiv_kernel_backward(
    target_ptr,
    target_stride,
    new_grads_ptr,
    new_grads_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
    log_target: tl.constexpr,
):
    c128_i32 = tl.full((), 128, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst = tl.full((128,), -1.000000e+00, tl.float32)
    cst_0 = tl.full((128,), 0.000000e+00, tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 16, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 16)
    lp1 = tl.broadcast_to(lpBase, (16,))
    pid = lp1 + lpOffsets
    pid_1 = pid.to(tl.int64)
    target_ptr_2 = target_stride.to(tl.int64)
    lp2 = tl.broadcast_to(target_ptr_2, (16,))
    target_ptr_3 = pid_1 * lp2
    lp3 = tl.broadcast_to(target_ptr, (16,))
    target_ptr_4 = (lp3 + target_ptr_3)
    new_grads_ptr_5 = new_grads_stride.to(tl.int64)
    lp4 = tl.broadcast_to(new_grads_ptr_5, (16,))
    new_grads_ptr_6 = pid_1 * lp4
    lp5 = tl.broadcast_to(new_grads_ptr, (16,))
    new_grads_ptr_7 = (lp5 + new_grads_ptr_6)
    offsets = tl.arange(0, 128)
    mask = tl.broadcast_to(n_cols, (128,))
    lp6 = tl.expand_dims(target_ptr_4, 1)
    target = tl.broadcast_to(lp6, (16, 128))
    lp7 = tl.expand_dims(new_grads_ptr_7, 1)
    v0 = tl.broadcast_to(lp7, (16, 128))
    for mask_8 in tl.range(c0_i32, n_cols, c128_i32):
        offsets_9 = tl.broadcast_to(mask_8, (128,))
        offsets_10 = offsets_9 + offsets
        mask_11 = offsets_10 < mask
        lp9 = tl.expand_dims(offsets_10, 0)
        lp8 = tl.broadcast_to(lp9, (16, 128))
        target_12 = (target + lp8)
        lp11 = tl.expand_dims(mask_11, 0)
        lp10 = tl.broadcast_to(lp11, (16, 128))
        lp13 = tl.expand_dims(cst_0, 0)
        lp12 = tl.broadcast_to(lp13, (16, 128))
        target_13 = tl.load(target_12, mask=lp10, other=lp12)
        lp15 = tl.expand_dims(cst, 0)
        lp14 = tl.broadcast_to(lp15, (16, 128))
        res = target_13 * lp14
        lp17 = tl.expand_dims(offsets_10, 0)
        lp16 = tl.broadcast_to(lp17, (16, 128))
        v1 = (v0 + lp16)
        lp19 = tl.expand_dims(mask_11, 0)
        lp18 = tl.broadcast_to(lp19, (16, 128))
        tl.store(v1, res, mask=lp18)
    return
