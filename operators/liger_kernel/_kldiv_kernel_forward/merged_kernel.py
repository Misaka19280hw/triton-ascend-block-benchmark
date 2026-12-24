"""Reconstructed from merged.ttir for lk050.

Specialized to spec.json and physical grid (128, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 09c966257abe8734897e732f75c9e900223b56a1346b18cd0d2bd40204a198ad
"""
import triton
import triton.language as tl


@triton.jit
def _kldiv_kernel_forward(
    y_ptr,
    y_stride,
    gt_ptr,
    gt_stride,
    loss_ptr,
    loss_stride,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
    log_target: tl.constexpr,
    reduction: tl.constexpr,
):
    c1024_i32 = tl.full((), 1024, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst = tl.full((1024,), 0.000000e+00, tl.float32)
    cst_0 = tl.full((), 0.000000e+00, tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 4, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 4)
    lpInitial = tl.broadcast_to(lpBase, (4,))
    pid = lpInitial + lpOffsets
    pid_1 = pid.to(tl.int64)
    y_ptr_2 = y_stride.to(tl.int64)
    lp1 = tl.broadcast_to(y_ptr_2, (4,))
    y_ptr_3 = pid_1 * lp1
    lp2 = tl.broadcast_to(y_ptr, (4,))
    y_ptr_4 = (lp2 + y_ptr_3)
    gt_ptr_5 = gt_stride.to(tl.int64)
    lp3 = tl.broadcast_to(gt_ptr_5, (4,))
    gt_ptr_6 = pid_1 * lp3
    lp4 = tl.broadcast_to(gt_ptr, (4,))
    gt_ptr_7 = (lp4 + gt_ptr_6)
    lp5 = tl.broadcast_to(loss_ptr, (4,))
    loss_ptr_8 = (lp5 + pid_1)
    base_offsets = tl.arange(0, 1024)
    mask = tl.broadcast_to(n_cols, (1024,))
    lp6 = tl.expand_dims(y_ptr_4, 1)
    y = tl.broadcast_to(lp6, (4, 1024))
    lp7 = tl.expand_dims(gt_ptr_7, 1)
    y_true = tl.broadcast_to(lp7, (4, 1024))
    loss = tl.broadcast_to(eps, (1024,))
    lp8 = tl.broadcast_to(cst_0, (4,))
    loss_sum_9 = lp8
    for i in tl.range(c0_i32, n_cols, c1024_i32):
        offsets = tl.broadcast_to(i, (1024,))
        offsets_10 = offsets + base_offsets
        mask_11 = offsets_10 < mask
        lp10 = tl.expand_dims(offsets_10, 0)
        lp9 = tl.broadcast_to(lp10, (4, 1024))
        y_12 = (y + lp9)
        lp12 = tl.expand_dims(mask_11, 0)
        lp11 = tl.broadcast_to(lp12, (4, 1024))
        lp14 = tl.expand_dims(cst, 0)
        lp13 = tl.broadcast_to(lp14, (4, 1024))
        y_13 = tl.load(y_12, mask=lp11, other=lp13)
        lp16 = tl.expand_dims(offsets_10, 0)
        lp15 = tl.broadcast_to(lp16, (4, 1024))
        y_true_14 = (y_true + lp15)
        lp18 = tl.expand_dims(mask_11, 0)
        lp17 = tl.broadcast_to(lp18, (4, 1024))
        lp20 = tl.expand_dims(cst, 0)
        lp19 = tl.broadcast_to(lp20, (4, 1024))
        y_true_15 = tl.load(y_true_14, mask=lp17, other=lp19)
        lp22 = tl.expand_dims(loss, 0)
        lp21 = tl.broadcast_to(lp22, (4, 1024))
        loss_16 = tl.maximum(y_true_15, lp21)
        loss_17 = tl.log(loss_16)
        loss_18 = loss_17 - y_13
        loss_19 = y_true_15 * loss_18
        loss_sum_20 = tl.sum(loss_19, axis=1)
        loss_sum_21 = loss_sum_9 + loss_sum_20
        loss_sum_9 = loss_sum_21
    loss_sum = loss_sum_9
    tl.store(loss_ptr_8, loss_sum)
    return
