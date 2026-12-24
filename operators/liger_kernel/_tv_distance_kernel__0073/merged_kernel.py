"""Reconstructed from merged.ttir for lk073.

Specialized to spec.json and physical grid (128, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 d567409afa4f13d806a86a855bef6d9ebae01c8c53f7c6ee5d3e6386887c2801
"""
import triton
import triton.language as tl


@triton.jit
def _tv_distance_kernel(
    p_ptr,
    p_stride,
    q_ptr,
    q_stride,
    loss_ptr,
    loss_stride,
    grads_ptr,
    grads_stride,
    label_ptr,
    ignore_index: tl.constexpr,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
    HAS_LABEL: tl.constexpr,
    reduction: tl.constexpr,
):
    c1024_i32 = tl.full((), 1024, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst = tl.full((1024,), -5.000000e-01, tl.float32)
    cst_0 = tl.full((1024,), 5.000000e-01, tl.float32)
    cst_1 = tl.full((1024,), 0.000000e+00, tl.float32)
    cst_2 = tl.full((), 0.000000e+00, tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 4, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 4)
    lpInitial = tl.broadcast_to(lpBase, (4,))
    pid = lpInitial + lpOffsets
    pid_3 = pid.to(tl.int64)
    p_ptr_4 = p_stride.to(tl.int64)
    lp1 = tl.broadcast_to(p_ptr_4, (4,))
    p_ptr_5 = pid_3 * lp1
    lp2 = tl.broadcast_to(p_ptr, (4,))
    p_ptr_6 = (lp2 + p_ptr_5)
    q_ptr_7 = q_stride.to(tl.int64)
    lp3 = tl.broadcast_to(q_ptr_7, (4,))
    q_ptr_8 = pid_3 * lp3
    lp4 = tl.broadcast_to(q_ptr, (4,))
    q_ptr_9 = (lp4 + q_ptr_8)
    lp5 = tl.broadcast_to(loss_ptr, (4,))
    loss_ptr_10 = (lp5 + pid_3)
    grads_ptr_11 = grads_stride.to(tl.int64)
    lp6 = tl.broadcast_to(grads_ptr_11, (4,))
    grads_ptr_12 = pid_3 * lp6
    lp7 = tl.broadcast_to(grads_ptr, (4,))
    grads_ptr_13 = (lp7 + grads_ptr_12)
    base_offsets = tl.arange(0, 1024)
    mask = tl.broadcast_to(n_cols, (1024,))
    lp8 = tl.expand_dims(p_ptr_6, 1)
    p = tl.broadcast_to(lp8, (4, 1024))
    lp9 = tl.expand_dims(q_ptr_9, 1)
    q = tl.broadcast_to(lp9, (4, 1024))
    lp10 = tl.expand_dims(grads_ptr_13, 1)
    v0 = tl.broadcast_to(lp10, (4, 1024))
    lp11 = tl.broadcast_to(cst_2, (4,))
    loss_sum_14 = lp11
    for i in tl.range(c0_i32, n_cols, c1024_i32):
        offsets = tl.broadcast_to(i, (1024,))
        offsets_15 = offsets + base_offsets
        mask_16 = offsets_15 < mask
        lp13 = tl.expand_dims(offsets_15, 0)
        lp12 = tl.broadcast_to(lp13, (4, 1024))
        p_17 = (p + lp12)
        lp15 = tl.expand_dims(mask_16, 0)
        lp14 = tl.broadcast_to(lp15, (4, 1024))
        lp17 = tl.expand_dims(cst_1, 0)
        lp16 = tl.broadcast_to(lp17, (4, 1024))
        p_18 = tl.load(p_17, mask=lp14, other=lp16)
        lp19 = tl.expand_dims(offsets_15, 0)
        lp18 = tl.broadcast_to(lp19, (4, 1024))
        q_19 = (q + lp18)
        lp21 = tl.expand_dims(mask_16, 0)
        lp20 = tl.broadcast_to(lp21, (4, 1024))
        lp23 = tl.expand_dims(cst_1, 0)
        lp22 = tl.broadcast_to(lp23, (4, 1024))
        q_20 = tl.load(q_19, mask=lp20, other=lp22)
        tv_loss = p_18 - q_20
        tv_loss_21 = tl.abs(tv_loss)
        lp25 = tl.expand_dims(cst_0, 0)
        lp24 = tl.broadcast_to(lp25, (4, 1024))
        tv_loss_22 = tv_loss_21 * lp24
        grad_res = p_18 > q_20
        lp27 = tl.expand_dims(cst_0, 0)
        lp26 = tl.broadcast_to(lp27, (4, 1024))
        lp29 = tl.expand_dims(cst, 0)
        lp28 = tl.broadcast_to(lp29, (4, 1024))
        grad_res_23 = tl.where(grad_res, lp26, lp28)
        lp31 = tl.expand_dims(offsets_15, 0)
        lp30 = tl.broadcast_to(lp31, (4, 1024))
        v1 = (v0 + lp30)
        lp33 = tl.expand_dims(mask_16, 0)
        lp32 = tl.broadcast_to(lp33, (4, 1024))
        tl.store(v1, grad_res_23, mask=lp32)
        loss_sum_24 = tl.sum(tv_loss_22, axis=1)
        loss_sum_25 = loss_sum_14 + loss_sum_24
        loss_sum_14 = loss_sum_25
    loss_sum = loss_sum_14
    tl.store(loss_ptr_10, loss_sum)
    return
