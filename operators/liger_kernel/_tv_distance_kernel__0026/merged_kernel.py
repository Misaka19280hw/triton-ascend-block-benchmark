"""Reconstructed from merged.ttir for lk026_9.

Specialized to spec.json and physical grid (7, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 1963100b55e01ea5c3c51593ad6e5318dccee2334f6c356c8bc209f0f54bdaed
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
    total_rows: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_LABEL: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    reduction: tl.constexpr,
):
    c16_i32 = tl.full((), 16, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c512_i32 = tl.full((), 512, tl.int32)
    cst = tl.full((16,), -5.000000e-01, tl.float32)
    cst_0 = tl.full((16,), 5.000000e-01, tl.float32)
    cst_1 = tl.full((16,), 0.000000e+00, tl.float32)
    cst_2 = tl.full((), 0.000000e+00, tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 8, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 8)
    lpCount = tl.num_programs(0)
    num_threads = lpCount * lpFactor
    base_offsets = tl.arange(0, 16)
    mask = tl.broadcast_to(n_cols, (16,))
    for lpStep in tl.range(lpBase, c512_i32, num_threads, num_stages=3):
        lpInitial = tl.broadcast_to(lpStep, (8,))
        pid = lpInitial + lpOffsets
        lp1 = tl.broadcast_to(p_stride, (8,))
        p_row_ptr = pid * lp1
        lp2 = tl.broadcast_to(p_ptr, (8,))
        p_row_ptr_3 = (lp2 + p_row_ptr)
        lp3 = tl.broadcast_to(q_stride, (8,))
        q_row_ptr = pid * lp3
        lp4 = tl.broadcast_to(q_ptr, (8,))
        q_row_ptr_4 = (lp4 + q_row_ptr)
        lp5 = tl.broadcast_to(loss_ptr, (8,))
        loss_row_ptr = (lp5 + pid)
        lp6 = tl.broadcast_to(grads_stride, (8,))
        grads_row_ptr = pid * lp6
        lp7 = tl.broadcast_to(grads_ptr, (8,))
        grads_row_ptr_5 = (lp7 + grads_row_ptr)
        lp8 = tl.expand_dims(p_row_ptr_3, 1)
        p = tl.broadcast_to(lp8, (8, 16))
        lp9 = tl.expand_dims(q_row_ptr_4, 1)
        q = tl.broadcast_to(lp9, (8, 16))
        lp10 = tl.expand_dims(grads_row_ptr_5, 1)
        v0 = tl.broadcast_to(lp10, (8, 16))
        lp11 = tl.broadcast_to(cst_2, (8,))
        loss_sum_6 = lp11
        for i in tl.range(c0_i32, n_cols, c16_i32):
            offsets = tl.broadcast_to(i, (16,))
            offsets_7 = offsets + base_offsets
            mask_8 = offsets_7 < mask
            lp13 = tl.expand_dims(offsets_7, 0)
            lp12 = tl.broadcast_to(lp13, (8, 16))
            p_9 = (p + lp12)
            lp15 = tl.expand_dims(mask_8, 0)
            lp14 = tl.broadcast_to(lp15, (8, 16))
            lp17 = tl.expand_dims(cst_1, 0)
            lp16 = tl.broadcast_to(lp17, (8, 16))
            p_10 = tl.load(p_9, mask=lp14, other=lp16)
            lp19 = tl.expand_dims(offsets_7, 0)
            lp18 = tl.broadcast_to(lp19, (8, 16))
            q_11 = (q + lp18)
            lp21 = tl.expand_dims(mask_8, 0)
            lp20 = tl.broadcast_to(lp21, (8, 16))
            lp23 = tl.expand_dims(cst_1, 0)
            lp22 = tl.broadcast_to(lp23, (8, 16))
            q_12 = tl.load(q_11, mask=lp20, other=lp22)
            tv_loss = p_10 - q_12
            tv_loss_13 = tl.abs(tv_loss)
            lp25 = tl.expand_dims(cst_0, 0)
            lp24 = tl.broadcast_to(lp25, (8, 16))
            tv_loss_14 = tv_loss_13 * lp24
            grad_res = p_10 > q_12
            lp27 = tl.expand_dims(cst_0, 0)
            lp26 = tl.broadcast_to(lp27, (8, 16))
            lp29 = tl.expand_dims(cst, 0)
            lp28 = tl.broadcast_to(lp29, (8, 16))
            grad_res_15 = tl.where(grad_res, lp26, lp28)
            lp31 = tl.expand_dims(offsets_7, 0)
            lp30 = tl.broadcast_to(lp31, (8, 16))
            v1 = (v0 + lp30)
            lp33 = tl.expand_dims(mask_8, 0)
            lp32 = tl.broadcast_to(lp33, (8, 16))
            tl.store(v1, grad_res_15, mask=lp32)
            loss_sum_16 = tl.sum(tv_loss_14, axis=1)
            loss_sum_17 = loss_sum_6 + loss_sum_16
            loss_sum_6 = loss_sum_17
        loss_sum = loss_sum_6
        tl.store(loss_row_ptr, loss_sum)
    return
