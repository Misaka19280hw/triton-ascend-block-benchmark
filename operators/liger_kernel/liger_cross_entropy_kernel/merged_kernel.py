"""Reconstructed from merged.ttir for lk027_0.

Specialized to spec.json and physical grid (64, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 fa7a4fcaff34c9db254a4de1efc1e0c10eaa19a955239edc7a1193ecb244416c
"""
import triton
import triton.language as tl

import triton.language.extra.cann.extension as _ttir_cann


@triton.jit
def liger_cross_entropy_kernel(
    X_ptr,
    X_stride,
    Y_ptr,
    Y_stride,
    weight_ptr,
    loss_ptr,
    z_loss_ptr,
    loss_stride,
    token_accuracy_ptr,
    token_accuracy_stride,
    n_cols,
    n_non_ignore,
    sum_non_ignore_weight,
    weight_sum,
    ignore_index,
    lse_square_scale: tl.constexpr,
    label_smoothing: tl.constexpr,
    reduction: tl.constexpr,
    softcap,
    RETURN_Z_LOSS: tl.constexpr,
    RETURN_TOKEN_ACCURACY: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_SOFTCAPPING: tl.constexpr,
    HAS_GRADIENTS: tl.constexpr,
):
    c64_i32 = tl.full((), 64, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst = tl.full((64,), float("-inf"), tl.float32)
    cst_0 = tl.full((), float("-inf"), tl.float32)
    cst_1 = tl.full((64,), 0.000000e+00, tl.float32)
    cst_2 = tl.full((), 0.000000e+00, tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 16, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 16)
    lp1 = tl.broadcast_to(lpBase, (16,))
    program_id = lp1 + lpOffsets
    program_id_3 = program_id.to(tl.int64)
    lp2 = tl.broadcast_to(Y_ptr, (16,))
    Y_ptr_4 = (lp2 + program_id_3)
    y = tl.load(Y_ptr_4)
    X_ptr_5 = X_stride.to(tl.int64)
    lp3 = tl.broadcast_to(X_ptr_5, (16,))
    X_ptr_6 = program_id_3 * lp3
    lp4 = tl.broadcast_to(X_ptr, (16,))
    X_ptr_7 = (lp4 + X_ptr_6)
    v0 = ignore_index.to(tl.int64)
    lp5 = tl.broadcast_to(v0, (16,))
    v1 = y == lp5
    allRows = tl.full((16,), True, tl.int1)
    validRows = v1 ^ allRows
    ignoreSlice = tl.expand_dims(v1, 1)
    activeSlice = tl.expand_dims(validRows, 1)
    ignoreMask = tl.broadcast_to(ignoreSlice, (16, 64))
    workMask = tl.broadcast_to(activeSlice, (16, 64))
    X_offsets = tl.arange(0, 64)
    v2 = tl.broadcast_to(n_cols, (64,))
    lp7 = tl.expand_dims(X_ptr_7, 1)
    v3 = tl.broadcast_to(lp7, (16, 64))
    for i in tl.range(c0_i32, n_cols, c64_i32):
        X_offsets_19 = tl.broadcast_to(i, (64,))
        X_offsets_20 = X_offsets_19 + X_offsets
        v4 = X_offsets_20 < v2
        lp9 = tl.expand_dims(X_offsets_20, 0)
        lp8 = tl.broadcast_to(lp9, (16, 64))
        v5 = (v3 + lp8)
        lp11 = tl.expand_dims(cst_1, 0)
        lp10 = tl.broadcast_to(lp11, (16, 64))
        lp13 = tl.expand_dims(v4, 0)
        lp12 = tl.broadcast_to(lp13, (16, 64))
        ignoreSafe = lp12 & ignoreMask
        tl.store(v5, lp10, mask=ignoreSafe)
    ori_X_y = X_ptr_6 + y
    lp15 = tl.broadcast_to(X_ptr, (16,))
    ori_X_y_9 = (lp15 + ori_X_y)
    ori_X_y_10 = tl.load(ori_X_y_9, mask=validRows)
    X_offsets_11 = tl.arange(0, 64)
    X_block = tl.broadcast_to(n_cols, (64,))
    lp16 = tl.expand_dims(X_ptr_7, 1)
    X_block_12 = tl.broadcast_to(lp16, (16, 64))
    lp17 = tl.broadcast_to(cst_0, (16,))
    lp18 = tl.broadcast_to(cst_2, (16,))
    m, d_19 = lp17, lp18
    for i__r1 in tl.range(c0_i32, n_cols, c64_i32):
        X_offsets_20__r1 = tl.broadcast_to(i__r1, (64,))
        X_offsets_21 = X_offsets_20__r1 + X_offsets_11
        X_block_22 = X_offsets_21 < X_block
        lp20 = tl.expand_dims(X_offsets_21, 0)
        lp19 = tl.broadcast_to(lp20, (16, 64))
        X_block_23 = (X_block_12 + lp19)
        lp22 = tl.expand_dims(X_block_22, 0)
        lp21 = tl.broadcast_to(lp22, (16, 64))
        lp24 = tl.expand_dims(cst, 0)
        lp23 = tl.broadcast_to(lp24, (16, 64))
        workSafe = lp21 & workMask
        X_block_24 = tl.load(X_block_23, mask=workSafe, other=lp23)
        block_max = tl.reshape(X_block_24, (16, 64), can_reorder=True)
        block_max_25 = tl.max(block_max, axis=1)
        m_new = tl.maximum(m, block_max_25)
        d_26 = m - m_new
        d_27 = tl.exp(d_26)
        d_28 = d_19 * d_27
        lp25 = tl.expand_dims(m_new, 1)
        d_29 = tl.broadcast_to(lp25, (16, 64))
        d_30 = X_block_24 - d_29
        d_31 = tl.exp(d_30)
        d_32 = tl.reshape(d_31, (16, 64), can_reorder=True)
        d_33 = tl.sum(d_32, axis=1)
        d_34 = d_28 + d_33
        m, d_19 = m_new, d_34
    d_result0, d_result1 = m, d_19
    step37 = tl.full((), 1, tl.int32)
    for j37 in tl.range(c0_i32, lpFactor, step37):
        slot37 = j37
        label37 = _ttir_cann.get_element(y, (slot37,))
        keep37 = label37 != v0
        if keep37:
            index37 = lpBase + j37
            pid37 = index37.to(tl.int64)
            loss_ptr_8 = (loss_ptr + pid37)
            rowmax37 = _ttir_cann.get_element(d_result0, (slot37,))
            rowsum37 = _ttir_cann.get_element(d_result1, (slot37,))
            logit37 = _ttir_cann.get_element(ori_X_y_10, (slot37,))
            lse = tl.log(rowsum37)
            lse_13 = rowmax37 + lse
            tl.debug_barrier()
            loss = lse_13 - logit37
            z_loss = lse_13 * cst_2
            z_loss_14 = z_loss * lse_13
            loss_15 = n_non_ignore.to(tl.float32)
            loss_16 = loss / loss_15
            z_loss_17 = z_loss_14 / loss_15
            loss_18 = loss_16 + z_loss_17
            tl.store(loss_ptr_8, loss_18)
    return
