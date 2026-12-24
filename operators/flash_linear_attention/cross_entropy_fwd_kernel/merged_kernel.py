"""Reconstructed from merged.ttir for gc019.

Specialized to spec.json and physical grid (112, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 057b994241db2514ec727726ff9f6b7a9be554289456ef50b2c2f364dece8380
"""
import triton
import triton.language as tl

@triton.jit
def _ttir_all(a, b):
    return a & b


@triton.jit
def cross_entropy_fwd_kernel(
    loss_ptr,
    lse_ptr,
    z_loss_ptr,
    logits_ptr,
    labels_ptr,
    label_smoothing,
    logit_scale,
    lse_square_scale,
    logit_softcapping,
    ignore_index,
    total_classes,
    class_start_idx,
    n_cols,
    n_rows,
    logits_row_stride,
    BLOCK_SIZE: tl.constexpr,
    HAS_SMOOTHING: tl.constexpr,
    HAS_SOFTCAPPING: tl.constexpr,
    SPLIT: tl.constexpr,
):
    c1_i32 = tl.full((), 1, tl.int32)
    cst = tl.full((), 0.000000e+00, tl.float32)
    logits = tl.full((64,), float("-inf"), tl.float32)
    c64_i32 = tl.full((), 64, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 8, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 8)
    lp1 = tl.broadcast_to(lpBase, (8,))
    row_idx = lp1 + lpOffsets
    col_block_idx = tl.program_id(1)
    logits_ptr_0 = logits_row_stride.to(tl.int64)
    logits_ptr_1 = row_idx.to(tl.int64)
    lp2 = tl.broadcast_to(logits_ptr_0, (8,))
    logits_ptr_2 = logits_ptr_1 * lp2
    lp3 = tl.broadcast_to(logits_ptr, (8,))
    logits_ptr_3 = (lp3 + logits_ptr_2)
    col_offsets = col_block_idx * c64_i32
    col_offsets_4 = tl.arange(0, 64)
    col_offsets_5 = tl.broadcast_to(col_offsets, (64,))
    col_offsets_6 = col_offsets_5 + col_offsets_4
    lp4 = tl.broadcast_to(labels_ptr, (8,))
    label_idx = (lp4 + row_idx)
    label_idx_7 = tl.load(label_idx)
    ceOffset = class_start_idx.to(tl.int64)
    ceLimit = n_cols.to(tl.int64)
    ceStop = ceOffset + ceLimit
    ceIgnored = ignore_index.to(tl.int64)
    ceMin = tl.broadcast_to(ceOffset, (8,))
    ceMax = tl.broadcast_to(ceStop, (8,))
    ceNull = tl.broadcast_to(ceIgnored, (8,))
    ceGe = label_idx_7 >= ceMin
    ceLt = label_idx_7 < ceMax
    ceUsed = label_idx_7 != ceNull
    ceIn = ceGe & ceLt
    ceValid = ceIn & ceUsed
    ceAll = tl.reduce(ceValid, 0, _ttir_all)
    if ceAll:
        logits_8 = tl.broadcast_to(n_cols, (64,))
        logits_9 = col_offsets_6 < logits_8
        lp5 = tl.expand_dims(logits_ptr_3, 1)
        logits_10 = tl.broadcast_to(lp5, (8, 64))
        lp7 = tl.expand_dims(col_offsets_6, 0)
        lp6 = tl.broadcast_to(lp7, (8, 64))
        logits_11 = (logits_10 + lp6)
        lp9 = tl.expand_dims(logits_9, 0)
        lp8 = tl.broadcast_to(lp9, (8, 64))
        lp11 = tl.expand_dims(logits, 0)
        lp10 = tl.broadcast_to(lp11, (8, 64))
        logits_12 = tl.load(logits_11, mask=lp8, other=lp10)
        logits_13 = tl.broadcast_to(logit_scale, (64,))
        lp13 = tl.expand_dims(logits_13, 0)
        lp12 = tl.broadcast_to(lp13, (8, 64))
        logits_14 = logits_12 * lp12
        max_logits = tl.max(logits_14, axis=1)
        lp14 = tl.expand_dims(max_logits, 1)
        lse = tl.broadcast_to(lp14, (8, 64))
        lse_15 = logits_14 - lse
        lse_16 = tl.exp(lse_15)
        lse_17 = tl.sum(lse_16, axis=1)
        lse_18 = tl.log(lse_17)
        lse_19 = lse_18 + max_logits
        v0 = col_block_idx * n_rows
        v1 = (lse_ptr + v0)
        lp15 = tl.broadcast_to(v1, (8,))
        v2 = (lp15 + row_idx)
        tl.store(v2, lse_19)
        v3 = ignore_index.to(tl.int64)
        lp16 = tl.broadcast_to(v3, (8,))
        v4 = label_idx_7 == lp16
        lp17 = tl.reduce(v4, 0, _ttir_all)
        if lp17:
            lp18 = tl.broadcast_to(cst, (8,))
            v5_result0, v5_result1 = lp18, lp18
        else:
            label_idx_20 = class_start_idx.to(tl.int64)
            lp19 = tl.broadcast_to(label_idx_20, (8,))
            label_idx_21 = label_idx_7 - lp19
            v10 = col_offsets.to(tl.int64)
            lp20 = tl.broadcast_to(v10, (8,))
            v11 = label_idx_21 >= lp20
            v12 = col_block_idx + c1_i32
            v13 = v12 * c64_i32
            v14 = tl.minimum(n_cols, v13)
            v15 = v14.to(tl.int64)
            lp21 = tl.broadcast_to(v15, (8,))
            v16 = label_idx_21 < lp21
            v17 = v11 & v16
            lp22 = tl.reduce(v17, 0, _ttir_all)
            if lp22:
                logits_label = logits_ptr_2 + label_idx_21
                lp23 = tl.broadcast_to(logits_ptr, (8,))
                logits_label_23 = (lp23 + logits_label)
                logits_label_24 = tl.load(logits_label_23)
                lp24 = tl.broadcast_to(logit_scale, (8,))
                logits_label_25 = logits_label_24 * lp24
                loss_26 = lse_19 - logits_label_25
                v18 = loss_26
            else:
                lp25 = tl.broadcast_to(cst, (8,))
                v18 = lp25
            lp26 = tl.broadcast_to(lse_square_scale, (8,))
            z_loss = lp26 * lse_19
            z_loss_22 = z_loss * lse_19
            loss = v18 + z_loss_22
            v5_result0, v5_result1 = loss, z_loss_22
        v6 = (loss_ptr + v0)
        lp27 = tl.broadcast_to(v6, (8,))
        v7 = (lp27 + row_idx)
        tl.store(v7, v5_result0)
        v8 = (z_loss_ptr + v0)
        lp28 = tl.broadcast_to(v8, (8,))
        v9 = (lp28 + row_idx)
        tl.store(v9, v5_result1)
    else:
        ceZero = tl.full((), 0, tl.int32)
        ceOne = tl.full((), 1, tl.int32)
        for ceLane in tl.range(ceZero, lpFactor, ceOne):
            ce_row_idx = lpBase + ceLane
            ce_col_block_idx = tl.program_id(1)
            ce_logits_ptr_0 = logits_row_stride.to(tl.int64)
            ce_logits_ptr_1 = ce_row_idx.to(tl.int64)
            ce_logits_ptr_2 = ce_logits_ptr_1 * ce_logits_ptr_0
            ce_logits_ptr_3 = (logits_ptr + ce_logits_ptr_2)
            ce_col_offsets = ce_col_block_idx * c64_i32
            ce_col_offsets_4 = tl.arange(0, 64)
            ce_col_offsets_5 = tl.broadcast_to(ce_col_offsets, (64,))
            ce_col_offsets_6 = ce_col_offsets_5 + ce_col_offsets_4
            ce_label_idx = (labels_ptr + ce_row_idx)
            ce_label_idx_7 = tl.load(ce_label_idx)
            ce_logits_8 = tl.broadcast_to(n_cols, (64,))
            ce_logits_9 = ce_col_offsets_6 < ce_logits_8
            ce_logits_10 = tl.broadcast_to(ce_logits_ptr_3, (64,))
            ce_logits_11 = (ce_logits_10 + ce_col_offsets_6)
            ce_logits_12 = tl.load(ce_logits_11, mask=ce_logits_9, other=logits)
            ce_logits_13 = tl.broadcast_to(logit_scale, (64,))
            ce_logits_14 = ce_logits_12 * ce_logits_13
            ce_max_logits = tl.max(ce_logits_14, axis=0)
            ce_lse = tl.broadcast_to(ce_max_logits, (64,))
            ce_lse_15 = ce_logits_14 - ce_lse
            ce_lse_16 = tl.exp(ce_lse_15)
            ce_lse_17 = tl.sum(ce_lse_16, axis=0)
            ce_lse_18 = tl.log(ce_lse_17)
            ce_lse_19 = ce_lse_18 + ce_max_logits
            ce_0 = ce_col_block_idx * n_rows
            ce_1 = (lse_ptr + ce_0)
            ce_2 = (ce_1 + ce_row_idx)
            tl.store(ce_2, ce_lse_19)
            ce_3 = ignore_index.to(tl.int64)
            ce_4 = ce_label_idx_7 == ce_3
            if ce_4:
                ce_5_result0, ce_5_result1 = cst, cst
            else:
                ce_label_idx_20 = class_start_idx.to(tl.int64)
                ce_label_idx_21 = ce_label_idx_7 - ce_label_idx_20
                ce_10 = ce_col_offsets.to(tl.int64)
                ce_11 = ce_label_idx_21 >= ce_10
                ce_12 = ce_col_block_idx + c1_i32
                ce_13 = ce_12 * c64_i32
                ce_14 = tl.minimum(n_cols, ce_13)
                ce_15 = ce_14.to(tl.int64)
                ce_16 = ce_label_idx_21 < ce_15
                ce_17 = ce_11 & ce_16
                if ce_17:
                    ce_logits_label = ce_logits_ptr_2 + ce_label_idx_21
                    ce_logits_label_23 = (logits_ptr + ce_logits_label)
                    ce_logits_label_24 = tl.load(ce_logits_label_23)
                    ce_logits_label_25 = ce_logits_label_24 * logit_scale
                    ce_loss_26 = ce_lse_19 - ce_logits_label_25
                    ce_18 = ce_loss_26
                else:
                    ce_18 = cst
                ce_z_loss = lse_square_scale * ce_lse_19
                ce_z_loss_22 = ce_z_loss * ce_lse_19
                ce_loss = ce_18 + ce_z_loss_22
                ce_5_result0, ce_5_result1 = ce_loss, ce_z_loss_22
            ce_6 = (loss_ptr + ce_0)
            ce_7 = (ce_6 + ce_row_idx)
            tl.store(ce_7, ce_5_result0)
            ce_8 = (z_loss_ptr + ce_0)
            ce_9 = (ce_8 + ce_row_idx)
            tl.store(ce_9, ce_5_result1)
    return
