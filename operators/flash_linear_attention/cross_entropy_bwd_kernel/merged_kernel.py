"""Reconstructed from merged.ttir for gc018.

Specialized to spec.json and physical grid (112, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 2050add5bdda74bbac46df28169417f42f43725ac2f9ac9ba399791524d07212
"""
import triton
import triton.language as tl

@triton.jit
def _ttir_all(a, b):
    return a & b


@triton.jit
def cross_entropy_bwd_kernel(
    dlogits_ptr,
    dloss_ptr,
    logits_ptr,
    lse_ptr,
    labels_ptr,
    label_smoothing,
    logit_scale,
    lse_square_scale,
    logit_softcapping,
    ignore_index,
    total_classes,
    class_start_idx,
    n_cols,
    logits_row_stride,
    dlogits_row_stride,
    dloss_row_stride,
    BLOCK_SIZE: tl.constexpr,
    HAS_SMOOTHING: tl.constexpr,
    HAS_SOFTCAPPING: tl.constexpr,
):
    probs = tl.full((64,), 1.000000e+00, tl.float32)
    cst = tl.full((), 2.000000e+00, tl.float32)
    logits = tl.full((64,), float("-inf"), tl.float32)
    cst_0 = tl.full((), 0.000000e+00, tl.float32)
    c64_i32 = tl.full((), 64, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 8, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 8)
    lp1 = tl.broadcast_to(lpBase, (8,))
    row_idx = lp1 + lpOffsets
    col_block_idx = tl.program_id(1)
    logits_ptr_1 = logits_row_stride.to(tl.int64)
    logits_ptr_2 = row_idx.to(tl.int64)
    lp2 = tl.broadcast_to(logits_ptr_1, (8,))
    logits_ptr_3 = logits_ptr_2 * lp2
    lp3 = tl.broadcast_to(logits_ptr, (8,))
    logits_ptr_4 = (lp3 + logits_ptr_3)
    dlogits_ptr_5 = dlogits_row_stride.to(tl.int64)
    lp4 = tl.broadcast_to(dlogits_ptr_5, (8,))
    dlogits_ptr_6 = logits_ptr_2 * lp4
    lp5 = tl.broadcast_to(dlogits_ptr, (8,))
    dlogits_ptr_7 = (lp5 + dlogits_ptr_6)
    col_offsets = col_block_idx * c64_i32
    col_offsets_8 = tl.arange(0, 64)
    col_offsets_9 = tl.broadcast_to(col_offsets, (64,))
    col_offsets_10 = col_offsets_9 + col_offsets_8
    lp6 = tl.broadcast_to(labels_ptr, (8,))
    label_idx = (lp6 + row_idx)
    label_idx_11 = tl.load(label_idx)
    v0 = ignore_index.to(tl.int64)
    lp7 = tl.broadcast_to(v0, (8,))
    v1 = label_idx_11 != lp7
    lp8 = tl.reduce(v1, 0, _ttir_all)
    if lp8:
        if lp8:
            lp9 = tl.broadcast_to(dloss_ptr, (8,))
            dloss = (lp9 + row_idx)
            dloss_35 = tl.load(dloss)
            v2 = dloss_35
        else:
            lp10 = tl.broadcast_to(cst_0, (8,))
            v2 = lp10
        logits_12 = tl.broadcast_to(n_cols, (64,))
        logits_13 = col_offsets_10 < logits_12
        lp11 = tl.expand_dims(logits_ptr_4, 1)
        logits_14 = tl.broadcast_to(lp11, (8, 64))
        lp13 = tl.expand_dims(col_offsets_10, 0)
        lp12 = tl.broadcast_to(lp13, (8, 64))
        logits_15 = (logits_14 + lp12)
        lp15 = tl.expand_dims(logits_13, 0)
        lp14 = tl.broadcast_to(lp15, (8, 64))
        lp17 = tl.expand_dims(logits, 0)
        lp16 = tl.broadcast_to(lp17, (8, 64))
        logits_16 = tl.load(logits_15, mask=lp14, other=lp16)
        logits_17 = tl.broadcast_to(logit_scale, (64,))
        lp19 = tl.expand_dims(logits_17, 0)
        lp18 = tl.broadcast_to(lp19, (8, 64))
        logits_18 = logits_16 * lp18
        lp20 = tl.broadcast_to(lse_ptr, (8,))
        lse = (lp20 + row_idx)
        lse_19 = tl.load(lse)
        lp21 = tl.expand_dims(lse_19, 1)
        probs_20 = tl.broadcast_to(lp21, (8, 64))
        probs_21 = logits_18 - probs_20
        probs_22 = tl.exp(probs_21)
        probs_23 = lse_square_scale * cst
        lp22 = tl.broadcast_to(probs_23, (8,))
        probs_24 = lp22 * lse_19
        lp23 = tl.expand_dims(probs_24, 1)
        probs_25 = tl.broadcast_to(lp23, (8, 64))
        probs_26 = probs_25 * probs_22
        probs_27 = probs_22 + probs_26
        label_idx_28 = class_start_idx.to(tl.int64)
        lp24 = tl.broadcast_to(label_idx_28, (8,))
        label_idx_29 = label_idx_11 - lp24
        probs_30 = col_offsets_10.to(tl.int64)
        lp25 = tl.expand_dims(label_idx_29, 1)
        probs_31 = tl.broadcast_to(lp25, (8, 64))
        lp27 = tl.expand_dims(probs_30, 0)
        lp26 = tl.broadcast_to(lp27, (8, 64))
        probs_32 = lp26 == probs_31
        lp29 = tl.expand_dims(probs, 0)
        lp28 = tl.broadcast_to(lp29, (8, 64))
        probs_33 = probs_27 - lp28
        probs_34 = tl.where(probs_32, probs_33, probs_27)
        lp30 = tl.expand_dims(dlogits_ptr_7, 1)
        v3 = tl.broadcast_to(lp30, (8, 64))
        lp32 = tl.expand_dims(col_offsets_10, 0)
        lp31 = tl.broadcast_to(lp32, (8, 64))
        v4 = (v3 + lp31)
        lp33 = tl.broadcast_to(logit_scale, (8,))
        v5 = v2 * lp33
        lp34 = tl.expand_dims(v5, 1)
        v6 = tl.broadcast_to(lp34, (8, 64))
        v7 = v6 * probs_34
        lp36 = tl.expand_dims(logits_13, 0)
        lp35 = tl.broadcast_to(lp36, (8, 64))
        tl.store(v4, v7, mask=lp35)
    else:
        ceZero = tl.full((), 0, tl.int32)
        ceOne = tl.full((), 1, tl.int32)
        for ceLane in tl.range(ceZero, lpFactor, ceOne):
            ce_row_idx = lpBase + ceLane
            ce_col_block_idx = tl.program_id(1)
            ce_logits_ptr_1 = logits_row_stride.to(tl.int64)
            ce_logits_ptr_2 = ce_row_idx.to(tl.int64)
            ce_logits_ptr_3 = ce_logits_ptr_2 * ce_logits_ptr_1
            ce_logits_ptr_4 = (logits_ptr + ce_logits_ptr_3)
            ce_dlogits_ptr_5 = dlogits_row_stride.to(tl.int64)
            ce_dlogits_ptr_6 = ce_logits_ptr_2 * ce_dlogits_ptr_5
            ce_dlogits_ptr_7 = (dlogits_ptr + ce_dlogits_ptr_6)
            ce_col_offsets = ce_col_block_idx * c64_i32
            ce_col_offsets_8 = tl.arange(0, 64)
            ce_col_offsets_9 = tl.broadcast_to(ce_col_offsets, (64,))
            ce_col_offsets_10 = ce_col_offsets_9 + ce_col_offsets_8
            ce_label_idx = (labels_ptr + ce_row_idx)
            ce_label_idx_11 = tl.load(ce_label_idx)
            ce_0 = ignore_index.to(tl.int64)
            ce_1 = ce_label_idx_11 != ce_0
            if ce_1:
                ce_dloss = (dloss_ptr + ce_row_idx)
                ce_dloss_35 = tl.load(ce_dloss)
                ce_2 = ce_dloss_35
            else:
                ce_2 = cst_0
            ce_logits_12 = tl.broadcast_to(n_cols, (64,))
            ce_logits_13 = ce_col_offsets_10 < ce_logits_12
            ce_logits_14 = tl.broadcast_to(ce_logits_ptr_4, (64,))
            ce_logits_15 = (ce_logits_14 + ce_col_offsets_10)
            ce_logits_16 = tl.load(ce_logits_15, mask=ce_logits_13, other=logits)
            ce_logits_17 = tl.broadcast_to(logit_scale, (64,))
            ce_logits_18 = ce_logits_16 * ce_logits_17
            ce_lse = (lse_ptr + ce_row_idx)
            ce_lse_19 = tl.load(ce_lse)
            ce_probs_20 = tl.broadcast_to(ce_lse_19, (64,))
            ce_probs_21 = ce_logits_18 - ce_probs_20
            ce_probs_22 = tl.exp(ce_probs_21)
            ce_probs_23 = lse_square_scale * cst
            ce_probs_24 = ce_probs_23 * ce_lse_19
            ce_probs_25 = tl.broadcast_to(ce_probs_24, (64,))
            ce_probs_26 = ce_probs_25 * ce_probs_22
            ce_probs_27 = ce_probs_22 + ce_probs_26
            ce_label_idx_28 = class_start_idx.to(tl.int64)
            ce_label_idx_29 = ce_label_idx_11 - ce_label_idx_28
            ce_probs_30 = ce_col_offsets_10.to(tl.int64)
            ce_probs_31 = tl.broadcast_to(ce_label_idx_29, (64,))
            ce_probs_32 = ce_probs_30 == ce_probs_31
            ce_probs_33 = ce_probs_27 - probs
            ce_probs_34 = tl.where(ce_probs_32, ce_probs_33, ce_probs_27)
            ce_3 = tl.broadcast_to(ce_dlogits_ptr_7, (64,))
            ce_4 = (ce_3 + ce_col_offsets_10)
            ce_5 = ce_2 * logit_scale
            ce_6 = tl.broadcast_to(ce_5, (64,))
            ce_7 = ce_6 * ce_probs_34
            tl.store(ce_4, ce_7, mask=ce_logits_13)
    return
