"""Reconstructed from merged.ttir for lk070.

Specialized to spec.json and physical grid (256, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 477941bb6c7340d5061ca0ad395a53733921f02f6d124284e86da144c13f5794
"""
import triton
import triton.language as tl


@triton.jit
def _sparsemax_backward_kernel(
    o_ptr,
    go_ptr,
    gi_ptr,
    stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr,
):
    c1023_i32 = tl.full((), 1023, tl.int32)
    cst = tl.full((), 0.000000e+00, tl.float32)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst_0 = tl.full((), 9.99999997E-7, tl.float32)
    cst_1 = tl.full((1024,), 0.000000e+00, tl.float32)
    c1024_i32 = tl.full((), 1024, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 2, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 2)
    lpInitial = tl.broadcast_to(lpBase, (2,))
    row = lpInitial + lpOffsets
    lp1 = tl.broadcast_to(stride, (2,))
    o_row = row * lp1
    lp2 = tl.broadcast_to(o_ptr, (2,))
    o_row_2 = (lp2 + o_row)
    lp3 = tl.broadcast_to(go_ptr, (2,))
    go_row = (lp3 + o_row)
    lp4 = tl.broadcast_to(gi_ptr, (2,))
    gi_row = (lp4 + o_row)
    offs = tl.arange(0, 1024)
    v0 = n_cols + c1023_i32
    v1 = v0 // c1024_i32
    mask_iter = tl.broadcast_to(n_cols, (1024,))
    lp5 = tl.expand_dims(o_row_2, 1)
    o_val = tl.broadcast_to(lp5, (2, 1024))
    lp6 = tl.expand_dims(go_row, 1)
    go_val = tl.broadcast_to(lp6, (2, 1024))
    lp7 = tl.broadcast_to(cst, (2,))
    lp8 = tl.broadcast_to(cst, (2,))
    supp_cnt, go_sum_8 = lp7, lp8
    for i in tl.range(c0_i32, v1, c1_i32):
        offs_iter = i * c1024_i32
        offs_iter_9 = tl.broadcast_to(offs_iter, (1024,))
        offs_iter_10 = offs_iter_9 + offs
        mask_iter_11 = offs_iter_10 < mask_iter
        lp10 = tl.expand_dims(offs_iter_10, 0)
        lp9 = tl.broadcast_to(lp10, (2, 1024))
        o_val_12 = (o_val + lp9)
        lp12 = tl.expand_dims(mask_iter_11, 0)
        lp11 = tl.broadcast_to(lp12, (2, 1024))
        lp14 = tl.expand_dims(cst_1, 0)
        lp13 = tl.broadcast_to(lp14, (2, 1024))
        o_val_13 = tl.load(o_val_12, mask=lp11, other=lp13, cache_modifier='.ca')
        lp16 = tl.expand_dims(offs_iter_10, 0)
        lp15 = tl.broadcast_to(lp16, (2, 1024))
        go_val_14 = (go_val + lp15)
        lp18 = tl.expand_dims(mask_iter_11, 0)
        lp17 = tl.broadcast_to(lp18, (2, 1024))
        lp20 = tl.expand_dims(cst_1, 0)
        lp19 = tl.broadcast_to(lp20, (2, 1024))
        go_val_15 = tl.load(go_val_14, mask=lp17, other=lp19)
        lp22 = tl.expand_dims(cst_1, 0)
        lp21 = tl.broadcast_to(lp22, (2, 1024))
        supp = o_val_13 > lp21
        lp24 = tl.expand_dims(cst_1, 0)
        lp23 = tl.broadcast_to(lp24, (2, 1024))
        go_sum_16 = tl.where(supp, go_val_15, lp23)
        go_sum_17 = tl.reshape(go_sum_16, (2, 1024), can_reorder=True)
        go_sum_18 = tl.sum(go_sum_17, axis=1)
        go_sum_19 = go_sum_8 + go_sum_18
        supp_cnt_20 = supp.to(tl.float32)
        supp_cnt_21 = tl.reshape(supp_cnt_20, (2, 1024), can_reorder=True)
        supp_cnt_22 = tl.sum(supp_cnt_21, axis=1)
        supp_cnt_23 = supp_cnt + supp_cnt_22
        supp_cnt, go_sum_8 = supp_cnt_23, go_sum_19
    go_sum_result0, go_sum_result1 = supp_cnt, go_sum_8
    mask_iter_3 = tl.broadcast_to(n_cols, (1024,))
    lp25 = tl.expand_dims(o_row_2, 1)
    o_val_4 = tl.broadcast_to(lp25, (2, 1024))
    lp26 = tl.expand_dims(go_row, 1)
    go_val_5 = tl.broadcast_to(lp26, (2, 1024))
    lp27 = tl.broadcast_to(cst_0, (2,))
    gi_val = tl.maximum(go_sum_result0, lp27)
    gi_val_6 = go_sum_result1 / gi_val
    lp28 = tl.expand_dims(gi_val_6, 1)
    gi_val_7 = tl.broadcast_to(lp28, (2, 1024))
    lp29 = tl.expand_dims(gi_row, 1)
    v2 = tl.broadcast_to(lp29, (2, 1024))
    for i__r1 in tl.range(c0_i32, v1, c1_i32):
        offs_iter__r1 = i__r1 * c1024_i32
        offs_iter_8 = tl.broadcast_to(offs_iter__r1, (1024,))
        offs_iter_9__r1 = offs_iter_8 + offs
        mask_iter_10 = offs_iter_9__r1 < mask_iter_3
        lp31 = tl.expand_dims(offs_iter_9__r1, 0)
        lp30 = tl.broadcast_to(lp31, (2, 1024))
        o_val_11 = (o_val_4 + lp30)
        lp33 = tl.expand_dims(mask_iter_10, 0)
        lp32 = tl.broadcast_to(lp33, (2, 1024))
        lp35 = tl.expand_dims(cst_1, 0)
        lp34 = tl.broadcast_to(lp35, (2, 1024))
        o_val_12__r1 = tl.load(o_val_11, mask=lp32, other=lp34, cache_modifier='.ca')
        lp37 = tl.expand_dims(offs_iter_9__r1, 0)
        lp36 = tl.broadcast_to(lp37, (2, 1024))
        go_val_13 = (go_val_5 + lp36)
        lp39 = tl.expand_dims(mask_iter_10, 0)
        lp38 = tl.broadcast_to(lp39, (2, 1024))
        lp41 = tl.expand_dims(cst_1, 0)
        lp40 = tl.broadcast_to(lp41, (2, 1024))
        go_val_14__r1 = tl.load(go_val_13, mask=lp38, other=lp40)
        lp43 = tl.expand_dims(cst_1, 0)
        lp42 = tl.broadcast_to(lp43, (2, 1024))
        supp__r1 = o_val_12__r1 > lp42
        gi_val_15 = go_val_14__r1 - gi_val_7
        lp45 = tl.expand_dims(cst_1, 0)
        lp44 = tl.broadcast_to(lp45, (2, 1024))
        gi_val_16 = tl.where(supp__r1, gi_val_15, lp44)
        lp47 = tl.expand_dims(offs_iter_9__r1, 0)
        lp46 = tl.broadcast_to(lp47, (2, 1024))
        v3 = (v2 + lp46)
        lp49 = tl.expand_dims(mask_iter_10, 0)
        lp48 = tl.broadcast_to(lp49, (2, 1024))
        tl.store(v3, gi_val_16, mask=lp48, cache_modifier='.wb')
    return
