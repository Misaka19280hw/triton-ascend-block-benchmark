"""Reconstructed from merged.ttir for V53-02.

Specialized to spec.json and physical grid (48, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 9dcd4ccb531f4d4e7c8971769a69155a5b76a04a8f51bd4adf87b28119e9dd39
"""
import triton
import triton.language as tl


@triton.jit
def _topk_log_softmax_kernel(
    output_ptr,
    logits_ptr,
    logits_stride,
    topk_ids_ptr,
    topk,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    PADDED_TOPK: tl.constexpr,
):
    topk_ids = tl.full((2, 2), 0, tl.int64)
    c12944_i32 = tl.full((), 12944, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    logits = tl.full((2, 2), 0.000000e+00, tl.float32)
    k_mask = tl.full((2, 2), 1, tl.int32)
    cst = tl.full((2,), 0.000000e+00, tl.float32)
    cst_0 = tl.full((2, 12944), float("-inf"), tl.float32)
    cst_1 = tl.full((2,), float("-inf"), tl.float32)
    physical = tl.program_id(0)
    merge_f = tl.full((), 2, tl.int32)
    first = physical * merge_f
    firsts = tl.broadcast_to(first, (2,))
    lanes = tl.arange(0, 2)
    req_idx = firsts + lanes
    row_ptr_strides = tl.broadcast_to(logits_stride, (2,))
    row_ptr = req_idx * row_ptr_strides
    bcast_row_ptr_2 = tl.broadcast_to(logits_ptr, (2,))
    row_ptr_2 = (bcast_row_ptr_2 + row_ptr)
    block_vec = tl.arange(0, 12944)
    block_expand = tl.expand_dims(block_vec, 0)
    block = tl.broadcast_to(block_expand, (2, 12944))
    logits_3 = tl.broadcast_to(vocab_size, (2, 12944))
    expand_logits_4 = tl.expand_dims(row_ptr_2, 1)
    logits_4 = tl.broadcast_to(expand_logits_4, (2, 12944))
    max_val_19 = cst_1
    for i in tl.range(c0_i32, vocab_size, c12944_i32):
        block_20 = tl.broadcast_to(i, (2, 12944))
        block_21 = block_20 + block
        logits_22 = block_21 < logits_3
        logits_23 = (logits_4 + block_21)
        logits_24 = tl.load(logits_23, mask=logits_22, other=cst_0)
        expand_max_val_25 = tl.expand_dims(max_val_19, 1)
        max_val_25 = tl.broadcast_to(expand_max_val_25, (2, 12944))
        max_val_26 = tl.maximum(logits_24, max_val_25, propagate_nan=tl.PropagateNan.ALL)
        max_val_27 = tl.reshape(max_val_26, (2, 12944), can_reorder=True)
        max_val_28 = tl.max(max_val_27, axis=1)
        max_val_19 = max_val_28
    max_val = max_val_19
    block_5_vec = tl.arange(0, 12944)
    block_5_expand = tl.expand_dims(block_5_vec, 0)
    block_5 = tl.broadcast_to(block_5_expand, (2, 12944))
    logits_6 = tl.broadcast_to(vocab_size, (2, 12944))
    expand_logits_7 = tl.expand_dims(row_ptr_2, 1)
    logits_7 = tl.broadcast_to(expand_logits_7, (2, 12944))
    expand_e = tl.expand_dims(max_val, 1)
    e = tl.broadcast_to(expand_e, (2, 12944))
    se_19 = cst
    for i__r1 in tl.range(c0_i32, vocab_size, c12944_i32):
        block_20__r1 = tl.broadcast_to(i__r1, (2, 12944))
        block_21__r1 = block_20__r1 + block_5
        logits_22__r1 = block_21__r1 < logits_6
        logits_23__r1 = (logits_7 + block_21__r1)
        logits_24__r1 = tl.load(logits_23__r1, mask=logits_22__r1, other=cst_0)
        e_25 = logits_24__r1 - e
        e_26 = tl.exp(e_25)
        se_27 = tl.reshape(e_26, (2, 12944), can_reorder=True)
        se_28 = tl.sum(se_27, axis=1)
        se_29 = se_19 + se_28
        se_19 = se_29
    se = se_19
    lse = tl.log(se)
    k_offset_vec = tl.arange(0, 2)
    k_offset_expand = tl.expand_dims(k_offset_vec, 0)
    k_offset = tl.broadcast_to(k_offset_expand, (2, 2))
    k_mask_8 = k_offset < k_mask
    bcast_topk_ids_9 = tl.broadcast_to(topk_ids_ptr, (2,))
    topk_ids_9 = (bcast_topk_ids_9 + req_idx)
    expand_topk_ids_10 = tl.expand_dims(topk_ids_9, 1)
    topk_ids_10 = tl.broadcast_to(expand_topk_ids_10, (2, 2))
    topk_ids_11 = (topk_ids_10 + k_offset)
    topk_ids_12 = tl.load(topk_ids_11, mask=k_mask_8, other=topk_ids)
    expand_logits_13 = tl.expand_dims(row_ptr_2, 1)
    logits_13 = tl.broadcast_to(expand_logits_13, (2, 2))
    logits_14 = (logits_13 + topk_ids_12)
    logits_15 = tl.load(logits_14, mask=k_mask_8, other=logits)
    expand_o = tl.expand_dims(lse, 1)
    o = tl.broadcast_to(expand_o, (2, 2))
    o_16 = logits_15 - o
    expand_o_17 = tl.expand_dims(max_val, 1)
    o_17 = tl.broadcast_to(expand_o_17, (2, 2))
    o_18 = o_16 - o_17
    bcast_0 = tl.broadcast_to(output_ptr, (2,))
    v0 = (bcast_0 + req_idx)
    expand_1 = tl.expand_dims(v0, 1)
    v1 = tl.broadcast_to(expand_1, (2, 2))
    v2 = (v1 + k_offset)
    tl.store(v2, o_18, mask=k_mask_8)
    return
