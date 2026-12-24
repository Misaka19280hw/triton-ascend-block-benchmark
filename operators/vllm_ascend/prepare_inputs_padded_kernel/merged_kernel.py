"""Reconstructed from merged.ttir for vl046_217_8.

Specialized to spec.json and physical grid (7, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 4fe81000e891210f058d9a461c5af02f1c2117286fd1133c33486d3c03b28e39
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['num_reqs'])
def prepare_inputs_padded_kernel(
    cu_num_draft_tokens_ptr,
    valid_sampled_tokens_count_ptr,
    query_start_loc_gpu_ptr,
    token_indices_to_sample_ptr,
    num_rejected_tokens_gpu_ptr,
    num_reqs,
    BLOCK_SIZE: tl.constexpr,
):
    cst = tl.full((32,), 1, tl.int32)
    cst_0 = tl.full((32,), 0, tl.int32)
    c4_i32 = tl.full((), 32, tl.int32)
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    block_start_step = num_programs * c4_i32
    v0 = pid * c4_i32
    offsets = tl.arange(0, 32)
    mask = tl.broadcast_to(num_reqs, (32,))
    cu_draft_curr = tl.broadcast_to(cu_num_draft_tokens_ptr, (32,))
    valid_count = tl.broadcast_to(valid_sampled_tokens_count_ptr, (32,))
    q_last_tok_idx = tl.broadcast_to(query_start_loc_gpu_ptr, (32,))
    v1 = tl.broadcast_to(token_indices_to_sample_ptr, (32,))
    v2 = tl.broadcast_to(num_rejected_tokens_gpu_ptr, (32,))
    for block_start in tl.range(v0, num_reqs, block_start_step):
        offsets_1 = tl.broadcast_to(block_start, (32,))
        offsets_2 = offsets_1 + offsets
        mask_3 = offsets_2 < mask
        cu_draft_curr_4 = (cu_draft_curr + offsets_2)
        cu_draft_curr_5 = tl.load(cu_draft_curr_4, mask=mask_3, other=cst_0)
        prev_indices = offsets_2 - cst
        has_prev = offsets_2 > cst_0
        cu_draft_prev = mask_3 & has_prev
        cu_draft_prev_6 = (cu_draft_curr + prev_indices)
        cu_draft_prev_7 = tl.load(cu_draft_prev_6, mask=cu_draft_prev, other=cst_0)
        num_draft_tokens = cu_draft_curr_5 - cu_draft_prev_7
        num_draft_tokens_8 = tl.where(has_prev, num_draft_tokens, cu_draft_curr_5)
        valid_count_9 = (valid_count + offsets_2)
        valid_count_10 = tl.load(valid_count_9, mask=mask_3, other=cst_0)
        num_rejected = num_draft_tokens_8 + cst
        num_rejected_11 = num_rejected - valid_count_10
        num_rejected_12 = num_draft_tokens_8 > cst_0
        num_rejected_13 = tl.where(num_rejected_12, num_rejected_11, cst_0)
        q_last_tok_idx_14 = (q_last_tok_idx + offsets_2)
        q_last_tok_idx_15 = (q_last_tok_idx_14 + cst)
        q_last_tok_idx_16 = tl.load(q_last_tok_idx_15, mask=mask_3, other=cst_0)
        q_last_tok_idx_17 = q_last_tok_idx_16 - cst
        index_to_sample = q_last_tok_idx_17 - num_rejected_13
        v3 = (v1 + offsets_2)
        tl.store(v3, index_to_sample, mask=mask_3)
        v4 = (v2 + offsets_2)
        tl.store(v4, num_rejected_13, mask=mask_3)
    return
