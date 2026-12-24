"""Reconstructed from merged.ttir for vl006_56_4096_8.

Specialized to spec.json and physical grid (7, 16, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 e3851de867df485342e63f6d4a963562a1798d284c119bedbd35e7d65533b255
"""
import triton
import triton.language as tl


@triton.jit
def token_bin_counts_and_mask_kernel(
    tokens_ptr,
    tokens_batch_stride,
    tokens_seq_stride,
    batch_size,
    seq_len,
    vocab_size,
    bin_counts_ptr,
    tp_rank,
    counts_batch_stride,
    counts_vocab_stride,
    SEQ_BLOCK: tl.constexpr,
):
    n_seq_blocks = tl.full((), 2047, tl.int32)
    cst = tl.full((2048,), 1, tl.int32)
    c256_i32 = tl.full((), 2048, tl.int32)
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    progs = tl.num_programs(0)
    vocab_start_idx = tp_rank * vocab_size
    n_seq_blocks_0 = seq_len + n_seq_blocks
    n_seq_blocks_1 = n_seq_blocks_0 // c256_i32
    linear_block = pid1 * progs
    linear_block_2 = linear_block + pid0
    total_blocks = batch_size * n_seq_blocks_1
    v0 = linear_block_2 >= total_blocks
    if v0:
        return
    else:
        batch_idx = linear_block_2 // n_seq_blocks_1
        seq_block_id = batch_idx * n_seq_blocks_1
        seq_block_id_3 = linear_block_2 - seq_block_id
        seq_start = seq_block_id_3 * c256_i32
        batch_tokens_start = batch_idx * tokens_batch_stride
        batch_tokens_start_4 = (tokens_ptr + batch_tokens_start)
        batch_counts_start = batch_idx * counts_batch_stride
        batch_counts_start_5 = (bin_counts_ptr + batch_counts_start)
        pos_offsets = tl.arange(0, 2048)
        pos_offsets_6 = tl.broadcast_to(seq_start, (2048,))
        pos_offsets_7 = pos_offsets_6 + pos_offsets
        pos_mask = tl.broadcast_to(seq_len, (2048,))
        pos_mask_8 = pos_offsets_7 < pos_mask
        token = vocab_size + vocab_start_idx
        token_9 = tl.broadcast_to(batch_tokens_start_4, (2048,))
        token_10 = (token_9 + pos_offsets_7)
        token_11 = tl.broadcast_to(token, (2048,))
        token_12 = tl.load(token_10, mask=pos_mask_8, other=token_11)
        local_token = tl.broadcast_to(vocab_start_idx, (2048,))
        local_token_13 = token_12 - local_token
        token_in_range = token_12 >= local_token
        token_in_range_14 = pos_mask_8 & token_in_range
        token_in_range_15 = tl.broadcast_to(vocab_size, (2048,))
        token_in_range_16 = local_token_13 < token_in_range_15
        token_in_range_17 = token_in_range_14 & token_in_range_16
        count_ptr = tl.broadcast_to(batch_counts_start_5, (2048,))
        count_ptr_18 = (count_ptr + local_token_13)
        v1 = tl.atomic_add(count_ptr_18, cst, mask=token_in_range_17, sem="acq_rel", scope="gpu")
        return
