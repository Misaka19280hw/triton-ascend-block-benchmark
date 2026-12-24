"""Reconstructed from merged.ttir for lk030_0.

Specialized to spec.json and physical grid (128, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 d43cc53c4a7b3f30635fb16d045387b866f43b2bfb5ded88194e67abe121b5f3
"""
import triton
import triton.language as tl


@triton.jit
def embedding_forward_kernel(
    embeddings_ptr,
    indices_ptr,
    output_ptr,
    n_elements,
    embedding_dim: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
):
    indices = tl.full((64,), 0, tl.int64)
    output_offsets = tl.full((64, 1), 4, tl.int32)
    embeddings = tl.full((64, 4), 0.000000e+00, tl.float32)
    embedding_offsets = tl.full((64, 1), 4, tl.int64)
    mask_n = tl.full((4,), 4, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    span = tl.full((), 64, tl.int32)
    lanes = tl.arange(0, 64)
    start_m = pid_m * span
    start_n = pid_n * c4_i32
    offsets_m = tl.arange(0, 4)
    offsets_m_0 = tl.broadcast_to(start_m, (64,))
    offsets_m_1 = offsets_m_0 + lanes
    mask_m = tl.broadcast_to(n_elements, (64,))
    mask_m_2 = offsets_m_1 < mask_m
    indices_3 = tl.broadcast_to(indices_ptr, (64,))
    indices_4 = (indices_3 + offsets_m_1)
    indices_5 = tl.load(indices_4, mask=mask_m_2, other=indices)
    offsets_n = tl.broadcast_to(start_n, (4,))
    offsets_n_6 = offsets_n + offsets_m
    mask_n_7 = offsets_n_6 < mask_n
    embedding_offsets_8 = tl.expand_dims(indices_5, 1)
    embedding_offsets_9 = embedding_offsets_8 * embedding_offsets
    embedding_offsets_10 = tl.expand_dims(offsets_n_6, 0)
    embedding_offsets_11 = embedding_offsets_10.to(tl.int64)
    embedding_offsets_12 = tl.broadcast_to(embedding_offsets_9, (64, 4))
    embedding_offsets_13 = tl.broadcast_to(embedding_offsets_11, (64, 4))
    embedding_offsets_14 = embedding_offsets_12 + embedding_offsets_13
    embeddings_15 = tl.expand_dims(mask_m_2, 1)
    embeddings_16 = tl.expand_dims(mask_n_7, 0)
    embeddings_17 = tl.broadcast_to(embeddings_15, (64, 4))
    embeddings_18 = tl.broadcast_to(embeddings_16, (64, 4))
    embeddings_19 = embeddings_17 & embeddings_18
    embeddings_20 = tl.broadcast_to(embeddings_ptr, (64, 4))
    embeddings_21 = (embeddings_20 + embedding_offsets_14)
    embeddings_22 = tl.load(embeddings_21, mask=embeddings_19, other=embeddings)
    output_offsets_23 = tl.expand_dims(offsets_m_1, 1)
    output_offsets_24 = output_offsets_23 * output_offsets
    output_offsets_25 = tl.broadcast_to(output_offsets_24, (64, 4))
    output_offsets_26 = tl.broadcast_to(embedding_offsets_10, (64, 4))
    output_offsets_27 = output_offsets_25 + output_offsets_26
    v0 = tl.broadcast_to(output_ptr, (64, 4))
    v1 = (v0 + output_offsets_27)
    tl.store(v1, embeddings_22, mask=embeddings_19)
    return
