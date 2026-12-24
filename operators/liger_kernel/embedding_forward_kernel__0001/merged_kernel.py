"""Reconstructed from merged.ttir for lk001_4.

Specialized to spec.json and physical grid (7, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 5fdeb73f650add0dbfb5f49119035ff7326f9620d60ebc39bc5cfab67a518655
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
    NUM_STAGES: tl.constexpr,
):
    grid_n = tl.full((), 224, tl.int32)
    grid_m = tl.full((), 1, tl.int32)
    cst = tl.full((2,), 0, tl.int64)
    cst_0 = tl.full((2, 1), 28672, tl.int32)
    cst_1 = tl.full((2, 1024), 0.000000e+00, tl.float32)
    cst_2 = tl.full((2, 1), 28672, tl.int64)
    cst_3 = tl.full((1024,), 28672, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    c2_i32 = tl.full((), 2, tl.int32)
    pack = tl.full((), 8, tl.int32)
    physical = tl.program_id(0)
    pid = physical * pack
    physicalCount = tl.num_programs(0)
    num_progs = physicalCount * pack
    grid_m_4 = n_elements + grid_m
    grid_m_5 = grid_m_4 // c2_i32
    total_2d_blocks = grid_m_5 * grid_n
    offsets_m = tl.arange(0, 2)
    mask_m = tl.broadcast_to(n_elements, (2,))
    indices = tl.broadcast_to(indices_ptr, (2,))
    offsets_n = tl.arange(0, 1024)
    embeddings = tl.broadcast_to(embeddings_ptr, (2, 1024))
    v0 = tl.broadcast_to(output_ptr, (2, 1024))
    for block_idx in tl.range(pid, total_2d_blocks, num_progs, num_stages=3):
        block_m = block_idx // grid_n
        block_n = block_idx % grid_n
        start_m = block_m * c2_i32
        start_n = block_n * c128_i32
        offsets_m_6 = tl.broadcast_to(start_m, (2,))
        offsets_m_7 = offsets_m_6 + offsets_m
        mask_m_8 = offsets_m_7 < mask_m
        indices_9 = (indices + offsets_m_7)
        indices_10 = tl.load(indices_9, mask=mask_m_8, other=cst)
        offsets_n_11 = tl.broadcast_to(start_n, (1024,))
        offsets_n_12 = offsets_n_11 + offsets_n
        mask_n = offsets_n_12 < cst_3
        block_mask = tl.expand_dims(mask_m_8, 1)
        block_mask_13 = tl.expand_dims(mask_n, 0)
        block_mask_14 = tl.broadcast_to(block_mask, (2, 1024))
        block_mask_15 = tl.broadcast_to(block_mask_13, (2, 1024))
        block_mask_16 = block_mask_14 & block_mask_15
        embedding_offsets = tl.expand_dims(indices_10, 1)
        embedding_offsets_17 = embedding_offsets * cst_2
        embedding_offsets_18 = tl.expand_dims(offsets_n_12, 0)
        embedding_offsets_19 = embedding_offsets_18.to(tl.int64)
        embedding_offsets_20 = tl.broadcast_to(embedding_offsets_17, (2, 1024))
        embedding_offsets_21 = tl.broadcast_to(embedding_offsets_19, (2, 1024))
        embedding_offsets_22 = embedding_offsets_20 + embedding_offsets_21
        embeddings_23 = (embeddings + embedding_offsets_22)
        embeddings_24 = tl.load(embeddings_23, mask=block_mask_16, other=cst_1)
        output_offsets = tl.expand_dims(offsets_m_7, 1)
        output_offsets_25 = output_offsets * cst_0
        output_offsets_26 = tl.broadcast_to(output_offsets_25, (2, 1024))
        output_offsets_27 = tl.broadcast_to(embedding_offsets_18, (2, 1024))
        output_offsets_28 = output_offsets_26 + output_offsets_27
        v1 = (v0 + output_offsets_28)
        tl.store(v1, embeddings_24, mask=block_mask_16)
    return
