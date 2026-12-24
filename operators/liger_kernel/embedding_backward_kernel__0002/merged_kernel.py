"""Reconstructed from merged.ttir for lk002_4.

Specialized to spec.json and physical grid (7, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 92f71e5cc4879aad84d56371e015e7cc080d0e7abd66e9253085ef2a6fb9aec6
"""
import triton
import triton.language as tl


@triton.jit
def embedding_backward_kernel(
    grad_output_ptr,
    grad_weight_ptr,
    indices_ptr,
    n_elements,
    embedding_dim: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    c28672_i32 = tl.full((), 28672, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c224_i32 = tl.full((), 224, tl.int32)
    cst = tl.full((1,), 0, tl.int64)
    cst_0 = tl.full((1, 1), 28672, tl.int64)
    cst_1 = tl.full((1, 1024), 0.000000e+00, tl.float32)
    cst_2 = tl.full((1024,), 28672, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    pack = tl.full((), 8, tl.int32)
    physical = tl.program_id(0)
    pid = physical * pack
    physicalCount = tl.num_programs(0)
    num_progs = physicalCount * pack
    offsets_n = tl.arange(0, 1024)
    grad_output = tl.broadcast_to(grad_output_ptr, (1, 1024))
    v0 = tl.broadcast_to(grad_weight_ptr, (1, 1024))
    for block_idx in tl.range(pid, c224_i32, num_progs, num_stages=3):
        block_m = block_idx // c224_i32
        block_n = block_idx % c224_i32
        start_n = block_n * c128_i32
        mask_m = block_m < c1_i32
        mask_m_3 = tl.broadcast_to(mask_m, (1,))
        indices = (indices_ptr + block_m)
        indices_4 = tl.broadcast_to(indices, (1,))
        indices_5 = tl.load(indices_4, mask=mask_m_3, other=cst)
        offsets_n_6 = tl.broadcast_to(start_n, (1024,))
        offsets_n_7 = offsets_n_6 + offsets_n
        mask_n = offsets_n_7 < cst_2
        block_mask = tl.expand_dims(mask_n, 0)
        block_mask_8 = tl.broadcast_to(mask_m, (1, 1024))
        block_mask_9 = block_mask_8 & block_mask
        grad_output_offsets = block_m * c28672_i32
        grad_output_offsets_10 = tl.expand_dims(offsets_n_7, 0)
        grad_output_offsets_11 = tl.broadcast_to(grad_output_offsets, (1, 1024))
        grad_output_offsets_12 = grad_output_offsets_11 + grad_output_offsets_10
        grad_output_13 = (grad_output + grad_output_offsets_12)
        grad_output_14 = tl.load(grad_output_13, mask=block_mask_9, other=cst_1)
        grad_weight_offsets = tl.expand_dims(indices_5, 1)
        grad_weight_offsets_15 = grad_weight_offsets * cst_0
        grad_weight_offsets_16 = grad_output_offsets_10.to(tl.int64)
        grad_weight_offsets_17 = tl.broadcast_to(grad_weight_offsets_15, (1, 1024))
        grad_weight_offsets_18 = grad_weight_offsets_17 + grad_weight_offsets_16
        v1 = (v0 + grad_weight_offsets_18)
        v2 = tl.atomic_add(v1, grad_output_14, mask=block_mask_9, sem="acq_rel", scope="gpu")
    return
