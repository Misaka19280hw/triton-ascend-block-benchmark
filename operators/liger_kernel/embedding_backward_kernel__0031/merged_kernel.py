"""Reconstructed from merged.ttir for lk031_0.

Specialized to spec.json and physical grid (128, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 26828db18e379289d4380ddbf429f0f21e68f24ac878fe81da27b15650a6d273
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
):
    indices = tl.full((64,), 0, tl.int64)
    grad_weight_offsets = tl.full((64, 1), 4, tl.int64)
    grad_output = tl.full((64, 4), 0.000000e+00, tl.float32)
    grad_output_0 = tl.full((64, 1), 4, tl.int32)
    mask_n = tl.full((4,), 4, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    span = tl.full((), 64, tl.int32)
    lanes = tl.arange(0, 64)
    start_m = pid_m * span
    start_n = pid_n * c4_i32
    offsets_m = tl.arange(0, 4)
    offsets_m_1 = tl.broadcast_to(start_m, (64,))
    offsets_m_2 = offsets_m_1 + lanes
    mask_m = tl.broadcast_to(n_elements, (64,))
    mask_m_3 = offsets_m_2 < mask_m
    indices_4 = tl.broadcast_to(indices_ptr, (64,))
    indices_5 = (indices_4 + offsets_m_2)
    indices_6 = tl.load(indices_5, mask=mask_m_3, other=indices)
    offsets_n = tl.broadcast_to(start_n, (4,))
    offsets_n_7 = offsets_n + offsets_m
    mask_n_8 = offsets_n_7 < mask_n
    grad_output_9 = tl.expand_dims(mask_m_3, 1)
    grad_output_10 = tl.expand_dims(mask_n_8, 0)
    grad_output_11 = tl.broadcast_to(grad_output_9, (64, 4))
    grad_output_12 = tl.broadcast_to(grad_output_10, (64, 4))
    grad_output_13 = grad_output_11 & grad_output_12
    grad_output_14 = tl.expand_dims(offsets_m_2, 1)
    grad_output_15 = grad_output_14 * grad_output_0
    grad_output_16 = tl.broadcast_to(grad_output_ptr, (64, 1))
    grad_output_17 = (grad_output_16 + grad_output_15)
    grad_output_18 = tl.expand_dims(offsets_n_7, 0)
    grad_output_19 = tl.broadcast_to(grad_output_17, (64, 4))
    grad_output_20 = tl.broadcast_to(grad_output_18, (64, 4))
    grad_output_21 = (grad_output_19 + grad_output_20)
    grad_output_22 = tl.load(grad_output_21, mask=grad_output_13, other=grad_output)
    grad_weight_offsets_23 = tl.expand_dims(indices_6, 1)
    grad_weight_offsets_24 = grad_weight_offsets_23 * grad_weight_offsets
    grad_weight_offsets_25 = grad_output_18.to(tl.int64)
    grad_weight_offsets_26 = tl.broadcast_to(grad_weight_offsets_24, (64, 4))
    grad_weight_offsets_27 = tl.broadcast_to(grad_weight_offsets_25, (64, 4))
    grad_weight_offsets_28 = grad_weight_offsets_26 + grad_weight_offsets_27
    v0 = tl.broadcast_to(grad_weight_ptr, (64, 4))
    v1 = (v0 + grad_weight_offsets_28)
    v2 = tl.atomic_add(v1, grad_output_22, mask=grad_output_13, sem="acq_rel", scope="gpu")
    return
