"""Reconstructed from merged.ttir for sg035_56_8_8.

Specialized to spec.json and physical grid (7, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 f717ac586c4bf3e824ca170920193e0390934b3cc1687d6dc6028aa937be54cf
"""
import triton
import triton.language as tl


@triton.jit
def l1_norm_kernel(
    input_ptr,
    output_ptr,
    batch_size,
    hidden_size: tl.constexpr,
    NUM_CORES: tl.constexpr,
):
    c8_i32 = tl.full((), 8, tl.int32)
    c56_i32 = tl.full((), 56, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    physical = tl.program_id(0)
    factor = tl.full((), 8, tl.int32)
    pid = physical * factor
    block_size = batch_size - c1_i32
    block_size_0 = block_size // c56_i32
    block_size_1 = block_size_0 + c1_i32
    row_begin = pid * block_size_1
    row_end = pid + c1_i32
    row_end_2 = row_end * block_size_1
    row_end_3 = tl.minimum(row_end_2, batch_size)
    lane = tl.arange(0, 8)
    stride = block_size_1 * c8_i32
    strideV = tl.broadcast_to(stride, (8,))
    rowStart = lane * strideV
    rowStartE = tl.expand_dims(rowStart, 1)
    rowStartB = tl.broadcast_to(rowStartE, (8, 8))
    idx = tl.arange(0, 8)
    idxE = tl.expand_dims(idx, 0)
    idxB = tl.broadcast_to(idxE, (8, 8))
    cols = rowStartB + idxB
    for row_idx in tl.range(row_begin, row_end_3, c1_i32):
        buffered_values = row_idx * c8_i32
        buffered_values_4 = (input_ptr + buffered_values)
        buffered_values_5 = tl.broadcast_to(buffered_values_4, (8, 8))
        buffered_values_6 = (buffered_values_5 + cols)
        buffered_values_7 = tl.load(buffered_values_6)
        buffered_values_8 = tl.reshape(buffered_values_7, (8, 8), can_reorder=True)
        buffered_values_9 = tl.sum(buffered_values_8, axis=1)
        sumE = tl.expand_dims(buffered_values_9, 1)
        buffered_values_10 = tl.broadcast_to(sumE, (8, 8))
        buffered_values_11 = buffered_values_7 / buffered_values_10
        v0 = (output_ptr + buffered_values)
        v1 = tl.broadcast_to(v0, (8, 8))
        v2 = (v1 + cols)
        tl.store(v2, buffered_values_11)
    return
