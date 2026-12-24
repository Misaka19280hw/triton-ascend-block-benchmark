"""Reconstructed from merged.ttir for sg029.

Specialized to spec.json and physical grid (7, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 48812dfa101864862946bd777c258076fb28837dac808dc621db52521c986d25
"""
import triton
import triton.language as tl


@triton.jit
def mul_add_kernel(
    input1_ptr,
    input2_ptr,
    output_ptr,
    factor: tl.constexpr,
    batch_size: tl.constexpr,
    hidden_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    cst = tl.full((32,), 0.000000e+00, tl.bfloat16)
    c56_i32 = tl.full((), 56, tl.int32)
    cst_0 = tl.full((32,), 5.000000e-01, tl.bfloat16)
    valid_mask = tl.full((32,), 32, tl.int32)
    c32_i32 = tl.full((), 32, tl.int32)
    physical = tl.program_id(0)
    ngroups = tl.num_programs(0)
    factor_ = tl.full((), 8, tl.int32)
    row_start = physical * factor_
    row_step = ngroups * factor_
    cols = tl.arange(0, 32)
    valid_mask_1 = cols < valid_mask
    lanes = tl.arange(0, 8)
    width = tl.broadcast_to(c32_i32, (8,))
    delta = lanes * width
    perRow = tl.expand_dims(delta, 1)
    offsetRows = tl.broadcast_to(perRow, (8, 32))
    colVec1 = tl.expand_dims(cols, 0)
    colVec = tl.broadcast_to(colVec1, (8, 32))
    valid1 = tl.expand_dims(valid_mask_1, 0)
    valid = tl.broadcast_to(valid1, (8, 32))
    scalarFactor1 = tl.expand_dims(cst_0, 0)
    scalarFactor = tl.broadcast_to(scalarFactor1, (8, 32))
    zeroVec1 = tl.expand_dims(cst, 0)
    zeroVec = tl.broadcast_to(zeroVec1, (8, 32))
    laneCols = offsetRows + colVec
    input_offsets = row_start * c32_i32
    input_offsets_2 = tl.broadcast_to(input_offsets, (8, 32))
    input_offsets_3 = input_offsets_2 + laneCols
    routed_values = tl.broadcast_to(input1_ptr, (8, 32))
    shared_values = tl.broadcast_to(input2_ptr, (8, 32))
    input_offsets_4 = row_step * c32_i32
    input_offsets_5 = tl.broadcast_to(input_offsets_4, (8, 32))
    input_offsets_7 = input_offsets_3
    for row_idx in tl.range(row_start, c56_i32, row_step):
        routed_values_8 = (routed_values + input_offsets_7)
        routed_values_9 = tl.load(routed_values_8, mask=valid, other=zeroVec)
        shared_values_10 = (shared_values + input_offsets_7)
        shared_values_11 = tl.load(shared_values_10, mask=valid, other=zeroVec)
        buffered_values = routed_values_9 * scalarFactor
        buffered_values_12 = buffered_values + shared_values_11
        v0 = row_idx * c32_i32
        v1 = (output_ptr + v0)
        v2 = tl.broadcast_to(v1, (8, 32))
        v3 = (v2 + laneCols)
        tl.store(v3, buffered_values_12, mask=valid)
        input_offsets_13 = input_offsets_7 + input_offsets_5
        input_offsets_7 = input_offsets_13
    input_offsets_6 = input_offsets_7
    return
