# Extracted from TritonAscendTest/sgl-kernel-npu at 9b71a11897bc29322a1effd87c5d97eeac1eaa38
# python/sgl_kernel_npu/sgl_kernel_npu/moe/mul_add.py (definition line 8)
# Standalone F1 adapter with benchmark-specific imports and dependencies.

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
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_SIZE)
    valid_mask = cols < hidden_size
    input_offsets = row_start * hidden_size + cols
    for row_idx in tl.range(row_start, batch_size, row_step):
        routed_values = tl.load(input1_ptr + input_offsets, mask=valid_mask, other=0.0)
        shared_values = tl.load(input2_ptr + input_offsets, mask=valid_mask, other=0.0)
        buffered_values = routed_values * factor + shared_values
        tl.store(
            output_ptr + row_idx * hidden_size + cols,
            buffered_values,
            mask=valid_mask,
        )

        input_offsets += row_step * hidden_size
