# Extracted from TritonAscendTest/vllm-ascend at 30d4b84c7da4c27d6a1b3c257896c12de8f8280b
# vllm_ascend/ops/triton/muls_add.py (definition line 8)
# Source excerpt only. Imports and enclosing module are omitted.

@triton.jit
def muls_add_kernel(
    x_ptr,  # *Pointer* to first input vector.
    y_ptr,  # *Pointer* to second input vector.
    output_ptr,  # *Pointer* to output vector.
    scale,  # Scale factor.
    n_elements,  # Size of the vector.
    n_blocks,  # Total number of blocks.
    BLOCK_SIZE: tl.constexpr,  # Number of elements each program should process.
):
    pid = tl.program_id(axis=0)
    num_programs = tl.num_programs(axis=0)
    for block_id in range(pid, n_blocks, num_programs):
        block_start = block_id * BLOCK_SIZE
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        output = x * scale + y
        tl.store(output_ptr + offsets, output, mask=mask)
