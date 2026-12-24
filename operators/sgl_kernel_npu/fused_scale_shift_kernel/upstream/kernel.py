# Extracted from TritonAscendTest/sgl-kernel-npu at 9b71a11897bc29322a1effd87c5d97eeac1eaa38
# python/sgl_kernel_npu/sgl_kernel_npu/norm/scale_shift.py (definition line 19)
# Source excerpt only. Imports and enclosing module are omitted.

@triton.autotune(
    configs=[
        triton.Config(
            {"block_l": 128, "block_c": 128},
        ),
        triton.Config(
            {"block_l": 112, "block_c": 128},
        ),
    ],
    key=["num_tokens", "hidden_size"],
)
@triton.jit
def fused_scale_shift_kernel(
    x_ptr,
    scale_ptr,
    shift_ptr,
    output_ptr,
    num_tokens,
    hidden_size,
    scale_numel: tl.constexpr,
    shift_numel: tl.constexpr,
    block_l: tl.constexpr,
    block_c: tl.constexpr,
    kernel_num: tl.constexpr,
):
    pid = tl.program_id(0)
    row_tasks = tl.cdiv(num_tokens, block_l)
    col_tasks = tl.cdiv(hidden_size, block_c)
    total_tasks = row_tasks * col_tasks

    for task_id in range(pid, total_tasks, kernel_num):
        row_pid = task_id // col_tasks
        col_pid = task_id % col_tasks

        token_offsets = row_pid * block_l + tl.arange(0, block_l)
        dim_offsets = col_pid * block_c + tl.arange(0, block_c)

        mask = (token_offsets[:, None] < num_tokens) & (
            dim_offsets[None, :] < hidden_size
        )
        offset = token_offsets[:, None] * hidden_size + dim_offsets[None, :]

        x = tl.load(x_ptr + offset, mask=mask, other=0.0)

        if scale_numel == 1:
            scale = tl.load(scale_ptr)
        else:
            scale_offsets = dim_offsets[None, :]
            scale_mask = dim_offsets[None, :] < hidden_size
            scale = tl.load(scale_ptr + scale_offsets, mask=scale_mask, other=0.0)

        if shift_numel == 1:
            shift = tl.load(shift_ptr)
        else:
            shift_offsets = dim_offsets[None, :]
            shift_mask = dim_offsets[None, :] < hidden_size
            shift = tl.load(shift_ptr + shift_offsets, mask=shift_mask, other=0.0).to(
                tl.float32
            )

        output = x * (1.0 + scale) + shift

        tl.store(output_ptr + offset, output.to(output_ptr.dtype.element_ty), mask=mask)
