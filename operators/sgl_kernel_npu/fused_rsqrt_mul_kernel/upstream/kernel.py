# Extracted from TritonAscendTest/sgl-kernel-npu at 9b71a11897bc29322a1effd87c5d97eeac1eaa38
# python/sgl_kernel_npu/sgl_kernel_npu/norm/rmsnorm_split.py (definition line 34)
# Source excerpt only. Imports and enclosing module are omitted.

@triton.autotune(
    configs=[
        triton.Config(
            {"block_l": 256, "block_c": 256},
        ),
        triton.Config(
            {"block_l": 128, "block_c": 256},
        ),
        triton.Config(
            {"block_l": 128, "block_c": 128},
        ),
        triton.Config(
            {"block_l": 64, "block_c": 128},
        ),
        triton.Config(
            {"block_l": 64, "block_c": 64},
        ),
        triton.Config(
            {"block_l": 64, "block_c": 32},
        ),
        triton.Config(
            {"block_l": 32, "block_c": 32},
        ),
    ],
    key=["num_tokens", "hidden_size"],
)
@triton.jit
def fused_rsqrt_mul_kernel(
    x_ptr,
    variance_ptr,
    weight_ptr,
    eps,
    output_ptr,
    num_tokens,
    hidden_size,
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
        offset = token_offsets[:, None] * hidden_size + dim_offsets[None, :]

        mask_token = token_offsets < num_tokens
        mask_dim = dim_offsets < hidden_size
        mask = mask_token[:, None] & mask_dim[None, :]

        x = tl.load(x_ptr + offset, mask=mask, other=0.0)
        variance = tl.load(
            variance_ptr + token_offsets[:, None], mask=mask_token[:, None], other=0.0
        )
        weight = tl.load(weight_ptr + dim_offsets, mask=mask_dim, other=0.0)

        rsqrt = tl.math.rsqrt(variance + eps)
        output = x * rsqrt * weight
        tl.store(output_ptr + offset, output, mask=mask)
