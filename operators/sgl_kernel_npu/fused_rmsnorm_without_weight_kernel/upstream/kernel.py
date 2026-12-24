# Extracted from TritonAscendTest/sgl-kernel-npu at 9b71a11897bc29322a1effd87c5d97eeac1eaa38
# python/sgl_kernel_npu/sgl_kernel_npu/norm/rmsnorm_without_weight.py (definition line 31)
# Source excerpt only. Imports and enclosing module are omitted.

@triton.autotune(
    configs=[
        triton.Config(
            {"block_l": 64},
        ),
        triton.Config(
            {"block_l": 32},
        ),
        triton.Config(
            {"block_l": 16},
        ),
        triton.Config(
            {"block_l": 8},
        ),
        triton.Config(
            {"block_l": 4},
        ),
        triton.Config(
            {"block_l": 2},
        ),
    ],
    key=["num_tokens"],
)
@triton.jit
def fused_rmsnorm_without_weight_kernel(
    x_ptr,
    eps,
    output_ptr,
    num_tokens,
    hidden_size: tl.constexpr,
    block_l: tl.constexpr,
    kernel_num: tl.constexpr,
):
    pid = tl.program_id(0)
    total_tasks = tl.cdiv(num_tokens, block_l)

    for task_id in range(pid, total_tasks, kernel_num):
        token_offsets = task_id * block_l + tl.arange(0, block_l)
        dim_offsets = tl.arange(0, hidden_size)

        offsets = token_offsets[:, None] * hidden_size + dim_offsets[None, :]
        mask_token = token_offsets[:, None] < num_tokens
        mask_dim = dim_offsets[None, :] < hidden_size
        mask = mask_token & mask_dim

        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        x_sq = x * x
        var = tl.sum(x_sq, axis=1) * (1 / hidden_size)
        rstd = tl.math.rsqrt(var + eps)

        y = x * rstd[:, None]
        tl.store(output_ptr + offsets, y, mask=mask)
