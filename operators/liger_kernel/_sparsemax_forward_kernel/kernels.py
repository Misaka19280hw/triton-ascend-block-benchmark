# Extracted from TritonAscendTest/LigerKernel at 4f3092a0d783e9536a546b5271749484443fc0b5
# src/liger_kernel/ops/sparsemax.py (definition line 12)
# Standalone F1 adapter with benchmark-specific imports and dependencies.

import triton
import triton.language as tl
@triton.jit
def _sparsemax_forward_kernel(
    x_ptr,
    x_stride_row,
    sorted_x_ptr,
    sorted_x_stride_row,
    sorted_x_cumsum_ptr,
    sorted_x_cumsum_row,
    o_ptr,
    o_stride_row,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr,
):
    pid_row = tl.program_id(0)
    ptr_x_data_row = x_ptr + pid_row * x_stride_row
    ptr_sorted_x_data_row = sorted_x_ptr + pid_row * sorted_x_stride_row
    ptr_sorted_x_cumsum_row = sorted_x_cumsum_ptr + pid_row * sorted_x_cumsum_row
    ptr_output_row = o_ptr + pid_row * o_stride_row

    s = 0.
    k_int = 0.
    _offs = tl.arange(0, BLOCK_SIZE)
    for base_offs in range(0, n_cols, BLOCK_SIZE):
        offs = base_offs + _offs
        mask = offs < n_cols

        z_sorted_block = tl.load(
            ptr_sorted_x_data_row + offs,
            mask=mask,
            other=-float("inf"),
            cache_modifier=".ca",
        ).to(tl.float32)

        # z_valid = tl.where(mask, z_sorted_block, 0.0)
        # cssv = tl.cumsum(z_valid, 0)
        cssv = tl.load(
            ptr_sorted_x_cumsum_row + offs,
            mask=mask,
            other=0.,
            cache_modifier=".ca",
        ).to(tl.float32)
        r = (offs + 1).to(tl.float32)
        safe_r = tl.where(mask, r, 1.0)
        t_vec = (cssv - 1.0) / safe_r
        support = (z_sorted_block > t_vec) & mask
        k_int += tl.sum(support.to(tl.int32), 0)
        s += tl.sum(tl.where(support, z_sorted_block, 0.0), 0)

    k_clamped_int = tl.maximum(k_int, 1)
    k = k_clamped_int.to(tl.float32)
    tau = (s - 1.0) / k

    for base_offs in range(0, n_cols, BLOCK_SIZE):
        offs = base_offs + _offs
        mask = offs < n_cols
        x_block = tl.load(
            ptr_x_data_row + offs,
            mask=mask,
            other=0.0,
            cache_modifier=".ca",
        ).to(tl.float32)

        y = tl.maximum(x_block - tau, 0.0)

        tl.store(
            ptr_output_row + offs,
            y.to(ptr_output_row.dtype.element_ty),
            mask=mask,
            cache_modifier=".cs",
        )
