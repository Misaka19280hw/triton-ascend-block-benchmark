# Extracted from TritonAscendTest/LigerKernel at 4f3092a0d783e9536a546b5271749484443fc0b5
# src/liger_kernel/ops/backends/_ascend/ops/layer_norm.py (definition line 18)
# Standalone F1 adapter with benchmark-specific imports and dependencies.

import triton
import triton.language as tl
@triton.jit
def _layer_norm_forward_kernel_npu(
    Y_ptr, Y_row_stride,
    X_ptr, X_row_stride,
    W_ptr, B_ptr,
    Mean_ptr, Mean_row_stride,
    RSTD_ptr, RSTD_row_stride,
    n_rows,
    n_cols,
    eps,
    BLOCK_TILE_A: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """NPU-optimized layer_norm forward kernel without col loops (SRAM persistent)."""
    pid = tl.program_id(0)
    row_start = pid * BLOCK_TILE_A

    # ===================== 修复点1：统一为一维张量 =====================
    offsets_r = tl.arange(0, BLOCK_R)       # 一维: [BLOCK_R]
    mask_r = offsets_r < n_cols             # 一维: [BLOCK_R]

    # 行索引 + 联合索引 (BLOCK_A, BLOCK_R) → 用于加载多行输入
    offsets_a = tl.arange(0, BLOCK_A)
    offsets_xy_base = offsets_a[:, None] * BLOCK_R + offsets_r[None, :]  # [BLOCK_A, BLOCK_R]

    # 权重加载：偏移和掩码 均为一维，形状完全匹配
    offsets_weight = offsets_r  # 直接用一维，删除 [None, :]
    W = tl.load(W_ptr + offsets_weight, mask=mask_r, other=0.0).to(tl.float32)
    B = tl.load(B_ptr + offsets_weight, mask=mask_r, other=0.0).to(tl.float32)

    n_cols_inv = 1.0 / n_cols

    # 遍历当前核心负责的行块
    for row_idx in range(0, BLOCK_TILE_A, BLOCK_A):
        current_global_row = row_start + row_idx
        X_row_ptr = X_ptr + current_global_row * X_row_stride
        Y_row_ptr = Y_ptr + current_global_row * Y_row_stride
        Mean_row_ptr = Mean_ptr + current_global_row * Mean_row_stride
        RSTD_row_ptr = RSTD_ptr + current_global_row * RSTD_row_stride

        # 行掩码计算
        local_row = row_idx + offsets_a
        global_row = row_start + local_row
        mask_a = (local_row < BLOCK_TILE_A) & (global_row < n_rows)
        mask_ar = mask_a[:, None] & mask_r[None, :]  # [BLOCK_A, BLOCK_R]

        # 加载输入
        X = tl.load(X_row_ptr + offsets_xy_base, mask=mask_ar, other=0.0).to(tl.float32)

        # 归一化计算
        mean = tl.sum(X, axis=1) * n_cols_inv
        X_centered = tl.where(mask_ar, X - mean[:, None], 0.0)
        var = tl.sum(X_centered * X_centered, axis=1) * n_cols_inv
        rstd = tl.math.rsqrt(var + eps)

        # 存储均值/标准差
        tl.store(Mean_row_ptr + offsets_a, mean, mask=mask_a)
        tl.store(RSTD_row_ptr + offsets_a, rstd, mask=mask_a)

        # 计算并存储输出
        Y = X_centered * rstd[:, None] * W + B
        tl.store(Y_row_ptr + offsets_xy_base, Y, mask=mask_ar)
