"""Reconstructed from merged.ttir for vl024.

Specialized to spec.json and physical grid (112, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 e7f57a9e9b1759bf010069436ebaf415a46217cce53e78a00547a104f29f052a
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['stride_x_row', 'stride_y_row', 'stride_z_row', 'M', 'N', 'eps'])
def _layer_norm_fwd_1pass_kernel_npu(
    X,
    Y,
    W,
    B,
    Z,
    Mean,
    Rstd,
    stride_x_row,
    stride_y_row,
    stride_z_row,
    M,
    N,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
):
    x = tl.full((1024, 8), 0.000000e+00, tl.bfloat16)
    cst = tl.full((8,), 0.000000e+00, tl.bfloat16)
    rstd = tl.full((1024,), 1.000000e+00, tl.float32)
    cst_0 = tl.full((1024, 8), 0.000000e+00, tl.float32)
    c64_i32 = tl.full((), 64, tl.int32)
    physical = tl.program_id(0)
    extent = tl.full((), 16, tl.int32)
    pid_m = physical * extent
    group = tl.program_id(1)
    Mean_1 = group * M
    Mean_2 = (Mean + Mean_1)
    Rstd_3 = (Rstd + Mean_1)
    W_4 = group * N
    W_5 = (W + W_4)
    B_6 = (B + W_4)
    rows = pid_m * c64_i32
    rows_7 = tl.arange(0, 1024)
    rows_8 = tl.broadcast_to(rows, (1024,))
    rows_9 = rows_8 + rows_7
    cols = tl.arange(0, 8)
    row_mask = tl.broadcast_to(M, (1024,))
    row_mask_10 = rows_9 < row_mask
    col_mask = tl.broadcast_to(N, (8,))
    col_mask_11 = cols < col_mask
    w = tl.broadcast_to(W_5, (8,))
    w_12 = (w + cols)
    w_13 = tl.load(w_12, mask=col_mask_11, other=cst)
    w_14 = w_13.to(tl.float32)
    b = tl.broadcast_to(B_6, (8,))
    b_15 = (b + cols)
    b_16 = tl.load(b_15, mask=col_mask_11, other=cst)
    b_17 = b_16.to(tl.float32)
    x_ptrs = tl.expand_dims(rows_9, 1)
    x_ptrs_18 = tl.broadcast_to(stride_x_row, (1024, 1))
    x_ptrs_19 = x_ptrs * x_ptrs_18
    x_ptrs_20 = tl.broadcast_to(X, (1024, 1))
    x_ptrs_21 = (x_ptrs_20 + x_ptrs_19)
    x_ptrs_22 = tl.expand_dims(cols, 0)
    x_ptrs_23 = tl.broadcast_to(x_ptrs_21, (1024, 8))
    x_ptrs_24 = tl.broadcast_to(x_ptrs_22, (1024, 8))
    x_ptrs_25 = (x_ptrs_23 + x_ptrs_24)
    x_ptrs_26 = tl.broadcast_to(W_4, (1024, 8))
    x_ptrs_27 = (x_ptrs_25 + x_ptrs_26)
    x_28 = tl.expand_dims(row_mask_10, 1)
    x_29 = tl.expand_dims(col_mask_11, 0)
    x_30 = tl.broadcast_to(x_28, (1024, 8))
    x_31 = tl.broadcast_to(x_29, (1024, 8))
    x_32 = x_30 & x_31
    x_33 = tl.load(x_ptrs_27, mask=x_32, other=x)
    x_34 = x_33.to(tl.float32)
    mean = tl.sum(x_34, axis=1)
    mean_35 = N.to(tl.float32)
    mean_36 = tl.broadcast_to(mean_35, (1024,))
    mean_37 = mean / mean_36
    xbar = tl.expand_dims(mean_37, 1)
    xbar_38 = tl.broadcast_to(xbar, (1024, 8))
    xbar_39 = x_34 - xbar_38
    xbar_40 = tl.where(x_31, xbar_39, cst_0)
    var = xbar_40 * xbar_40
    var_41 = tl.sum(var, axis=1)
    var_42 = var_41 / mean_36
    v0 = tl.broadcast_to(Mean_2, (1024,))
    v1 = (v0 + rows_9)
    tl.store(v1, mean_37, mask=row_mask_10)
    rstd_43 = tl.broadcast_to(eps, (1024,))
    rstd_44 = var_42 + rstd_43
    rstd_45 = tl.sqrt(rstd_44)
    rstd_46 = rstd / rstd_45
    v2 = tl.broadcast_to(Rstd_3, (1024,))
    v3 = (v2 + rows_9)
    tl.store(v3, rstd_46, mask=row_mask_10)
    x_hat = tl.expand_dims(rstd_46, 1)
    x_hat_47 = tl.broadcast_to(x_hat, (1024, 8))
    x_hat_48 = xbar_39 * x_hat_47
    y = tl.expand_dims(w_14, 0)
    y_49 = tl.broadcast_to(y, (1024, 8))
    y_50 = x_hat_48 * y_49
    y_51 = tl.expand_dims(b_17, 0)
    y_52 = tl.broadcast_to(y_51, (1024, 8))
    y_53 = y_50 + y_52
    y_ptrs = tl.broadcast_to(stride_y_row, (1024, 1))
    y_ptrs_54 = x_ptrs * y_ptrs
    y_ptrs_55 = tl.broadcast_to(Y, (1024, 1))
    y_ptrs_56 = (y_ptrs_55 + y_ptrs_54)
    y_ptrs_57 = tl.broadcast_to(y_ptrs_56, (1024, 8))
    y_ptrs_58 = (y_ptrs_57 + x_ptrs_24)
    y_ptrs_59 = (y_ptrs_58 + x_ptrs_26)
    v4 = y_53.to(tl.bfloat16)
    tl.store(y_ptrs_59, v4, mask=x_32)
    return
