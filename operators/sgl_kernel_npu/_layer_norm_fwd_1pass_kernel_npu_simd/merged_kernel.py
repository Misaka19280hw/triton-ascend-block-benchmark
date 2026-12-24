"""Reconstructed from merged.ttir for sg016.

Specialized to spec.json and physical grid (14, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 45ef5db482944f070bae03a254fdf19e4567d4c9bf574eea3fc548711758a8f3
"""
import triton
import triton.language as tl


@triton.jit
def _layer_norm_fwd_1pass_kernel_npu_simd(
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
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
):
    cst = tl.full((4, 256), 1.000000e+00, tl.float32)
    cst_0 = tl.full((4, 256), 0.000000e+00, tl.bfloat16)
    cst_1 = tl.full((), 1.000000e+00, tl.float32)
    cst_2 = tl.full((4, 256), 0.000000e+00, tl.float32)
    mPid = tl.program_id(0)
    mFactor = tl.full((), 4, tl.int32)
    core = mPid * mFactor
    group = tl.program_id(1)
    Mean_3 = group * M
    Mean_4 = (Mean + Mean_3)
    Rstd_5 = (Rstd + Mean_3)
    W_6 = group * N
    W_7 = (W + W_6)
    B_8 = (B + W_6)
    mCount = tl.num_programs(0)
    v0 = mCount * mFactor
    mC = tl.arange(0, 256)
    mC1 = tl.expand_dims(mC, 0)
    cols = tl.broadcast_to(mC1, (4, 256))
    mLanes = tl.arange(0, 4)
    mWidth_x_row = tl.broadcast_to(stride_x_row, (4,))
    mBase_x_row = mLanes * mWidth_x_row
    mBase_x_row1 = tl.expand_dims(mBase_x_row, 1)
    mBase_x_row2 = tl.broadcast_to(mBase_x_row1, (4, 256))
    mCols_x_row = mBase_x_row2 + cols
    mWidth_y_row = tl.broadcast_to(stride_y_row, (4,))
    mBase_y_row = mLanes * mWidth_y_row
    mBase_y_row1 = tl.expand_dims(mBase_y_row, 1)
    mBase_y_row2 = tl.broadcast_to(mBase_y_row1, (4, 256))
    mCols_y_row = mBase_y_row2 + cols
    mWidth_z_row = tl.broadcast_to(stride_z_row, (4,))
    mBase_z_row = mLanes * mWidth_z_row
    mBase_z_row1 = tl.expand_dims(mBase_z_row, 1)
    mBase_z_row2 = tl.broadcast_to(mBase_z_row1, (4, 256))
    mCols_z_row = mBase_z_row2 + cols
    x = tl.broadcast_to(N, (4, 256))
    x_9 = cols < x
    mean = N.to(tl.float32)
    w = tl.broadcast_to(W_7, (4, 256))
    w_10 = (w + cols)
    b = tl.broadcast_to(B_8, (4, 256))
    b_11 = (b + cols)
    mmean = tl.broadcast_to(mean, (4,))
    meps = tl.broadcast_to(eps, (4,))
    mcst_1 = tl.broadcast_to(cst_1, (4,))
    for row in tl.range(core, M, v0):
        mRow0 = tl.broadcast_to(row, (4,))
        mRow = mRow0 + mLanes
        start_x = row * stride_x_row
        start_x_12 = (X + start_x)
        start_x_13 = (start_x_12 + W_6)
        start_y = row * stride_y_row
        start_y_14 = (Y + start_y)
        start_y_15 = (start_y_14 + W_6)
        start_z = row * stride_z_row
        start_z_16 = (Z + start_z)
        start_z_17 = (start_z_16 + W_6)
        x_18 = tl.broadcast_to(start_x_13, (4, 256))
        x_19 = (x_18 + mCols_x_row)
        x_20 = tl.load(x_19, mask=x_9, other=cst_0)
        x_21 = x_20.to(tl.float32)
        mean_22 = tl.sum(x_21, axis=1)
        mean_23 = mean_22 / mmean
        mPtr1 = tl.broadcast_to(Mean_4, (4,))
        v1 = (mPtr1 + mRow)
        tl.store(v1, mean_23)
        mxbar_tmp = tl.expand_dims(mean_23, 1)
        xbar = tl.broadcast_to(mxbar_tmp, (4, 256))
        xbar_24 = x_21 - xbar
        xbar_25 = tl.where(x_9, xbar_24, cst_2)
        var = xbar_25 * xbar_25
        var_26 = tl.sum(var, axis=1)
        var_27 = var_26 / mmean
        rstd = var_27 + meps
        rstd_28 = tl.sqrt(rstd)
        rstd_29 = mcst_1 / rstd_28
        mPtr2 = tl.broadcast_to(Rstd_5, (4,))
        v2 = (mPtr2 + mRow)
        tl.store(v2, rstd_29)
        w_30 = tl.load(w_10, mask=x_9, other=cst_0)
        w_31 = w_30.to(tl.float32)
        b_32 = tl.load(b_11, mask=x_9, other=cst_0)
        b_33 = b_32.to(tl.float32)
        mx_hat_tmp = tl.expand_dims(rstd_29, 1)
        x_hat = tl.broadcast_to(mx_hat_tmp, (4, 256))
        x_hat_34 = xbar_24 * x_hat
        y = x_hat_34 * w_31
        y_35 = y + b_33
        z = tl.broadcast_to(start_z_17, (4, 256))
        z_36 = (z + mCols_z_row)
        z_37 = tl.load(z_36, mask=x_9, other=cst_0)
        z_38 = z_37.to(tl.float32)
        y_39 = cst_2 - z_38
        y_40 = tl.exp(y_39)
        y_41 = y_40 + cst
        y_42 = cst / y_41
        y_43 = z_38 * y_42
        y_44 = y_35 * y_43
        v3 = tl.broadcast_to(start_y_15, (4, 256))
        v4 = (v3 + mCols_y_row)
        v5 = y_44.to(tl.bfloat16)
        tl.store(v4, v5, mask=x_9)
    return
