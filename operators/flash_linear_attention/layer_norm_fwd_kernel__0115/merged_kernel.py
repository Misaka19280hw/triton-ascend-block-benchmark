"""Reconstructed from merged.ttir for fl006.

Specialized to spec.json and physical grid (256, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 1f39c4753fe3d9312e6c9dfb7cc53c2f302a2bce64702b836e535f77c565881e
"""
import triton
import triton.language as tl


@triton.jit
def layer_norm_fwd_kernel(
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
    y = tl.full((1024,), 1.000000e+00, tl.float32)
    cst = tl.full((1024,), 0.000000e+00, tl.float16)
    rstd = tl.full((), 1.000000e+00, tl.float32)
    cst_0 = tl.full((1024,), 0.000000e+00, tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 4, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 4)
    lpInitial = tl.broadcast_to(lpBase, (4,))
    row = lpInitial + lpOffsets
    group = tl.program_id(1)
    lp1 = tl.broadcast_to(stride_x_row, (4,))
    X_1 = row * lp1
    X_2 = group * N
    lp2 = tl.broadcast_to(X_2, (4,))
    X_3 = X_1 + lp2
    lp3 = tl.broadcast_to(X, (4,))
    X_4 = (lp3 + X_3)
    lp4 = tl.broadcast_to(stride_y_row, (4,))
    Y_5 = row * lp4
    lp5 = tl.broadcast_to(X_2, (4,))
    Y_6 = Y_5 + lp5
    lp6 = tl.broadcast_to(Y, (4,))
    Y_7 = (lp6 + Y_6)
    lp7 = tl.broadcast_to(stride_z_row, (4,))
    Z_8 = row * lp7
    lp8 = tl.broadcast_to(X_2, (4,))
    Z_9 = Z_8 + lp8
    lp9 = tl.broadcast_to(Z, (4,))
    Z_10 = (lp9 + Z_9)
    Mean_11 = group * M
    Mean_12 = (Mean + Mean_11)
    Rstd_13 = (Rstd + Mean_11)
    W_14 = (W + X_2)
    B_15 = (B + X_2)
    cols = tl.arange(0, 1024)
    x = tl.broadcast_to(N, (1024,))
    x_16 = cols < x
    lp10 = tl.expand_dims(X_4, 1)
    x_17 = tl.broadcast_to(lp10, (4, 1024))
    lp12 = tl.expand_dims(cols, 0)
    lp11 = tl.broadcast_to(lp12, (4, 1024))
    x_18 = (x_17 + lp11)
    lp14 = tl.expand_dims(x_16, 0)
    lp13 = tl.broadcast_to(lp14, (4, 1024))
    lp16 = tl.expand_dims(cst, 0)
    lp15 = tl.broadcast_to(lp16, (4, 1024))
    x_19 = tl.load(x_18, mask=lp13, other=lp15)
    x_20 = x_19.to(tl.float32)
    mean = tl.sum(x_20, axis=1)
    mean_21 = N.to(tl.float32)
    lp17 = tl.broadcast_to(mean_21, (4,))
    mean_22 = mean / lp17
    lp18 = tl.broadcast_to(Mean_12, (4,))
    v0 = (lp18 + row)
    tl.store(v0, mean_22)
    lp19 = tl.expand_dims(mean_22, 1)
    xbar = tl.broadcast_to(lp19, (4, 1024))
    xbar_23 = x_20 - xbar
    lp21 = tl.expand_dims(x_16, 0)
    lp20 = tl.broadcast_to(lp21, (4, 1024))
    lp23 = tl.expand_dims(cst_0, 0)
    lp22 = tl.broadcast_to(lp23, (4, 1024))
    xbar_24 = tl.where(lp20, xbar_23, lp22)
    var = xbar_24 * xbar_24
    var_25 = tl.sum(var, axis=1)
    lp24 = tl.broadcast_to(mean_21, (4,))
    var_26 = var_25 / lp24
    lp25 = tl.broadcast_to(eps, (4,))
    rstd_27 = var_26 + lp25
    rstd_28 = tl.sqrt(rstd_27)
    lp26 = tl.broadcast_to(rstd, (4,))
    rstd_29 = lp26 / rstd_28
    lp27 = tl.broadcast_to(Rstd_13, (4,))
    v1 = (lp27 + row)
    tl.store(v1, rstd_29)
    w = tl.broadcast_to(W_14, (1024,))
    w_30 = (w + cols)
    w_31 = tl.load(w_30, mask=x_16, other=cst_0)
    b = tl.broadcast_to(B_15, (1024,))
    b_32 = (b + cols)
    b_33 = tl.load(b_32, mask=x_16, other=cst_0)
    lp28 = tl.expand_dims(rstd_29, 1)
    x_hat = tl.broadcast_to(lp28, (4, 1024))
    x_hat_34 = xbar_23 * x_hat
    lp30 = tl.expand_dims(w_31, 0)
    lp29 = tl.broadcast_to(lp30, (4, 1024))
    y_35 = x_hat_34 * lp29
    lp32 = tl.expand_dims(b_33, 0)
    lp31 = tl.broadcast_to(lp32, (4, 1024))
    y_36 = y_35 + lp31
    lp33 = tl.expand_dims(Z_10, 1)
    z = tl.broadcast_to(lp33, (4, 1024))
    lp35 = tl.expand_dims(cols, 0)
    lp34 = tl.broadcast_to(lp35, (4, 1024))
    z_37 = (z + lp34)
    lp37 = tl.expand_dims(x_16, 0)
    lp36 = tl.broadcast_to(lp37, (4, 1024))
    lp39 = tl.expand_dims(cst, 0)
    lp38 = tl.broadcast_to(lp39, (4, 1024))
    z_38 = tl.load(z_37, mask=lp36, other=lp38)
    z_39 = z_38.to(tl.float32)
    lp41 = tl.expand_dims(cst_0, 0)
    lp40 = tl.broadcast_to(lp41, (4, 1024))
    y_40 = lp40 - z_39
    y_41 = tl.exp(y_40)
    lp43 = tl.expand_dims(y, 0)
    lp42 = tl.broadcast_to(lp43, (4, 1024))
    y_42 = y_41 + lp42
    lp45 = tl.expand_dims(y, 0)
    lp44 = tl.broadcast_to(lp45, (4, 1024))
    y_43 = lp44 / y_42
    y_44 = z_39 * y_43
    y_45 = y_36 * y_44
    lp46 = tl.expand_dims(Y_7, 1)
    v2 = tl.broadcast_to(lp46, (4, 1024))
    lp48 = tl.expand_dims(cols, 0)
    lp47 = tl.broadcast_to(lp48, (4, 1024))
    v3 = (v2 + lp47)
    v4 = y_45.to(tl.float16)
    lp50 = tl.expand_dims(x_16, 0)
    lp49 = tl.broadcast_to(lp50, (4, 1024))
    tl.store(v3, v4, mask=lp49)
    return
