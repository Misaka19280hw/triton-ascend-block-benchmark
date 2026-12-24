"""Reconstructed from merged.ttir for DyT_1024_beta1.

Specialized to spec.json and physical grid (1, 1024, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 a6246daa3ee3f1ef910d21ed618a4a5dd660c10f24a809d61147840d1d63ecc9
"""
import triton
import triton.language as tl

import triton.language.extra.cann.libdevice as _ttir_libdevice


@triton.jit
def _dyt_fwd_kernel(
    X,
    Y,
    Alpha,
    Gamma,
    Beta,
    HAVE_BETA: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    x = tl.full((4, 1024), 0.000000e+00, tl.bfloat16)
    mask = tl.full((1024,), 1024, tl.int64)
    cst = tl.full((1024,), 0.000000e+00, tl.float32)
    c1024_i64 = tl.full((), 1024, tl.int64)
    col = tl.program_id(0)
    col_0 = col.to(tl.int64)
    col_1 = col_0 * c1024_i64
    col_2 = tl.arange(0, 1024)
    col_3 = col_2.to(tl.int64)
    col_4 = tl.broadcast_to(col_1, (1024,))
    col_5 = col_4 + col_3
    mask_6 = col_5 < mask
    tile = tl.program_id(1)
    rows = tl.full((), 4, tl.int32)
    row_id = tile * rows
    offset = tl.arange(0, 4)
    row64 = offset.to(tl.int64)
    stride = tl.full((4,), 1024, tl.int64)
    rowoffset = row64 * stride
    rowaxis = tl.expand_dims(rowoffset, 1)
    rowmat = tl.broadcast_to(rowaxis, (4, 1024))
    colaxis = tl.expand_dims(col_5, 0)
    colmat = tl.broadcast_to(colaxis, (4, 1024))
    address = rowmat + colmat
    pred = tl.expand_dims(mask_6, 0)
    bounds = tl.broadcast_to(pred, (4, 1024))
    row_id_7 = row_id.to(tl.int64)
    X_8 = row_id_7 * c1024_i64
    X_9 = (X + X_8)
    Y_10 = (Y + X_8)
    alpha = tl.load(Alpha)
    gamma = tl.broadcast_to(Gamma, (1024,))
    gamma_11 = (gamma + col_5)
    gamma_12_row = tl.load(gamma_11, mask=mask_6, other=cst)
    gamma_12_axis = tl.expand_dims(gamma_12_row, 0)
    gamma_12 = tl.broadcast_to(gamma_12_axis, (4, 1024))
    x_13 = tl.broadcast_to(X_9, (4, 1024))
    x_14 = (x_13 + address)
    x_15 = tl.load(x_14, mask=bounds, other=x)
    x_16 = x_15.to(tl.float32)
    tanh_x = tl.broadcast_to(alpha, (4, 1024))
    tanh_x_17 = tanh_x * x_16
    tanh_x_18 = _ttir_libdevice.fast_tanhf(tanh_x_17)
    y = tanh_x_18 * gamma_12
    beta = tl.broadcast_to(Beta, (1024,))
    beta_19 = (beta + col_5)
    beta_20_row = tl.load(beta_19, mask=mask_6, other=cst)
    beta_20_axis = tl.expand_dims(beta_20_row, 0)
    beta_20 = tl.broadcast_to(beta_20_axis, (4, 1024))
    y_21 = y + beta_20
    v0 = tl.broadcast_to(Y_10, (4, 1024))
    v1 = (v0 + address)
    v2 = y_21.to(tl.bfloat16)
    tl.store(v1, v2, mask=bounds)
    return
