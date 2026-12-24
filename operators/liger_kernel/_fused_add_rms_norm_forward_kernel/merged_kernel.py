"""Reconstructed from merged.ttir for lk033.

Specialized to spec.json and physical grid (128, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 321fa591538559dd0bb204bcf568d2c10b4c1e95f3d33bd29a0d06daac01b877
"""
import triton
import triton.language as tl


@triton.jit
def _fused_add_rms_norm_forward_kernel(
    Y_ptr,
    Y_row_stride,
    S_ptr,
    S_row_stride,
    X_ptr,
    X_row_stride,
    R_ptr,
    R_row_stride,
    W_ptr,
    W_row_stride,
    RSTD_ptr,
    RSTD_row_stride,
    n_cols,
    eps,
    offset,
    casting_mode: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    cst = tl.full((1024,), 0.000000e+00, tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 4, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 4)
    lpInitial = tl.broadcast_to(lpBase, (4,))
    row_idx = lpInitial + lpOffsets
    row_idx_0 = row_idx.to(tl.int64)
    col_offsets = tl.arange(0, 1024)
    mask = tl.broadcast_to(n_cols, (1024,))
    mask_1 = col_offsets < mask
    Y_ptr_2 = Y_row_stride.to(tl.int64)
    lp1 = tl.broadcast_to(Y_ptr_2, (4,))
    Y_ptr_3 = row_idx_0 * lp1
    lp2 = tl.broadcast_to(Y_ptr, (4,))
    Y_ptr_4 = (lp2 + Y_ptr_3)
    S_ptr_5 = S_row_stride.to(tl.int64)
    lp3 = tl.broadcast_to(S_ptr_5, (4,))
    S_ptr_6 = row_idx_0 * lp3
    lp4 = tl.broadcast_to(S_ptr, (4,))
    S_ptr_7 = (lp4 + S_ptr_6)
    X_ptr_8 = X_row_stride.to(tl.int64)
    lp5 = tl.broadcast_to(X_ptr_8, (4,))
    X_ptr_9 = row_idx_0 * lp5
    lp6 = tl.broadcast_to(X_ptr, (4,))
    X_ptr_10 = (lp6 + X_ptr_9)
    R_ptr_11 = R_row_stride.to(tl.int64)
    lp7 = tl.broadcast_to(R_ptr_11, (4,))
    R_ptr_12 = row_idx_0 * lp7
    lp8 = tl.broadcast_to(R_ptr, (4,))
    R_ptr_13 = (lp8 + R_ptr_12)
    lp9 = tl.broadcast_to(RSTD_ptr, (4,))
    RSTD_ptr_14 = (lp9 + row_idx_0)
    lp10 = tl.expand_dims(X_ptr_10, 1)
    X_row = tl.broadcast_to(lp10, (4, 1024))
    lp12 = tl.expand_dims(col_offsets, 0)
    lp11 = tl.broadcast_to(lp12, (4, 1024))
    X_row_15 = (X_row + lp11)
    lp14 = tl.expand_dims(mask_1, 0)
    lp13 = tl.broadcast_to(lp14, (4, 1024))
    lp16 = tl.expand_dims(cst, 0)
    lp15 = tl.broadcast_to(lp16, (4, 1024))
    X_row_16 = tl.load(X_row_15, mask=lp13, other=lp15)
    lp17 = tl.expand_dims(R_ptr_13, 1)
    R_row = tl.broadcast_to(lp17, (4, 1024))
    lp19 = tl.expand_dims(col_offsets, 0)
    lp18 = tl.broadcast_to(lp19, (4, 1024))
    R_row_17 = (R_row + lp18)
    lp21 = tl.expand_dims(mask_1, 0)
    lp20 = tl.broadcast_to(lp21, (4, 1024))
    lp23 = tl.expand_dims(cst, 0)
    lp22 = tl.broadcast_to(lp23, (4, 1024))
    R_row_18 = tl.load(R_row_17, mask=lp20, other=lp22)
    S_row = X_row_16 + R_row_18
    lp24 = tl.expand_dims(S_ptr_7, 1)
    v0 = tl.broadcast_to(lp24, (4, 1024))
    lp26 = tl.expand_dims(col_offsets, 0)
    lp25 = tl.broadcast_to(lp26, (4, 1024))
    v1 = (v0 + lp25)
    lp28 = tl.expand_dims(mask_1, 0)
    lp27 = tl.broadcast_to(lp28, (4, 1024))
    tl.store(v1, S_row, mask=lp27)
    W_row = tl.broadcast_to(W_ptr, (1024,))
    W_row_19 = (W_row + col_offsets)
    W_row_20 = tl.load(W_row_19, mask=mask_1, other=cst)
    mean_square = S_row * S_row
    mean_square_21 = tl.sum(mean_square, axis=1)
    mean_square_22 = n_cols.to(tl.float32)
    lp29 = tl.broadcast_to(mean_square_22, (4,))
    mean_square_23 = mean_square_21 / lp29
    lp30 = tl.broadcast_to(eps, (4,))
    rstd = mean_square_23 + lp30
    rstd_24 = tl.rsqrt(rstd)
    tl.store(RSTD_ptr_14, rstd_24)
    lp31 = tl.expand_dims(rstd_24, 1)
    S_row_25 = tl.broadcast_to(lp31, (4, 1024))
    S_row_26 = S_row * S_row_25
    Y_row = tl.broadcast_to(offset, (1024,))
    Y_row_27 = Y_row + W_row_20
    lp33 = tl.expand_dims(Y_row_27, 0)
    lp32 = tl.broadcast_to(lp33, (4, 1024))
    Y_row_28 = S_row_26 * lp32
    lp34 = tl.expand_dims(Y_ptr_4, 1)
    v2 = tl.broadcast_to(lp34, (4, 1024))
    lp36 = tl.expand_dims(col_offsets, 0)
    lp35 = tl.broadcast_to(lp36, (4, 1024))
    v3 = (v2 + lp35)
    lp38 = tl.expand_dims(mask_1, 0)
    lp37 = tl.broadcast_to(lp38, (4, 1024))
    tl.store(v3, Y_row_28, mask=lp37)
    return
