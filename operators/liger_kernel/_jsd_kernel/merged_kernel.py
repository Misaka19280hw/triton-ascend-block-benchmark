"""Reconstructed from merged.ttir for lk049.

Specialized to spec.json and physical grid (224, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 aa08df23ff9bb73b5558a29db60719e8808739f5e9103e4a9f38de7d2702d004
"""
import triton
import triton.language as tl


@triton.jit
def _jsd_kernel(
    X_ptr,
    X_stride,
    Y_ptr,
    Y_stride,
    loss_ptr,
    loss_stride,
    dX_ptr,
    dX_stride,
    label_ptr,
    beta: tl.constexpr,
    n_non_ignore: int,
    ignore_index: tl.constexpr,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
    HAS_LABEL: tl.constexpr,
):
    c128_i32 = tl.full((), 128, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst = tl.full((), 1.000000e+00, tl.float32)
    cst_0 = tl.full((128,), 5.000000e-01, tl.float32)
    cst_1 = tl.full((128,), float("-inf"), tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 16, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 16)
    lp1 = tl.broadcast_to(lpBase, (16,))
    pid = lp1 + lpOffsets
    pid_2 = pid.to(tl.int64)
    X_ptr_3 = X_stride.to(tl.int64)
    lp2 = tl.broadcast_to(X_ptr_3, (16,))
    X_ptr_4 = pid_2 * lp2
    lp3 = tl.broadcast_to(X_ptr, (16,))
    X_ptr_5 = (lp3 + X_ptr_4)
    dX_ptr_6 = dX_stride.to(tl.int64)
    lp4 = tl.broadcast_to(dX_ptr_6, (16,))
    dX_ptr_7 = pid_2 * lp4
    lp5 = tl.broadcast_to(dX_ptr, (16,))
    dX_ptr_8 = (lp5 + dX_ptr_7)
    Y_ptr_9 = Y_stride.to(tl.int64)
    lp6 = tl.broadcast_to(Y_ptr_9, (16,))
    Y_ptr_10 = pid_2 * lp6
    lp7 = tl.broadcast_to(Y_ptr, (16,))
    Y_ptr_11 = (lp7 + Y_ptr_10)
    loss_ptr_12 = loss_stride.to(tl.int64)
    lp8 = tl.broadcast_to(loss_ptr_12, (16,))
    loss_ptr_13 = pid_2 * lp8
    lp9 = tl.broadcast_to(loss_ptr, (16,))
    loss_ptr_14 = (lp9 + loss_ptr_13)
    offsets = tl.arange(0, 128)
    mask = tl.broadcast_to(n_cols, (128,))
    lp10 = tl.expand_dims(X_ptr_5, 1)
    X = tl.broadcast_to(lp10, (16, 128))
    lp11 = tl.expand_dims(Y_ptr_11, 1)
    Y = tl.broadcast_to(lp11, (16, 128))
    scale = n_non_ignore.to(tl.float32)
    scale_15 = cst / scale
    loss = tl.broadcast_to(scale_15, (128,))
    lp12 = tl.expand_dims(loss_ptr_14, 1)
    v0 = tl.broadcast_to(lp12, (16, 128))
    lp13 = tl.expand_dims(dX_ptr_8, 1)
    v1 = tl.broadcast_to(lp13, (16, 128))
    for i in tl.range(c0_i32, n_cols, c128_i32):
        offsets_16 = tl.broadcast_to(i, (128,))
        offsets_17 = offsets_16 + offsets
        mask_18 = offsets_17 < mask
        lp15 = tl.expand_dims(offsets_17, 0)
        lp14 = tl.broadcast_to(lp15, (16, 128))
        X_19 = (X + lp14)
        lp17 = tl.expand_dims(mask_18, 0)
        lp16 = tl.broadcast_to(lp17, (16, 128))
        lp19 = tl.expand_dims(cst_1, 0)
        lp18 = tl.broadcast_to(lp19, (16, 128))
        X_20 = tl.load(X_19, mask=lp16, other=lp18)
        lp21 = tl.expand_dims(offsets_17, 0)
        lp20 = tl.broadcast_to(lp21, (16, 128))
        Y_21 = (Y + lp20)
        lp23 = tl.expand_dims(mask_18, 0)
        lp22 = tl.broadcast_to(lp23, (16, 128))
        lp25 = tl.expand_dims(cst_1, 0)
        lp24 = tl.broadcast_to(lp25, (16, 128))
        Y_22 = tl.load(Y_21, mask=lp22, other=lp24)
        max_val = tl.max(X_20, axis=1)
        max_val_23 = tl.max(Y_22, axis=1)
        max_val_24 = tl.maximum(max_val, max_val_23)
        lp26 = tl.expand_dims(max_val_24, 1)
        X_shifted = tl.broadcast_to(lp26, (16, 128))
        X_shifted_25 = X_20 - X_shifted
        Y_shifted = Y_22 - X_shifted
        exp_max = tl.exp(max_val_24)
        Q = tl.exp(X_shifted_25)
        lp27 = tl.expand_dims(exp_max, 1)
        Q_26 = tl.broadcast_to(lp27, (16, 128))
        Q_27 = Q * Q_26
        P = tl.exp(Y_shifted)
        P_28 = P * Q_26
        lp29 = tl.expand_dims(cst_0, 0)
        lp28 = tl.broadcast_to(lp29, (16, 128))
        beta_P = P_28 * lp28
        lp31 = tl.expand_dims(cst_0, 0)
        lp30 = tl.broadcast_to(lp31, (16, 128))
        one_minus_beta_Q = Q_27 * lp30
        M = beta_P + one_minus_beta_Q
        log_M = tl.log(M)
        loss_29 = beta_P * Y_22
        loss_30 = one_minus_beta_Q * X_20
        loss_31 = loss_29 + loss_30
        loss_32 = M * log_M
        loss_33 = loss_31 - loss_32
        dX = X_20 - log_M
        dX_34 = one_minus_beta_Q * dX
        lp33 = tl.expand_dims(loss, 0)
        lp32 = tl.broadcast_to(lp33, (16, 128))
        loss_35 = loss_33 * lp32
        lp35 = tl.expand_dims(loss, 0)
        lp34 = tl.broadcast_to(lp35, (16, 128))
        dX_36 = dX_34 * lp34
        lp37 = tl.expand_dims(offsets_17, 0)
        lp36 = tl.broadcast_to(lp37, (16, 128))
        v2 = (v0 + lp36)
        lp39 = tl.expand_dims(mask_18, 0)
        lp38 = tl.broadcast_to(lp39, (16, 128))
        tl.store(v2, loss_35, mask=lp38)
        lp41 = tl.expand_dims(offsets_17, 0)
        lp40 = tl.broadcast_to(lp41, (16, 128))
        v3 = (v1 + lp40)
        lp43 = tl.expand_dims(mask_18, 0)
        lp42 = tl.broadcast_to(lp43, (16, 128))
        tl.store(v3, dX_36, mask=lp42)
    return
