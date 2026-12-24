"""Reconstructed from merged.ttir for lk012.

Specialized to spec.json and physical grid (896, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 f01b90ceada25789eba2deea847bbb9d0464527451fc09adae3a33fc961a4be2
"""
import triton
import triton.language as tl


@triton.jit
def _poly_norm_forward_kernel(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    B_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    cst = tl.full((), 0.000000e+00, tl.float32)
    c2048_i32 = tl.full((), 2048, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst_0 = tl.full((2048,), 0.000000e+00, tl.float32)
    c2_i32 = tl.full((), 2, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 4, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 4)
    lp1 = tl.broadcast_to(lpBase, (4,))
    row_idx = lp1 + lpOffsets
    row_idx_1 = row_idx.to(tl.int64)
    Y_ptr_2 = Y_row_stride.to(tl.int64)
    lp2 = tl.broadcast_to(Y_ptr_2, (4,))
    Y_ptr_3 = row_idx_1 * lp2
    lp3 = tl.broadcast_to(Y_ptr, (4,))
    Y_ptr_4 = (lp3 + Y_ptr_3)
    X_ptr_5 = X_row_stride.to(tl.int64)
    lp4 = tl.broadcast_to(X_ptr_5, (4,))
    X_ptr_6 = row_idx_1 * lp4
    lp5 = tl.broadcast_to(X_ptr, (4,))
    X_ptr_7 = (lp5 + X_ptr_6)
    RSTD_ptr_8 = RSTD_row_stride.to(tl.int64)
    lp6 = tl.broadcast_to(RSTD_ptr_8, (4,))
    RSTD_ptr_9 = row_idx_1 * lp6
    lp7 = tl.broadcast_to(RSTD_ptr, (4,))
    RSTD_ptr_10 = (lp7 + RSTD_ptr_9)
    w0 = tl.load(W_ptr)
    w1 = (W_ptr + c1_i32)
    w1_11 = tl.load(w1)
    w2 = (W_ptr + c2_i32)
    w2_12 = tl.load(w2)
    b = tl.load(B_ptr)
    col_offsets = tl.arange(0, 2048)
    mask = tl.broadcast_to(n_cols, (2048,))
    lp8 = tl.expand_dims(X_ptr_7, 1)
    X_chunk = tl.broadcast_to(lp8, (4, 2048))
    lp9 = tl.broadcast_to(cst, (4,))
    lp10 = tl.broadcast_to(cst, (4,))
    lp11 = tl.broadcast_to(cst, (4,))
    sum_x6, sum_x4, sum_x2_23 = lp9, lp10, lp11
    for start in tl.range(c0_i32, n_cols, c2048_i32):
        col_offsets_24 = tl.broadcast_to(start, (2048,))
        col_offsets_25 = col_offsets_24 + col_offsets
        mask_26 = col_offsets_25 < mask
        lp13 = tl.expand_dims(col_offsets_25, 0)
        lp12 = tl.broadcast_to(lp13, (4, 2048))
        X_chunk_27 = (X_chunk + lp12)
        lp15 = tl.expand_dims(mask_26, 0)
        lp14 = tl.broadcast_to(lp15, (4, 2048))
        lp17 = tl.expand_dims(cst_0, 0)
        lp16 = tl.broadcast_to(lp17, (4, 2048))
        X_chunk_28 = tl.load(X_chunk_27, mask=lp14, other=lp16)
        X_pow3 = X_chunk_28 * X_chunk_28
        X_pow3_29 = X_pow3 * X_chunk_28
        sum_x6_30 = X_pow3_29 * X_pow3_29
        sum_x6_31 = tl.sum(sum_x6_30, axis=1)
        sum_x6_32 = sum_x6 + sum_x6_31
        sum_x4_33 = X_pow3 * X_pow3
        sum_x4_34 = tl.sum(sum_x4_33, axis=1)
        sum_x4_35 = sum_x4 + sum_x4_34
        sum_x2_36 = tl.sum(X_pow3, axis=1)
        sum_x2_37 = sum_x2_23 + sum_x2_36
        sum_x6, sum_x4, sum_x2_23 = sum_x6_32, sum_x4_35, sum_x2_37
    sum_x2_result0, sum_x2_result1, sum_x2_result2 = sum_x6, sum_x4, sum_x2_23
    mean_square_3 = n_cols.to(tl.float32)
    lp18 = tl.broadcast_to(mean_square_3, (4,))
    mean_square_3_13 = sum_x2_result0 / lp18
    lp19 = tl.broadcast_to(mean_square_3, (4,))
    mean_square_2 = sum_x2_result1 / lp19
    lp20 = tl.broadcast_to(mean_square_3, (4,))
    mean_square_1 = sum_x2_result2 / lp20
    lp21 = tl.broadcast_to(eps, (4,))
    rstd_3 = mean_square_3_13 + lp21
    rstd_3_14 = tl.rsqrt(rstd_3)
    lp22 = tl.broadcast_to(eps, (4,))
    rstd_2 = mean_square_2 + lp22
    rstd_2_15 = tl.rsqrt(rstd_2)
    lp23 = tl.broadcast_to(eps, (4,))
    rstd_1 = mean_square_1 + lp23
    rstd_1_16 = tl.rsqrt(rstd_1)
    tl.store(RSTD_ptr_10, rstd_3_14)
    lp24 = tl.broadcast_to(c1_i32, (4,))
    v0 = (RSTD_ptr_10 + lp24)
    tl.store(v0, rstd_2_15)
    lp25 = tl.broadcast_to(c2_i32, (4,))
    v1 = (RSTD_ptr_10 + lp25)
    tl.store(v1, rstd_1_16)
    col_offsets_17 = tl.arange(0, 2048)
    mask_18 = tl.broadcast_to(n_cols, (2048,))
    lp26 = tl.expand_dims(X_ptr_7, 1)
    X_chunk_19 = tl.broadcast_to(lp26, (4, 2048))
    lp27 = tl.expand_dims(rstd_3_14, 1)
    norm_x3 = tl.broadcast_to(lp27, (4, 2048))
    lp28 = tl.expand_dims(rstd_2_15, 1)
    norm_x2 = tl.broadcast_to(lp28, (4, 2048))
    lp29 = tl.expand_dims(rstd_1_16, 1)
    norm_x1 = tl.broadcast_to(lp29, (4, 2048))
    Y_chunk = tl.broadcast_to(w0, (2048,))
    Y_chunk_20 = tl.broadcast_to(w1_11, (2048,))
    Y_chunk_21 = tl.broadcast_to(w2_12, (2048,))
    Y_chunk_22 = tl.broadcast_to(b, (2048,))
    lp30 = tl.expand_dims(Y_ptr_4, 1)
    v2 = tl.broadcast_to(lp30, (4, 2048))
    for start__r1 in tl.range(c0_i32, n_cols, c2048_i32):
        col_offsets_23 = tl.broadcast_to(start__r1, (2048,))
        col_offsets_24__r1 = col_offsets_23 + col_offsets_17
        mask_25 = col_offsets_24__r1 < mask_18
        lp32 = tl.expand_dims(col_offsets_24__r1, 0)
        lp31 = tl.broadcast_to(lp32, (4, 2048))
        X_chunk_26 = (X_chunk_19 + lp31)
        lp34 = tl.expand_dims(mask_25, 0)
        lp33 = tl.broadcast_to(lp34, (4, 2048))
        lp36 = tl.expand_dims(cst_0, 0)
        lp35 = tl.broadcast_to(lp36, (4, 2048))
        X_chunk_27__r1 = tl.load(X_chunk_26, mask=lp33, other=lp35)
        X_pow3__r1 = X_chunk_27__r1 * X_chunk_27__r1
        X_pow3_28 = X_pow3__r1 * X_chunk_27__r1
        norm_x3_29 = X_pow3_28 * norm_x3
        norm_x2_30 = X_pow3__r1 * norm_x2
        norm_x1_31 = X_chunk_27__r1 * norm_x1
        lp38 = tl.expand_dims(Y_chunk, 0)
        lp37 = tl.broadcast_to(lp38, (4, 2048))
        Y_chunk_32 = lp37 * norm_x3_29
        lp40 = tl.expand_dims(Y_chunk_20, 0)
        lp39 = tl.broadcast_to(lp40, (4, 2048))
        Y_chunk_33 = lp39 * norm_x2_30
        Y_chunk_34 = Y_chunk_32 + Y_chunk_33
        lp42 = tl.expand_dims(Y_chunk_21, 0)
        lp41 = tl.broadcast_to(lp42, (4, 2048))
        Y_chunk_35 = lp41 * norm_x1_31
        Y_chunk_36 = Y_chunk_34 + Y_chunk_35
        lp44 = tl.expand_dims(Y_chunk_22, 0)
        lp43 = tl.broadcast_to(lp44, (4, 2048))
        Y_chunk_37 = Y_chunk_36 + lp43
        lp46 = tl.expand_dims(col_offsets_24__r1, 0)
        lp45 = tl.broadcast_to(lp46, (4, 2048))
        v3 = (v2 + lp45)
        lp48 = tl.expand_dims(mask_25, 0)
        lp47 = tl.broadcast_to(lp48, (4, 2048))
        tl.store(v3, Y_chunk_37, mask=lp47)
    return
