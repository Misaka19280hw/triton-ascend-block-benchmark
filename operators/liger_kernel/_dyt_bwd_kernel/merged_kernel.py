"""Reconstructed from merged.ttir for lk029_0.

Specialized to spec.json and physical grid (1, 14, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 49f5ff03e706ea1e181708782a39442ace38c632e185ee8d658754d466d86006
"""
import triton
import triton.language as tl

import triton.language.extra.cann.libdevice as _ttir_libdevice


@triton.jit
def _dyt_bwd_kernel(
    DY,
    DX,
    DA,
    DG,
    DB,
    X,
    Alpha,
    Gamma,
    HAVE_BETA: tl.constexpr,
    M,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    mask = tl.full((64,), 64, tl.int64)
    cst = tl.full((64,), 1.000000e+00, tl.float32)
    cst_0 = tl.full((64,), 0.000000e+00, tl.float32)
    cst_1 = tl.full((), 0.000000e+00, tl.float32)
    c64_i64 = tl.full((), 64, tl.int64)
    col = tl.program_id(0)
    col_2 = col.to(tl.int64)
    col_3 = col_2 * c64_i64
    col_4 = tl.arange(0, 64)
    col_5 = col_4.to(tl.int64)
    col_6 = tl.broadcast_to(col_3, (64,))
    col_7 = col_6 + col_5
    mask_8 = col_7 < mask
    lpPid = tl.program_id(1)
    lpFactor = tl.full((), 4, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 4)
    lp1 = tl.broadcast_to(lpBase, (4,))
    start_row_id = lp1 + lpOffsets
    start_row_id_9 = start_row_id.to(tl.int64)
    alpha = tl.load(Alpha)
    gamma = tl.broadcast_to(Gamma, (64,))
    gamma_10 = (gamma + col_7)
    gamma_11 = tl.load(gamma_10, mask=mask_8, other=cst_0)
    lpCount = tl.num_programs(1)
    v0 = lpCount * lpFactor
    v1 = M.to(tl.int64)
    v2 = v0.to(tl.int64)
    tanh_x = tl.broadcast_to(alpha, (64,))
    lp2 = tl.broadcast_to(cst_1, (4,))
    lp4 = tl.expand_dims(cst_0, 0)
    lp3 = tl.broadcast_to(lp4, (4, 64))
    lp6 = tl.expand_dims(cst_0, 0)
    lp5 = tl.broadcast_to(lp6, (4, 64))
    lpFirst = lpBase.to(tl.int64)
    lpOffsets64 = lpOffsets.to(tl.int64)
    lpLimit = tl.broadcast_to(v1, (4,))
    da, dg, db_12 = lp2, lp3, lp5
    for lpYStep in tl.range(lpFirst, v1, v2):
        lpRows = tl.broadcast_to(lpYStep, (4,))
        row_id = lpRows + lpOffsets64
        lpActive = row_id < lpLimit
        lpColumn = tl.expand_dims(lpActive, 1)
        lpRowsOK = tl.broadcast_to(lpColumn, (4, 64))
        lp7 = tl.broadcast_to(c64_i64, (4,))
        x = row_id * lp7
        lp8 = tl.broadcast_to(X, (4,))
        x_13 = (lp8 + x)
        lp9 = tl.expand_dims(x_13, 1)
        x_14 = tl.broadcast_to(lp9, (4, 64))
        lp11 = tl.expand_dims(col_7, 0)
        lp10 = tl.broadcast_to(lp11, (4, 64))
        x_15 = (x_14 + lp10)
        lp13 = tl.expand_dims(mask_8, 0)
        lp12 = tl.broadcast_to(lp13, (4, 64))
        lp15 = tl.expand_dims(cst_0, 0)
        lp14 = tl.broadcast_to(lp15, (4, 64))
        lpMask0 = lpRowsOK & lp12
        x_16 = tl.load(x_15, mask=lpMask0, other=lp14)
        lp16 = tl.broadcast_to(DY, (4,))
        dy = (lp16 + x)
        lp17 = tl.expand_dims(dy, 1)
        dy_17 = tl.broadcast_to(lp17, (4, 64))
        lp19 = tl.expand_dims(col_7, 0)
        lp18 = tl.broadcast_to(lp19, (4, 64))
        dy_18 = (dy_17 + lp18)
        lp21 = tl.expand_dims(mask_8, 0)
        lp20 = tl.broadcast_to(lp21, (4, 64))
        lp23 = tl.expand_dims(cst_0, 0)
        lp22 = tl.broadcast_to(lp23, (4, 64))
        lpMask1 = lpRowsOK & lp20
        dy_19 = tl.load(dy_18, mask=lpMask1, other=lp22)
        lp25 = tl.expand_dims(tanh_x, 0)
        lp24 = tl.broadcast_to(lp25, (4, 64))
        tanh_x_20 = lp24 * x_16
        tanh_x_21 = _ttir_libdevice.fast_tanhf(tanh_x_20)
        db_22 = db_12 + dy_19
        dg_23 = dy_19 * tanh_x_21
        dg_24 = dg + dg_23
        tmp = tanh_x_21 * tanh_x_21
        lp27 = tl.expand_dims(cst, 0)
        lp26 = tl.broadcast_to(lp27, (4, 64))
        tmp_25 = lp26 - tmp
        tmp_26 = tmp_25 * dy_19
        lp29 = tl.expand_dims(gamma_11, 0)
        lp28 = tl.broadcast_to(lp29, (4, 64))
        tmp_27 = tmp_26 * lp28
        da_28 = x_16 * tmp_27
        da_29 = tl.sum(da_28, axis=1)
        da_30 = da + da_29
        lp31 = tl.expand_dims(tanh_x, 0)
        lp30 = tl.broadcast_to(lp31, (4, 64))
        dx = lp30 * tmp_27
        lp32 = tl.broadcast_to(DX, (4,))
        v12 = (lp32 + x)
        lp33 = tl.expand_dims(v12, 1)
        v13 = tl.broadcast_to(lp33, (4, 64))
        lp35 = tl.expand_dims(col_7, 0)
        lp34 = tl.broadcast_to(lp35, (4, 64))
        v14 = (v13 + lp34)
        lp37 = tl.expand_dims(mask_8, 0)
        lp36 = tl.broadcast_to(lp37, (4, 64))
        lpMask2 = lpRowsOK & lp36
        tl.store(v14, dx, mask=lpMask2)
        da, dg, db_12 = da_30, dg_24, db_22
    db_result0, db_result1, db_result2 = da, dg, db_12
    lp38 = tl.broadcast_to(c64_i64, (4,))
    v3 = start_row_id_9 * lp38
    lp39 = tl.broadcast_to(DG, (4,))
    v4 = (lp39 + v3)
    lp40 = tl.expand_dims(v4, 1)
    v5 = tl.broadcast_to(lp40, (4, 64))
    lp42 = tl.expand_dims(col_7, 0)
    lp41 = tl.broadcast_to(lp42, (4, 64))
    v6 = (v5 + lp41)
    lp44 = tl.expand_dims(mask_8, 0)
    lp43 = tl.broadcast_to(lp44, (4, 64))
    tl.store(v6, db_result1, mask=lp43)
    lp45 = tl.broadcast_to(DB, (4,))
    v7 = (lp45 + v3)
    lp46 = tl.expand_dims(v7, 1)
    v8 = tl.broadcast_to(lp46, (4, 64))
    lp48 = tl.expand_dims(col_7, 0)
    lp47 = tl.broadcast_to(lp48, (4, 64))
    v9 = (v8 + lp47)
    lp50 = tl.expand_dims(mask_8, 0)
    lp49 = tl.broadcast_to(lp50, (4, 64))
    tl.store(v9, db_result2, mask=lp49)
    lp51 = tl.broadcast_to(DA, (4,))
    v10 = (lp51 + start_row_id_9)
    lp52 = tl.broadcast_to(col, (4,))
    v11 = (v10 + lp52)
    tl.store(v11, db_result0)
    return
