"""Reconstructed from merged.ttir for lk053_2.

Specialized to spec.json and physical grid (7, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 aae6a41e216b95055612ff58e24c2bfc41835c46a46aaee74e28904bc0c826b4
"""
import triton
import triton.language as tl


@triton.jit
def _layer_norm_backward_kernel(
    X_ptr,
    stride_x,
    W_ptr,
    Mean_ptr,
    stride_mean,
    RSTD_ptr,
    stride_rstd,
    DX_ptr,
    stride_dx,
    DW_ptr,
    stride_dw,
    DB_ptr,
    stride_db,
    DY_ptr,
    stride_dy,
    n_rows,
    n_cols,
    rows_per_program: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    packed = tl.program_id(0)
    zero = tl.full((), 0, tl.int32)
    one = tl.full((), 1, tl.int32)
    factor = tl.full((), 8, tl.int32)
    base = packed * factor
    limit = base + factor
    upper = limit.to(tl.int64)
    lpSpan = tl.full((), 1, tl.int64)
    stop = upper * lpSpan
    rows = n_rows.to(tl.int64)
    whole = stop <= rows
    if whole:
        cst = tl.full((64,), 0.000000e+00, tl.float32)
        c1_i64 = tl.full((), 1, tl.int64)
        lpPid = packed + zero
        lpFactor = tl.full((), 8, tl.int32)
        lpBase = lpPid * lpFactor
        lpOffsets = tl.arange(0, 8)
        lp1 = tl.broadcast_to(lpBase, (8,))
        row_block_id = lp1 + lpOffsets
        row_block_id_0 = row_block_id.to(tl.int64)
        lp2 = tl.broadcast_to(c1_i64, (8,))
        row_end = row_block_id_0 + lp2
        row_end_1 = n_rows.to(tl.int64)
        lp3 = tl.broadcast_to(row_end_1, (8,))
        row_end_2 = tl.minimum(row_end, lp3)
        cols = tl.arange(0, 64)
        mask = tl.broadcast_to(n_cols, (64,))
        mask_3 = cols < mask
        w = tl.broadcast_to(W_ptr, (64,))
        w_4 = (w + cols)
        w_5 = tl.load(w_4, mask=mask_3, other=cst)
        row_X_ptr = stride_x.to(tl.int64)
        row_DX_ptr = stride_dx.to(tl.int64)
        row_DY_ptr = stride_dy.to(tl.int64)
        c1 = n_cols.to(tl.float32)
        lp5 = tl.expand_dims(cst, 0)
        lp4 = tl.broadcast_to(lp5, (8, 64))
        lp7 = tl.expand_dims(cst, 0)
        lp6 = tl.broadcast_to(lp7, (8, 64))
        lpZero = tl.full((), 0, tl.int64)
        dW_row, db_row_6 = lp4, lp6
        for lpStep in tl.range(lpZero, lpSpan, c1_i64):
            lpStepVec = tl.broadcast_to(lpStep, (8,))
            row_idx = row_block_id_0 + lpStepVec
            lp8 = tl.broadcast_to(row_X_ptr, (8,))
            row_X_ptr_7 = row_idx * lp8
            lp9 = tl.broadcast_to(X_ptr, (8,))
            row_X_ptr_8 = (lp9 + row_X_ptr_7)
            lp10 = tl.broadcast_to(row_DX_ptr, (8,))
            row_DX_ptr_9 = row_idx * lp10
            lp11 = tl.broadcast_to(DX_ptr, (8,))
            row_DX_ptr_10 = (lp11 + row_DX_ptr_9)
            lp12 = tl.broadcast_to(row_DY_ptr, (8,))
            row_DY_ptr_11 = row_idx * lp12
            lp13 = tl.broadcast_to(DY_ptr, (8,))
            row_DY_ptr_12 = (lp13 + row_DY_ptr_11)
            lp14 = tl.broadcast_to(Mean_ptr, (8,))
            row_Mean_ptr = (lp14 + row_idx)
            lp15 = tl.broadcast_to(RSTD_ptr, (8,))
            row_RSTD_ptr = (lp15 + row_idx)
            lp16 = tl.expand_dims(row_X_ptr_8, 1)
            x = tl.broadcast_to(lp16, (8, 64))
            lp18 = tl.expand_dims(cols, 0)
            lp17 = tl.broadcast_to(lp18, (8, 64))
            x_13 = (x + lp17)
            lp20 = tl.expand_dims(mask_3, 0)
            lp19 = tl.broadcast_to(lp20, (8, 64))
            lp22 = tl.expand_dims(cst, 0)
            lp21 = tl.broadcast_to(lp22, (8, 64))
            x_14 = tl.load(x_13, mask=lp19, other=lp21)
            lp23 = tl.expand_dims(row_DY_ptr_12, 1)
            dy = tl.broadcast_to(lp23, (8, 64))
            lp25 = tl.expand_dims(cols, 0)
            lp24 = tl.broadcast_to(lp25, (8, 64))
            dy_15 = (dy + lp24)
            lp27 = tl.expand_dims(mask_3, 0)
            lp26 = tl.broadcast_to(lp27, (8, 64))
            lp29 = tl.expand_dims(cst, 0)
            lp28 = tl.broadcast_to(lp29, (8, 64))
            dy_16 = tl.load(dy_15, mask=lp26, other=lp28)
            mean = tl.load(row_Mean_ptr)
            rstd = tl.load(row_RSTD_ptr)
            lp30 = tl.expand_dims(mean, 1)
            x_hat = tl.broadcast_to(lp30, (8, 64))
            x_hat_17 = x_14 - x_hat
            lp31 = tl.expand_dims(rstd, 1)
            x_hat_18 = tl.broadcast_to(lp31, (8, 64))
            x_hat_19 = x_hat_17 * x_hat_18
            lp33 = tl.expand_dims(w_5, 0)
            lp32 = tl.broadcast_to(lp33, (8, 64))
            wdy = lp32 * dy_16
            c1_20 = x_hat_19 * wdy
            c1_21 = tl.sum(c1_20, axis=1)
            lp34 = tl.broadcast_to(c1, (8,))
            c1_22 = c1_21 / lp34
            c2 = tl.sum(wdy, axis=1)
            lp35 = tl.broadcast_to(c1, (8,))
            c2_23 = c2 / lp35
            lp36 = tl.expand_dims(c1_22, 1)
            dx = tl.broadcast_to(lp36, (8, 64))
            dx_24 = x_hat_19 * dx
            lp37 = tl.expand_dims(c2_23, 1)
            dx_25 = tl.broadcast_to(lp37, (8, 64))
            dx_26 = dx_24 + dx_25
            dx_27 = wdy - dx_26
            dx_28 = dx_27 * x_hat_18
            lp38 = tl.expand_dims(row_DX_ptr_10, 1)
            v10 = tl.broadcast_to(lp38, (8, 64))
            lp40 = tl.expand_dims(cols, 0)
            lp39 = tl.broadcast_to(lp40, (8, 64))
            v11 = (v10 + lp39)
            lp42 = tl.expand_dims(mask_3, 0)
            lp41 = tl.broadcast_to(lp42, (8, 64))
            tl.store(v11, dx_28, mask=lp41)
            dw = dy_16 * x_hat_19
            dW_row_29 = dW_row + dw
            db_row_30 = db_row_6 + dy_16
            dW_row, db_row_6 = dW_row_29, db_row_30
        db_row_result0, db_row_result1 = dW_row, db_row_6
        v0 = stride_dw.to(tl.int64)
        lp43 = tl.broadcast_to(v0, (8,))
        v1 = row_block_id_0 * lp43
        lp44 = tl.broadcast_to(DW_ptr, (8,))
        v2 = (lp44 + v1)
        lp45 = tl.expand_dims(v2, 1)
        v3 = tl.broadcast_to(lp45, (8, 64))
        lp47 = tl.expand_dims(cols, 0)
        lp46 = tl.broadcast_to(lp47, (8, 64))
        v4 = (v3 + lp46)
        lp49 = tl.expand_dims(mask_3, 0)
        lp48 = tl.broadcast_to(lp49, (8, 64))
        tl.store(v4, db_row_result0, mask=lp48)
        v5 = stride_db.to(tl.int64)
        lp50 = tl.broadcast_to(v5, (8,))
        v6 = row_block_id_0 * lp50
        lp51 = tl.broadcast_to(DB_ptr, (8,))
        v7 = (lp51 + v6)
        lp52 = tl.expand_dims(v7, 1)
        v8 = tl.broadcast_to(lp52, (8, 64))
        lp54 = tl.expand_dims(cols, 0)
        lp53 = tl.broadcast_to(lp54, (8, 64))
        v9 = (v8 + lp53)
        lp56 = tl.expand_dims(mask_3, 0)
        lp55 = tl.broadcast_to(lp56, (8, 64))
        tl.store(v9, db_row_result1, mask=lp55)
    else:
        for lane in tl.range(zero, factor, one):
            cst__r1 = tl.full((64,), 0.000000e+00, tl.float32)
            c1_i64__r1 = tl.full((), 1, tl.int64)
            row_block_id__r1 = base + lane
            row_block_id_0__r1 = row_block_id__r1.to(tl.int64)
            row_end__r1 = row_block_id_0__r1 + c1_i64__r1
            row_end_1__r1 = n_rows.to(tl.int64)
            row_end_2__r1 = tl.minimum(row_end__r1, row_end_1__r1)
            cols__r1 = tl.arange(0, 64)
            mask__r1 = tl.broadcast_to(n_cols, (64,))
            mask_3__r1 = cols__r1 < mask__r1
            w__r1 = tl.broadcast_to(W_ptr, (64,))
            w_4__r1 = (w__r1 + cols__r1)
            w_5__r1 = tl.load(w_4__r1, mask=mask_3__r1, other=cst__r1)
            row_X_ptr__r1 = stride_x.to(tl.int64)
            row_DX_ptr__r1 = stride_dx.to(tl.int64)
            row_DY_ptr__r1 = stride_dy.to(tl.int64)
            c1__r1 = n_cols.to(tl.float32)
            dW_row__r1, db_row_6__r1 = cst__r1, cst__r1
            for row_idx__r1 in tl.range(row_block_id_0__r1, row_end_2__r1, c1_i64__r1):
                row_X_ptr_7__r1 = row_idx__r1 * row_X_ptr__r1
                row_X_ptr_8__r1 = (X_ptr + row_X_ptr_7__r1)
                row_DX_ptr_9__r1 = row_idx__r1 * row_DX_ptr__r1
                row_DX_ptr_10__r1 = (DX_ptr + row_DX_ptr_9__r1)
                row_DY_ptr_11__r1 = row_idx__r1 * row_DY_ptr__r1
                row_DY_ptr_12__r1 = (DY_ptr + row_DY_ptr_11__r1)
                row_Mean_ptr__r1 = (Mean_ptr + row_idx__r1)
                row_RSTD_ptr__r1 = (RSTD_ptr + row_idx__r1)
                x__r1 = tl.broadcast_to(row_X_ptr_8__r1, (64,))
                x_13__r1 = (x__r1 + cols__r1)
                x_14__r1 = tl.load(x_13__r1, mask=mask_3__r1, other=cst__r1)
                dy__r1 = tl.broadcast_to(row_DY_ptr_12__r1, (64,))
                dy_15__r1 = (dy__r1 + cols__r1)
                dy_16__r1 = tl.load(dy_15__r1, mask=mask_3__r1, other=cst__r1)
                mean__r1 = tl.load(row_Mean_ptr__r1)
                rstd__r1 = tl.load(row_RSTD_ptr__r1)
                x_hat__r1 = tl.broadcast_to(mean__r1, (64,))
                x_hat_17__r1 = x_14__r1 - x_hat__r1
                x_hat_18__r1 = tl.broadcast_to(rstd__r1, (64,))
                x_hat_19__r1 = x_hat_17__r1 * x_hat_18__r1
                wdy__r1 = w_5__r1 * dy_16__r1
                c1_20__r1 = x_hat_19__r1 * wdy__r1
                c1_21__r1 = tl.sum(c1_20__r1, axis=0)
                c1_22__r1 = c1_21__r1 / c1__r1
                c2__r1 = tl.sum(wdy__r1, axis=0)
                c2_23__r1 = c2__r1 / c1__r1
                dx__r1 = tl.broadcast_to(c1_22__r1, (64,))
                dx_24__r1 = x_hat_19__r1 * dx__r1
                dx_25__r1 = tl.broadcast_to(c2_23__r1, (64,))
                dx_26__r1 = dx_24__r1 + dx_25__r1
                dx_27__r1 = wdy__r1 - dx_26__r1
                dx_28__r1 = dx_27__r1 * x_hat_18__r1
                v10__r1 = tl.broadcast_to(row_DX_ptr_10__r1, (64,))
                v11__r1 = (v10__r1 + cols__r1)
                tl.store(v11__r1, dx_28__r1, mask=mask_3__r1)
                dw__r1 = dy_16__r1 * x_hat_19__r1
                dW_row_29__r1 = dW_row__r1 + dw__r1
                db_row_30__r1 = db_row_6__r1 + dy_16__r1
                dW_row__r1, db_row_6__r1 = dW_row_29__r1, db_row_30__r1
            db_row__r1_result0, db_row__r1_result1 = dW_row__r1, db_row_6__r1
            v0__r1 = stride_dw.to(tl.int64)
            v1__r1 = row_block_id_0__r1 * v0__r1
            v2__r1 = (DW_ptr + v1__r1)
            v3__r1 = tl.broadcast_to(v2__r1, (64,))
            v4__r1 = (v3__r1 + cols__r1)
            tl.store(v4__r1, db_row__r1_result0, mask=mask_3__r1)
            v5__r1 = stride_db.to(tl.int64)
            v6__r1 = row_block_id_0__r1 * v5__r1
            v7__r1 = (DB_ptr + v6__r1)
            v8__r1 = tl.broadcast_to(v7__r1, (64,))
            v9__r1 = (v8__r1 + cols__r1)
            tl.store(v9__r1, db_row__r1_result1, mask=mask_3__r1)
    return
