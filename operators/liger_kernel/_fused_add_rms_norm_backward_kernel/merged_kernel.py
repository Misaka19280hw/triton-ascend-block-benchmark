"""Reconstructed from merged.ttir for lk034_0.

Specialized to spec.json and physical grid (7, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 79f353b3fe592d1459e9005eca1f7513a68d186e22d0b0bae9ae15b95ab2a071
"""
import triton
import triton.language as tl


@triton.jit
def _fused_add_rms_norm_backward_kernel(
    dY_ptr,
    dY_row_stride,
    dS_out_ptr,
    dS_out_row_stride,
    dX_ptr,
    dX_row_stride,
    X_ptr,
    X_row_stride,
    X_dtype: tl.constexpr,
    W_ptr,
    W_row_stride,
    RSTD_ptr,
    RSTD_row_stride,
    dW_ptr,
    dW_row_stride,
    n_rows,
    n_cols,
    offset,
    rows_per_program: tl.constexpr,
    casting_mode: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    has_dS_out: tl.constexpr,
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
        cst = tl.full((), 1.000000e+00, tl.float32)
        cst_0 = tl.full((64,), 0.000000e+00, tl.float32)
        cst_1 = tl.full((), 0.000000e+00, tl.float32)
        c1_i64 = tl.full((), 1, tl.int64)
        lpPid = packed + zero
        lpFactor = tl.full((), 8, tl.int32)
        lpBase = lpPid * lpFactor
        lpOffsets = tl.arange(0, 8)
        lp1 = tl.broadcast_to(lpBase, (8,))
        row_block_id = lp1 + lpOffsets
        row_block_id_2 = row_block_id.to(tl.int64)
        lp2 = tl.broadcast_to(c1_i64, (8,))
        row_end = row_block_id_2 + lp2
        row_end_3 = n_rows.to(tl.int64)
        lp3 = tl.broadcast_to(row_end_3, (8,))
        row_end_4 = tl.minimum(row_end, lp3)
        col_offsets = tl.arange(0, 64)
        mask = tl.broadcast_to(n_cols, (64,))
        mask_5 = col_offsets < mask
        W_row = tl.broadcast_to(W_ptr, (64,))
        W_row_6 = (W_row + col_offsets)
        W_row_7 = tl.load(W_row_6, mask=mask_5, other=cst_0)
        W_row_8 = tl.broadcast_to(offset, (64,))
        W_row_9 = W_row_7 + W_row_8
        dy_base = dY_row_stride.to(tl.int64)
        dx_base = dX_row_stride.to(tl.int64)
        x_base = X_row_stride.to(tl.int64)
        ds_base = dS_out_row_stride.to(tl.int64)
        dX_row = n_cols.to(tl.float32)
        dX_row_10 = cst / dX_row
        dX_row_11 = cst_1 - dX_row_10
        lp5 = tl.expand_dims(cst_0, 0)
        lp4 = tl.broadcast_to(lp5, (8, 64))
        lpZero = tl.full((), 0, tl.int64)
        dW_row_12 = lp4
        for lpStep in tl.range(lpZero, lpSpan, c1_i64):
            lpStepVec = tl.broadcast_to(lpStep, (8,))
            row_idx = row_block_id_2 + lpStepVec
            lp6 = tl.broadcast_to(dy_base, (8,))
            dy_base_13 = row_idx * lp6
            lp7 = tl.broadcast_to(dY_ptr, (8,))
            dy_base_14 = (lp7 + dy_base_13)
            lp8 = tl.broadcast_to(dx_base, (8,))
            dx_base_15 = row_idx * lp8
            lp9 = tl.broadcast_to(dX_ptr, (8,))
            dx_base_16 = (lp9 + dx_base_15)
            lp10 = tl.broadcast_to(x_base, (8,))
            x_base_17 = row_idx * lp10
            lp11 = tl.broadcast_to(X_ptr, (8,))
            x_base_18 = (lp11 + x_base_17)
            lp12 = tl.broadcast_to(RSTD_ptr, (8,))
            rstd_base = (lp12 + row_idx)
            lp13 = tl.expand_dims(dy_base_14, 1)
            dY_row = tl.broadcast_to(lp13, (8, 64))
            lp15 = tl.expand_dims(col_offsets, 0)
            lp14 = tl.broadcast_to(lp15, (8, 64))
            dY_row_19 = (dY_row + lp14)
            lp17 = tl.expand_dims(mask_5, 0)
            lp16 = tl.broadcast_to(lp17, (8, 64))
            lp19 = tl.expand_dims(cst_0, 0)
            lp18 = tl.broadcast_to(lp19, (8, 64))
            dY_row_20 = tl.load(dY_row_19, mask=lp16, other=lp18)
            lp20 = tl.expand_dims(x_base_18, 1)
            X_row = tl.broadcast_to(lp20, (8, 64))
            lp22 = tl.expand_dims(col_offsets, 0)
            lp21 = tl.broadcast_to(lp22, (8, 64))
            X_row_21 = (X_row + lp21)
            lp24 = tl.expand_dims(mask_5, 0)
            lp23 = tl.broadcast_to(lp24, (8, 64))
            lp26 = tl.expand_dims(cst_0, 0)
            lp25 = tl.broadcast_to(lp26, (8, 64))
            X_row_22 = tl.load(X_row_21, mask=lp23, other=lp25)
            rstd_row = tl.load(rstd_base)
            lp28 = tl.expand_dims(W_row_9, 0)
            lp27 = tl.broadcast_to(lp28, (8, 64))
            m = dY_row_20 * lp27
            lp29 = tl.expand_dims(rstd_row, 1)
            dX_row_23 = tl.broadcast_to(lp29, (8, 64))
            dX_row_24 = dX_row_23 * m
            lp30 = tl.broadcast_to(ds_base, (8,))
            ds_base_25 = row_idx * lp30
            lp31 = tl.broadcast_to(dS_out_ptr, (8,))
            ds_base_26 = (lp31 + ds_base_25)
            lp32 = tl.expand_dims(ds_base_26, 1)
            dS_out_row = tl.broadcast_to(lp32, (8, 64))
            lp34 = tl.expand_dims(col_offsets, 0)
            lp33 = tl.broadcast_to(lp34, (8, 64))
            dS_out_row_27 = (dS_out_row + lp33)
            lp36 = tl.expand_dims(mask_5, 0)
            lp35 = tl.broadcast_to(lp36, (8, 64))
            lp38 = tl.expand_dims(cst_0, 0)
            lp37 = tl.broadcast_to(lp38, (8, 64))
            dS_out_row_28 = tl.load(dS_out_row_27, mask=lp35, other=lp37)
            lp39 = tl.broadcast_to(dX_row_11, (8,))
            dX_row_29 = lp39 * rstd_row
            dX_row_30 = dX_row_29 * rstd_row
            dX_row_31 = m * X_row_22
            dX_row_32 = tl.sum(dX_row_31, axis=1)
            dX_row_33 = dX_row_30 * dX_row_32
            lp40 = tl.expand_dims(dX_row_33, 1)
            dX_row_34 = tl.broadcast_to(lp40, (8, 64))
            dX_row_35 = dX_row_34 * X_row_22
            dX_row_36 = dX_row_23 * dX_row_35
            dX_row_37 = dX_row_36 + dS_out_row_28
            dX_row_38 = dX_row_24 + dX_row_37
            dW_row_39 = X_row_22 * dX_row_23
            dW_row_40 = dY_row_20 * dW_row_39
            dW_row_41 = dW_row_12 + dW_row_40
            lp41 = tl.expand_dims(dx_base_16, 1)
            v5 = tl.broadcast_to(lp41, (8, 64))
            lp43 = tl.expand_dims(col_offsets, 0)
            lp42 = tl.broadcast_to(lp43, (8, 64))
            v6 = (v5 + lp42)
            lp45 = tl.expand_dims(mask_5, 0)
            lp44 = tl.broadcast_to(lp45, (8, 64))
            tl.store(v6, dX_row_38, mask=lp44)
            dW_row_12 = dW_row_41
        dW_row = dW_row_12
        v0 = dW_row_stride.to(tl.int64)
        lp46 = tl.broadcast_to(v0, (8,))
        v1 = row_block_id_2 * lp46
        lp47 = tl.broadcast_to(dW_ptr, (8,))
        v2 = (lp47 + v1)
        lp48 = tl.expand_dims(v2, 1)
        v3 = tl.broadcast_to(lp48, (8, 64))
        lp50 = tl.expand_dims(col_offsets, 0)
        lp49 = tl.broadcast_to(lp50, (8, 64))
        v4 = (v3 + lp49)
        lp52 = tl.expand_dims(mask_5, 0)
        lp51 = tl.broadcast_to(lp52, (8, 64))
        tl.store(v4, dW_row, mask=lp51)
    else:
        for lane in tl.range(zero, factor, one):
            cst__r1 = tl.full((), 1.000000e+00, tl.float32)
            cst_0__r1 = tl.full((64,), 0.000000e+00, tl.float32)
            cst_1__r1 = tl.full((), 0.000000e+00, tl.float32)
            c1_i64__r1 = tl.full((), 1, tl.int64)
            row_block_id__r1 = base + lane
            row_block_id_2__r1 = row_block_id__r1.to(tl.int64)
            row_end__r1 = row_block_id_2__r1 + c1_i64__r1
            row_end_3__r1 = n_rows.to(tl.int64)
            row_end_4__r1 = tl.minimum(row_end__r1, row_end_3__r1)
            col_offsets__r1 = tl.arange(0, 64)
            mask__r1 = tl.broadcast_to(n_cols, (64,))
            mask_5__r1 = col_offsets__r1 < mask__r1
            W_row__r1 = tl.broadcast_to(W_ptr, (64,))
            W_row_6__r1 = (W_row__r1 + col_offsets__r1)
            W_row_7__r1 = tl.load(W_row_6__r1, mask=mask_5__r1, other=cst_0__r1)
            W_row_8__r1 = tl.broadcast_to(offset, (64,))
            W_row_9__r1 = W_row_7__r1 + W_row_8__r1
            dy_base__r1 = dY_row_stride.to(tl.int64)
            dx_base__r1 = dX_row_stride.to(tl.int64)
            x_base__r1 = X_row_stride.to(tl.int64)
            ds_base__r1 = dS_out_row_stride.to(tl.int64)
            dX_row__r1 = n_cols.to(tl.float32)
            dX_row_10__r1 = cst__r1 / dX_row__r1
            dX_row_11__r1 = cst_1__r1 - dX_row_10__r1
            dW_row_12__r1 = cst_0__r1
            for row_idx__r1 in tl.range(row_block_id_2__r1, row_end_4__r1, c1_i64__r1):
                dy_base_13__r1 = row_idx__r1 * dy_base__r1
                dy_base_14__r1 = (dY_ptr + dy_base_13__r1)
                dx_base_15__r1 = row_idx__r1 * dx_base__r1
                dx_base_16__r1 = (dX_ptr + dx_base_15__r1)
                x_base_17__r1 = row_idx__r1 * x_base__r1
                x_base_18__r1 = (X_ptr + x_base_17__r1)
                rstd_base__r1 = (RSTD_ptr + row_idx__r1)
                dY_row__r1 = tl.broadcast_to(dy_base_14__r1, (64,))
                dY_row_19__r1 = (dY_row__r1 + col_offsets__r1)
                dY_row_20__r1 = tl.load(dY_row_19__r1, mask=mask_5__r1, other=cst_0__r1)
                X_row__r1 = tl.broadcast_to(x_base_18__r1, (64,))
                X_row_21__r1 = (X_row__r1 + col_offsets__r1)
                X_row_22__r1 = tl.load(X_row_21__r1, mask=mask_5__r1, other=cst_0__r1)
                rstd_row__r1 = tl.load(rstd_base__r1)
                m__r1 = dY_row_20__r1 * W_row_9__r1
                dX_row_23__r1 = tl.broadcast_to(rstd_row__r1, (64,))
                dX_row_24__r1 = dX_row_23__r1 * m__r1
                ds_base_25__r1 = row_idx__r1 * ds_base__r1
                ds_base_26__r1 = (dS_out_ptr + ds_base_25__r1)
                dS_out_row__r1 = tl.broadcast_to(ds_base_26__r1, (64,))
                dS_out_row_27__r1 = (dS_out_row__r1 + col_offsets__r1)
                dS_out_row_28__r1 = tl.load(dS_out_row_27__r1, mask=mask_5__r1, other=cst_0__r1)
                dX_row_29__r1 = dX_row_11__r1 * rstd_row__r1
                dX_row_30__r1 = dX_row_29__r1 * rstd_row__r1
                dX_row_31__r1 = m__r1 * X_row_22__r1
                dX_row_32__r1 = tl.sum(dX_row_31__r1, axis=0)
                dX_row_33__r1 = dX_row_30__r1 * dX_row_32__r1
                dX_row_34__r1 = tl.broadcast_to(dX_row_33__r1, (64,))
                dX_row_35__r1 = dX_row_34__r1 * X_row_22__r1
                dX_row_36__r1 = dX_row_23__r1 * dX_row_35__r1
                dX_row_37__r1 = dX_row_36__r1 + dS_out_row_28__r1
                dX_row_38__r1 = dX_row_24__r1 + dX_row_37__r1
                dW_row_39__r1 = X_row_22__r1 * dX_row_23__r1
                dW_row_40__r1 = dY_row_20__r1 * dW_row_39__r1
                dW_row_41__r1 = dW_row_12__r1 + dW_row_40__r1
                v5__r1 = tl.broadcast_to(dx_base_16__r1, (64,))
                v6__r1 = (v5__r1 + col_offsets__r1)
                tl.store(v6__r1, dX_row_38__r1, mask=mask_5__r1)
                dW_row_12__r1 = dW_row_41__r1
            dW_row__r1 = dW_row_12__r1
            v0__r1 = dW_row_stride.to(tl.int64)
            v1__r1 = row_block_id_2__r1 * v0__r1
            v2__r1 = (dW_ptr + v1__r1)
            v3__r1 = tl.broadcast_to(v2__r1, (64,))
            v4__r1 = (v3__r1 + col_offsets__r1)
            tl.store(v4__r1, dW_row__r1, mask=mask_5__r1)
    return
