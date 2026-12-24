"""Reconstructed from merged.ttir for lk044.

Specialized to spec.json and physical grid (56, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 4341286359e9afe44a72028a281d4b34bee3e80dd65a4db6723ea18904605f84
"""
import triton
import triton.language as tl


@triton.jit
def _group_norm_forward_kernel(
    Y_ptr,
    Y_row_stride,
    Y_col_stride,
    X_ptr,
    X_row_stride,
    X_col_stride,
    Mean_ptr,
    Mean_row_stride,
    Mean_col_stride,
    RSTD_ptr,
    RSTD_row_stride,
    RSTD_col_stride,
    W_ptr,
    B_ptr,
    hidden_size,
    channels_per_group,
    eps,
    num_groups,
    BLOCK_SIZE: tl.constexpr,
):
    c128_i32 = tl.full((), 128, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst = tl.full((128,), 0.000000e+00, tl.float32)
    cst_0 = tl.full((), 0.000000e+00, tl.float32)
    c1_i32 = tl.full((), 1, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 16, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 16)
    lp1 = tl.broadcast_to(lpBase, (16,))
    batch_idx = lp1 + lpOffsets
    lp2 = tl.broadcast_to(X_row_stride, (16,))
    X_offs = batch_idx * lp2
    lp3 = tl.broadcast_to(Y_row_stride, (16,))
    Y_offs = batch_idx * lp3
    block_range = tl.arange(0, 128)
    mask = tl.broadcast_to(hidden_size, (128,))
    m = hidden_size.to(tl.float32)
    lp4 = tl.broadcast_to(Mean_row_stride, (16,))
    v0 = batch_idx * lp4
    lp5 = tl.broadcast_to(Mean_ptr, (16,))
    v1 = (lp5 + v0)
    lp6 = tl.broadcast_to(RSTD_row_stride, (16,))
    v2 = batch_idx * lp6
    lp7 = tl.broadcast_to(RSTD_ptr, (16,))
    v3 = (lp7 + v2)
    for group_idx in tl.range(c0_i32, num_groups, c1_i32):
        X_offs_1 = group_idx * X_col_stride
        lp8 = tl.broadcast_to(X_offs_1, (16,))
        X_offs_2 = X_offs + lp8
        Y_offs_3 = group_idx * Y_col_stride
        lp9 = tl.broadcast_to(Y_offs_3, (16,))
        Y_offs_4 = Y_offs + lp9
        lp10 = tl.broadcast_to(X_ptr, (16,))
        X = (lp10 + X_offs_2)
        lp11 = tl.expand_dims(X, 1)
        X_5 = tl.broadcast_to(lp11, (16, 128))
        lp12 = tl.broadcast_to(cst_0, (16,))
        lp13 = tl.broadcast_to(cst_0, (16,))
        s, squared_sum_13 = lp12, lp13
        for i in tl.range(c0_i32, hidden_size, c128_i32):
            hidden_size_offsets = tl.broadcast_to(i, (128,))
            hidden_size_offsets_14 = hidden_size_offsets + block_range
            mask_15 = hidden_size_offsets_14 < mask
            lp15 = tl.expand_dims(hidden_size_offsets_14, 0)
            lp14 = tl.broadcast_to(lp15, (16, 128))
            X_16 = (X_5 + lp14)
            lp17 = tl.expand_dims(mask_15, 0)
            lp16 = tl.broadcast_to(lp17, (16, 128))
            lp19 = tl.expand_dims(cst, 0)
            lp18 = tl.broadcast_to(lp19, (16, 128))
            X_17 = tl.load(X_16, mask=lp16, other=lp18)
            s_18 = tl.reshape(X_17, (16, 128), can_reorder=True)
            s_19 = tl.sum(s_18, axis=1)
            s_20 = s + s_19
            squared_sum_21 = X_17 * X_17
            squared_sum_22 = tl.reshape(squared_sum_21, (16, 128), can_reorder=True)
            squared_sum_23 = tl.sum(squared_sum_22, axis=1)
            squared_sum_24 = squared_sum_13 + squared_sum_23
            s, squared_sum_13 = s_20, squared_sum_24
        squared_sum_result0, squared_sum_result1 = s, squared_sum_13
        lp20 = tl.broadcast_to(m, (16,))
        m_6 = squared_sum_result0 / lp20
        lp21 = tl.broadcast_to(m, (16,))
        variance = squared_sum_result1 / lp21
        variance_7 = m_6 * m_6
        variance_8 = variance - variance_7
        lp22 = tl.broadcast_to(eps, (16,))
        rstd = variance_8 + lp22
        rstd_9 = tl.rsqrt(rstd)
        hidden_size_per_channel = hidden_size // channels_per_group
        v4 = group_idx * channels_per_group
        v5 = group_idx + c1_i32
        v6 = v5 * channels_per_group
        mask_10 = tl.broadcast_to(hidden_size_per_channel, (128,))
        lp23 = tl.broadcast_to(X_ptr, (16,))
        X_11 = (lp23 + X_offs_2)
        lp24 = tl.expand_dims(m_6, 1)
        X_12 = tl.broadcast_to(lp24, (16, 128))
        lp25 = tl.expand_dims(rstd_9, 1)
        Y = tl.broadcast_to(lp25, (16, 128))
        lp26 = tl.broadcast_to(Y_ptr, (16,))
        v7 = (lp26 + Y_offs_4)
        for i__r1 in tl.range(v4, v6, c1_i32):
            W = (W_ptr + i__r1)
            W_13 = tl.load(W)
            B = (B_ptr + i__r1)
            B_14 = tl.load(B)
            channel_offset = i__r1 - v4
            channel_offset_15 = channel_offset * hidden_size_per_channel
            lp27 = tl.broadcast_to(channel_offset_15, (16,))
            X_16__r1 = (X_11 + lp27)
            lp28 = tl.expand_dims(X_16__r1, 1)
            X_17__r1 = tl.broadcast_to(lp28, (16, 128))
            Y_18 = tl.broadcast_to(W_13, (128,))
            Y_19 = tl.broadcast_to(B_14, (128,))
            lp29 = tl.broadcast_to(channel_offset_15, (16,))
            v10 = (v7 + lp29)
            lp30 = tl.expand_dims(v10, 1)
            v11 = tl.broadcast_to(lp30, (16, 128))
            for i_20 in tl.range(c0_i32, hidden_size_per_channel, c128_i32):
                hidden_size_offsets__r1 = tl.broadcast_to(i_20, (128,))
                hidden_size_offsets_21 = hidden_size_offsets__r1 + block_range
                mask_22 = hidden_size_offsets_21 < mask_10
                lp32 = tl.expand_dims(hidden_size_offsets_21, 0)
                lp31 = tl.broadcast_to(lp32, (16, 128))
                X_23 = (X_17__r1 + lp31)
                lp34 = tl.expand_dims(mask_22, 0)
                lp33 = tl.broadcast_to(lp34, (16, 128))
                X_24 = tl.load(X_23, mask=lp33, other=X_12)
                Y_25 = X_24 - X_12
                Y_26 = Y_25 * Y
                lp36 = tl.expand_dims(Y_18, 0)
                lp35 = tl.broadcast_to(lp36, (16, 128))
                Y_27 = Y_26 * lp35
                lp38 = tl.expand_dims(Y_19, 0)
                lp37 = tl.broadcast_to(lp38, (16, 128))
                Y_28 = Y_27 + lp37
                lp40 = tl.expand_dims(hidden_size_offsets_21, 0)
                lp39 = tl.broadcast_to(lp40, (16, 128))
                v12 = (v11 + lp39)
                lp42 = tl.expand_dims(mask_22, 0)
                lp41 = tl.broadcast_to(lp42, (16, 128))
                tl.store(v12, Y_28, mask=lp41)
        lp43 = tl.broadcast_to(group_idx, (16,))
        v8 = (v1 + lp43)
        tl.store(v8, m_6)
        lp44 = tl.broadcast_to(group_idx, (16,))
        v9 = (v3 + lp44)
        tl.store(v9, rstd_9)
    return
