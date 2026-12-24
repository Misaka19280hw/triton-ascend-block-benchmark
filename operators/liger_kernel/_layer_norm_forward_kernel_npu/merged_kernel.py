"""Reconstructed from merged.ttir for L09-05.

Specialized to spec.json and physical grid (4, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 0f3e44d8b95cacc6c2df328d1fec349d7611268e7479b72b9052532371fdb226
"""
import triton
import triton.language as tl


@triton.jit
def _layer_norm_forward_kernel_npu(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    B_ptr,
    Mean_ptr,
    Mean_row_stride,
    RSTD_ptr,
    RSTD_row_stride,
    n_rows,
    n_cols,
    eps,
    BLOCK_TILE_A: tl.constexpr,
    BLOCK_A: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    group_pid = tl.program_id(0)
    factor = tl.full((), 4, tl.int32)
    first_pid = group_pid * factor
    g0_cst = tl.full((4, 64), 0.000000e+00, tl.float32)
    g0_cst_0 = tl.full((4,), 1, tl.int32)
    g0_cst_1 = tl.full((), 1.000000e+00, tl.float32)
    g0_cst_2 = tl.full((64,), 0.000000e+00, tl.float32)
    g0_offsets_xy_base = tl.full((4, 1), 64, tl.int32)
    lane0 = tl.full((), 0, tl.int32)
    g0_pid = first_pid + lane0
    g0_offsets_r = tl.arange(0, 64)
    g0_mask_r = tl.broadcast_to(n_cols, (64,))
    g0_mask_r_3 = g0_offsets_r < g0_mask_r
    g0_pid_lane = tl.arange(0, 4)
    g0_tile_step = tl.full((4,), 1, tl.int32)
    g0_local_index = tl.full((4,), 0, tl.int32)
    g0_row_offset = g0_pid_lane * g0_tile_step
    g0_offsets_a = g0_row_offset + g0_local_index
    g0_offsets_xy_base_4 = tl.expand_dims(g0_local_index, 1)
    g0_offsets_xy_base_5 = g0_offsets_xy_base_4 * g0_offsets_xy_base
    g0_offsets_xy_base_6 = tl.expand_dims(g0_offsets_r, 0)
    g0_offsets_xy_base_7 = tl.broadcast_to(g0_offsets_xy_base_5, (4, 64))
    g0_offsets_xy_base_8 = tl.broadcast_to(g0_offsets_xy_base_6, (4, 64))
    g0_offsets_xy_base_9 = g0_offsets_xy_base_7 + g0_offsets_xy_base_8
    g0_X_lane_stride = tl.broadcast_to(X_row_stride, (4,))
    g0_X_lane_delta = g0_row_offset * g0_X_lane_stride
    g0_X_lane_col = tl.expand_dims(g0_X_lane_delta, 1)
    g0_X_lane_tile = tl.broadcast_to(g0_X_lane_col, (4, 64))
    g0_X_lane_offsets = g0_X_lane_tile + g0_offsets_xy_base_9
    g0_Y_lane_stride = tl.broadcast_to(Y_row_stride, (4,))
    g0_Y_lane_delta = g0_row_offset * g0_Y_lane_stride
    g0_Y_lane_col = tl.expand_dims(g0_Y_lane_delta, 1)
    g0_Y_lane_tile = tl.broadcast_to(g0_Y_lane_col, (4, 64))
    g0_Y_lane_offsets = g0_Y_lane_tile + g0_offsets_xy_base_9
    g0_W = tl.broadcast_to(W_ptr, (64,))
    g0_W_10 = (g0_W + g0_offsets_r)
    g0_W_11 = tl.load(g0_W_10, mask=g0_mask_r_3, other=g0_cst_2)
    g0_B = tl.broadcast_to(B_ptr, (64,))
    g0_B_12 = (g0_B + g0_offsets_r)
    g0_B_13 = tl.load(g0_B_12, mask=g0_mask_r_3, other=g0_cst_2)
    g0_n_cols_inv = n_cols.to(tl.float32)
    g0_n_cols_inv_14 = g0_cst_1 / g0_n_cols_inv
    g0_X_row_ptr = g0_pid * X_row_stride
    g0_X_row_ptr_15 = (X_ptr + g0_X_row_ptr)
    g0_Y_row_ptr = g0_pid * Y_row_stride
    g0_Y_row_ptr_16 = (Y_ptr + g0_Y_row_ptr)
    g0_Mean_row_ptr = (Mean_ptr + g0_pid)
    g0_RSTD_row_ptr = (RSTD_ptr + g0_pid)
    g0_global_row = tl.broadcast_to(g0_pid, (4,))
    g0_global_row_17 = g0_global_row + g0_offsets_a
    g0_mask_a = g0_local_index < g0_cst_0
    g0_mask_a_18 = tl.broadcast_to(n_rows, (4,))
    g0_mask_a_19 = g0_global_row_17 < g0_mask_a_18
    g0_mask_a_20 = g0_mask_a & g0_mask_a_19
    g0_mask_ar = tl.expand_dims(g0_mask_a_20, 1)
    g0_mask_ar_21 = tl.expand_dims(g0_mask_r_3, 0)
    g0_mask_ar_22 = tl.broadcast_to(g0_mask_ar, (4, 64))
    g0_mask_ar_23 = tl.broadcast_to(g0_mask_ar_21, (4, 64))
    g0_mask_ar_24 = g0_mask_ar_22 & g0_mask_ar_23
    g0_X = tl.broadcast_to(g0_X_row_ptr_15, (4, 64))
    g0_X_25 = (g0_X + g0_X_lane_offsets)
    g0_X_26 = tl.load(g0_X_25, mask=g0_mask_ar_24, other=g0_cst)
    g0_mean = tl.sum(g0_X_26, axis=1)
    g0_mean_27 = tl.broadcast_to(g0_n_cols_inv_14, (4,))
    g0_mean_28 = g0_mean * g0_mean_27
    g0_X_centered = tl.expand_dims(g0_mean_28, 1)
    g0_X_centered_29 = tl.broadcast_to(g0_X_centered, (4, 64))
    g0_X_centered_30 = g0_X_26 - g0_X_centered_29
    g0_X_centered_31 = tl.where(g0_mask_ar_24, g0_X_centered_30, g0_cst)
    g0_var = g0_X_centered_31 * g0_X_centered_31
    g0_var_32 = tl.sum(g0_var, axis=1)
    g0_var_33 = g0_var_32 * g0_mean_27
    g0_rstd = tl.broadcast_to(eps, (4,))
    g0_rstd_34 = g0_var_33 + g0_rstd
    g0_rstd_35 = tl.rsqrt(g0_rstd_34)
    g0_0 = tl.broadcast_to(g0_Mean_row_ptr, (4,))
    g0_1 = (g0_0 + g0_offsets_a)
    tl.store(g0_1, g0_mean_28, mask=g0_mask_a_20)
    g0_2 = tl.broadcast_to(g0_RSTD_row_ptr, (4,))
    g0_3 = (g0_2 + g0_offsets_a)
    tl.store(g0_3, g0_rstd_35, mask=g0_mask_a_20)
    g0_Y = tl.expand_dims(g0_rstd_35, 1)
    g0_Y_36 = tl.broadcast_to(g0_Y, (4, 64))
    g0_Y_37 = g0_X_centered_31 * g0_Y_36
    g0_Y_38 = tl.expand_dims(g0_W_11, 0)
    g0_Y_39 = tl.broadcast_to(g0_Y_38, (4, 64))
    g0_Y_40 = g0_Y_37 * g0_Y_39
    g0_Y_41 = tl.expand_dims(g0_B_13, 0)
    g0_Y_42 = tl.broadcast_to(g0_Y_41, (4, 64))
    g0_Y_43 = g0_Y_40 + g0_Y_42
    g0_4 = tl.broadcast_to(g0_Y_row_ptr_16, (4, 64))
    g0_5 = (g0_4 + g0_Y_lane_offsets)
    tl.store(g0_5, g0_Y_43, mask=g0_mask_ar_24)
    g1_cst = tl.full((4, 64), 0.000000e+00, tl.float32)
    g1_cst_0 = tl.full((4,), 1, tl.int32)
    g1_cst_1 = tl.full((), 1.000000e+00, tl.float32)
    g1_cst_2 = tl.full((64,), 0.000000e+00, tl.float32)
    g1_offsets_xy_base = tl.full((4, 1), 64, tl.int32)
    lane1 = tl.full((), 0, tl.int32)
    g1_pid = first_pid + lane1
    g1_offsets_r = tl.arange(0, 64)
    g1_mask_r = tl.broadcast_to(n_cols, (64,))
    g1_mask_r_3 = g1_offsets_r < g1_mask_r
    g1_pid_lane = tl.arange(0, 4)
    g1_tile_step = tl.full((4,), 1, tl.int32)
    g1_local_index = tl.full((4,), 1, tl.int32)
    g1_row_offset = g1_pid_lane * g1_tile_step
    g1_offsets_a = g1_row_offset + g1_local_index
    g1_offsets_xy_base_4 = tl.expand_dims(g1_local_index, 1)
    g1_offsets_xy_base_5 = g1_offsets_xy_base_4 * g1_offsets_xy_base
    g1_offsets_xy_base_6 = tl.expand_dims(g1_offsets_r, 0)
    g1_offsets_xy_base_7 = tl.broadcast_to(g1_offsets_xy_base_5, (4, 64))
    g1_offsets_xy_base_8 = tl.broadcast_to(g1_offsets_xy_base_6, (4, 64))
    g1_offsets_xy_base_9 = g1_offsets_xy_base_7 + g1_offsets_xy_base_8
    g1_X_lane_stride = tl.broadcast_to(X_row_stride, (4,))
    g1_X_lane_delta = g1_row_offset * g1_X_lane_stride
    g1_X_lane_col = tl.expand_dims(g1_X_lane_delta, 1)
    g1_X_lane_tile = tl.broadcast_to(g1_X_lane_col, (4, 64))
    g1_X_lane_offsets = g1_X_lane_tile + g1_offsets_xy_base_9
    g1_Y_lane_stride = tl.broadcast_to(Y_row_stride, (4,))
    g1_Y_lane_delta = g1_row_offset * g1_Y_lane_stride
    g1_Y_lane_col = tl.expand_dims(g1_Y_lane_delta, 1)
    g1_Y_lane_tile = tl.broadcast_to(g1_Y_lane_col, (4, 64))
    g1_Y_lane_offsets = g1_Y_lane_tile + g1_offsets_xy_base_9
    g1_W = tl.broadcast_to(W_ptr, (64,))
    g1_W_10 = (g1_W + g1_offsets_r)
    g1_W_11 = tl.load(g1_W_10, mask=g1_mask_r_3, other=g1_cst_2)
    g1_B = tl.broadcast_to(B_ptr, (64,))
    g1_B_12 = (g1_B + g1_offsets_r)
    g1_B_13 = tl.load(g1_B_12, mask=g1_mask_r_3, other=g1_cst_2)
    g1_n_cols_inv = n_cols.to(tl.float32)
    g1_n_cols_inv_14 = g1_cst_1 / g1_n_cols_inv
    g1_X_row_ptr = g1_pid * X_row_stride
    g1_X_row_ptr_15 = (X_ptr + g1_X_row_ptr)
    g1_Y_row_ptr = g1_pid * Y_row_stride
    g1_Y_row_ptr_16 = (Y_ptr + g1_Y_row_ptr)
    g1_Mean_row_ptr = (Mean_ptr + g1_pid)
    g1_RSTD_row_ptr = (RSTD_ptr + g1_pid)
    g1_global_row = tl.broadcast_to(g1_pid, (4,))
    g1_global_row_17 = g1_global_row + g1_offsets_a
    g1_mask_a = g1_local_index < g1_cst_0
    g1_mask_a_18 = tl.broadcast_to(n_rows, (4,))
    g1_mask_a_19 = g1_global_row_17 < g1_mask_a_18
    g1_mask_a_20 = g1_mask_a & g1_mask_a_19
    g1_mask_ar = tl.expand_dims(g1_mask_a_20, 1)
    g1_mask_ar_21 = tl.expand_dims(g1_mask_r_3, 0)
    g1_mask_ar_22 = tl.broadcast_to(g1_mask_ar, (4, 64))
    g1_mask_ar_23 = tl.broadcast_to(g1_mask_ar_21, (4, 64))
    g1_mask_ar_24 = g1_mask_ar_22 & g1_mask_ar_23
    g1_X = tl.broadcast_to(g1_X_row_ptr_15, (4, 64))
    g1_X_25 = (g1_X + g1_X_lane_offsets)
    g1_X_26 = tl.load(g1_X_25, mask=g1_mask_ar_24, other=g1_cst)
    g1_mean = tl.sum(g1_X_26, axis=1)
    g1_mean_27 = tl.broadcast_to(g1_n_cols_inv_14, (4,))
    g1_mean_28 = g1_mean * g1_mean_27
    g1_X_centered = tl.expand_dims(g1_mean_28, 1)
    g1_X_centered_29 = tl.broadcast_to(g1_X_centered, (4, 64))
    g1_X_centered_30 = g1_X_26 - g1_X_centered_29
    g1_X_centered_31 = tl.where(g1_mask_ar_24, g1_X_centered_30, g1_cst)
    g1_var = g1_X_centered_31 * g1_X_centered_31
    g1_var_32 = tl.sum(g1_var, axis=1)
    g1_var_33 = g1_var_32 * g1_mean_27
    g1_rstd = tl.broadcast_to(eps, (4,))
    g1_rstd_34 = g1_var_33 + g1_rstd
    g1_rstd_35 = tl.rsqrt(g1_rstd_34)
    g1_0 = tl.broadcast_to(g1_Mean_row_ptr, (4,))
    g1_1 = (g1_0 + g1_offsets_a)
    tl.store(g1_1, g1_mean_28, mask=g1_mask_a_20)
    g1_2 = tl.broadcast_to(g1_RSTD_row_ptr, (4,))
    g1_3 = (g1_2 + g1_offsets_a)
    tl.store(g1_3, g1_rstd_35, mask=g1_mask_a_20)
    g1_Y = tl.expand_dims(g1_rstd_35, 1)
    g1_Y_36 = tl.broadcast_to(g1_Y, (4, 64))
    g1_Y_37 = g1_X_centered_31 * g1_Y_36
    g1_Y_38 = tl.expand_dims(g1_W_11, 0)
    g1_Y_39 = tl.broadcast_to(g1_Y_38, (4, 64))
    g1_Y_40 = g1_Y_37 * g1_Y_39
    g1_Y_41 = tl.expand_dims(g1_B_13, 0)
    g1_Y_42 = tl.broadcast_to(g1_Y_41, (4, 64))
    g1_Y_43 = g1_Y_40 + g1_Y_42
    g1_4 = tl.broadcast_to(g1_Y_row_ptr_16, (4, 64))
    g1_5 = (g1_4 + g1_Y_lane_offsets)
    tl.store(g1_5, g1_Y_43, mask=g1_mask_ar_24)
    g2_cst = tl.full((4, 64), 0.000000e+00, tl.float32)
    g2_cst_0 = tl.full((4,), 1, tl.int32)
    g2_cst_1 = tl.full((), 1.000000e+00, tl.float32)
    g2_cst_2 = tl.full((64,), 0.000000e+00, tl.float32)
    g2_offsets_xy_base = tl.full((4, 1), 64, tl.int32)
    lane2 = tl.full((), 0, tl.int32)
    g2_pid = first_pid + lane2
    g2_offsets_r = tl.arange(0, 64)
    g2_mask_r = tl.broadcast_to(n_cols, (64,))
    g2_mask_r_3 = g2_offsets_r < g2_mask_r
    g2_pid_lane = tl.arange(0, 4)
    g2_tile_step = tl.full((4,), 1, tl.int32)
    g2_local_index = tl.full((4,), 2, tl.int32)
    g2_row_offset = g2_pid_lane * g2_tile_step
    g2_offsets_a = g2_row_offset + g2_local_index
    g2_offsets_xy_base_4 = tl.expand_dims(g2_local_index, 1)
    g2_offsets_xy_base_5 = g2_offsets_xy_base_4 * g2_offsets_xy_base
    g2_offsets_xy_base_6 = tl.expand_dims(g2_offsets_r, 0)
    g2_offsets_xy_base_7 = tl.broadcast_to(g2_offsets_xy_base_5, (4, 64))
    g2_offsets_xy_base_8 = tl.broadcast_to(g2_offsets_xy_base_6, (4, 64))
    g2_offsets_xy_base_9 = g2_offsets_xy_base_7 + g2_offsets_xy_base_8
    g2_X_lane_stride = tl.broadcast_to(X_row_stride, (4,))
    g2_X_lane_delta = g2_row_offset * g2_X_lane_stride
    g2_X_lane_col = tl.expand_dims(g2_X_lane_delta, 1)
    g2_X_lane_tile = tl.broadcast_to(g2_X_lane_col, (4, 64))
    g2_X_lane_offsets = g2_X_lane_tile + g2_offsets_xy_base_9
    g2_Y_lane_stride = tl.broadcast_to(Y_row_stride, (4,))
    g2_Y_lane_delta = g2_row_offset * g2_Y_lane_stride
    g2_Y_lane_col = tl.expand_dims(g2_Y_lane_delta, 1)
    g2_Y_lane_tile = tl.broadcast_to(g2_Y_lane_col, (4, 64))
    g2_Y_lane_offsets = g2_Y_lane_tile + g2_offsets_xy_base_9
    g2_W = tl.broadcast_to(W_ptr, (64,))
    g2_W_10 = (g2_W + g2_offsets_r)
    g2_W_11 = tl.load(g2_W_10, mask=g2_mask_r_3, other=g2_cst_2)
    g2_B = tl.broadcast_to(B_ptr, (64,))
    g2_B_12 = (g2_B + g2_offsets_r)
    g2_B_13 = tl.load(g2_B_12, mask=g2_mask_r_3, other=g2_cst_2)
    g2_n_cols_inv = n_cols.to(tl.float32)
    g2_n_cols_inv_14 = g2_cst_1 / g2_n_cols_inv
    g2_X_row_ptr = g2_pid * X_row_stride
    g2_X_row_ptr_15 = (X_ptr + g2_X_row_ptr)
    g2_Y_row_ptr = g2_pid * Y_row_stride
    g2_Y_row_ptr_16 = (Y_ptr + g2_Y_row_ptr)
    g2_Mean_row_ptr = (Mean_ptr + g2_pid)
    g2_RSTD_row_ptr = (RSTD_ptr + g2_pid)
    g2_global_row = tl.broadcast_to(g2_pid, (4,))
    g2_global_row_17 = g2_global_row + g2_offsets_a
    g2_mask_a = g2_local_index < g2_cst_0
    g2_mask_a_18 = tl.broadcast_to(n_rows, (4,))
    g2_mask_a_19 = g2_global_row_17 < g2_mask_a_18
    g2_mask_a_20 = g2_mask_a & g2_mask_a_19
    g2_mask_ar = tl.expand_dims(g2_mask_a_20, 1)
    g2_mask_ar_21 = tl.expand_dims(g2_mask_r_3, 0)
    g2_mask_ar_22 = tl.broadcast_to(g2_mask_ar, (4, 64))
    g2_mask_ar_23 = tl.broadcast_to(g2_mask_ar_21, (4, 64))
    g2_mask_ar_24 = g2_mask_ar_22 & g2_mask_ar_23
    g2_X = tl.broadcast_to(g2_X_row_ptr_15, (4, 64))
    g2_X_25 = (g2_X + g2_X_lane_offsets)
    g2_X_26 = tl.load(g2_X_25, mask=g2_mask_ar_24, other=g2_cst)
    g2_mean = tl.sum(g2_X_26, axis=1)
    g2_mean_27 = tl.broadcast_to(g2_n_cols_inv_14, (4,))
    g2_mean_28 = g2_mean * g2_mean_27
    g2_X_centered = tl.expand_dims(g2_mean_28, 1)
    g2_X_centered_29 = tl.broadcast_to(g2_X_centered, (4, 64))
    g2_X_centered_30 = g2_X_26 - g2_X_centered_29
    g2_X_centered_31 = tl.where(g2_mask_ar_24, g2_X_centered_30, g2_cst)
    g2_var = g2_X_centered_31 * g2_X_centered_31
    g2_var_32 = tl.sum(g2_var, axis=1)
    g2_var_33 = g2_var_32 * g2_mean_27
    g2_rstd = tl.broadcast_to(eps, (4,))
    g2_rstd_34 = g2_var_33 + g2_rstd
    g2_rstd_35 = tl.rsqrt(g2_rstd_34)
    g2_0 = tl.broadcast_to(g2_Mean_row_ptr, (4,))
    g2_1 = (g2_0 + g2_offsets_a)
    tl.store(g2_1, g2_mean_28, mask=g2_mask_a_20)
    g2_2 = tl.broadcast_to(g2_RSTD_row_ptr, (4,))
    g2_3 = (g2_2 + g2_offsets_a)
    tl.store(g2_3, g2_rstd_35, mask=g2_mask_a_20)
    g2_Y = tl.expand_dims(g2_rstd_35, 1)
    g2_Y_36 = tl.broadcast_to(g2_Y, (4, 64))
    g2_Y_37 = g2_X_centered_31 * g2_Y_36
    g2_Y_38 = tl.expand_dims(g2_W_11, 0)
    g2_Y_39 = tl.broadcast_to(g2_Y_38, (4, 64))
    g2_Y_40 = g2_Y_37 * g2_Y_39
    g2_Y_41 = tl.expand_dims(g2_B_13, 0)
    g2_Y_42 = tl.broadcast_to(g2_Y_41, (4, 64))
    g2_Y_43 = g2_Y_40 + g2_Y_42
    g2_4 = tl.broadcast_to(g2_Y_row_ptr_16, (4, 64))
    g2_5 = (g2_4 + g2_Y_lane_offsets)
    tl.store(g2_5, g2_Y_43, mask=g2_mask_ar_24)
    g3_cst = tl.full((4, 64), 0.000000e+00, tl.float32)
    g3_cst_0 = tl.full((4,), 1, tl.int32)
    g3_cst_1 = tl.full((), 1.000000e+00, tl.float32)
    g3_cst_2 = tl.full((64,), 0.000000e+00, tl.float32)
    g3_offsets_xy_base = tl.full((4, 1), 64, tl.int32)
    lane3 = tl.full((), 0, tl.int32)
    g3_pid = first_pid + lane3
    g3_offsets_r = tl.arange(0, 64)
    g3_mask_r = tl.broadcast_to(n_cols, (64,))
    g3_mask_r_3 = g3_offsets_r < g3_mask_r
    g3_pid_lane = tl.arange(0, 4)
    g3_tile_step = tl.full((4,), 1, tl.int32)
    g3_local_index = tl.full((4,), 3, tl.int32)
    g3_row_offset = g3_pid_lane * g3_tile_step
    g3_offsets_a = g3_row_offset + g3_local_index
    g3_offsets_xy_base_4 = tl.expand_dims(g3_local_index, 1)
    g3_offsets_xy_base_5 = g3_offsets_xy_base_4 * g3_offsets_xy_base
    g3_offsets_xy_base_6 = tl.expand_dims(g3_offsets_r, 0)
    g3_offsets_xy_base_7 = tl.broadcast_to(g3_offsets_xy_base_5, (4, 64))
    g3_offsets_xy_base_8 = tl.broadcast_to(g3_offsets_xy_base_6, (4, 64))
    g3_offsets_xy_base_9 = g3_offsets_xy_base_7 + g3_offsets_xy_base_8
    g3_X_lane_stride = tl.broadcast_to(X_row_stride, (4,))
    g3_X_lane_delta = g3_row_offset * g3_X_lane_stride
    g3_X_lane_col = tl.expand_dims(g3_X_lane_delta, 1)
    g3_X_lane_tile = tl.broadcast_to(g3_X_lane_col, (4, 64))
    g3_X_lane_offsets = g3_X_lane_tile + g3_offsets_xy_base_9
    g3_Y_lane_stride = tl.broadcast_to(Y_row_stride, (4,))
    g3_Y_lane_delta = g3_row_offset * g3_Y_lane_stride
    g3_Y_lane_col = tl.expand_dims(g3_Y_lane_delta, 1)
    g3_Y_lane_tile = tl.broadcast_to(g3_Y_lane_col, (4, 64))
    g3_Y_lane_offsets = g3_Y_lane_tile + g3_offsets_xy_base_9
    g3_W = tl.broadcast_to(W_ptr, (64,))
    g3_W_10 = (g3_W + g3_offsets_r)
    g3_W_11 = tl.load(g3_W_10, mask=g3_mask_r_3, other=g3_cst_2)
    g3_B = tl.broadcast_to(B_ptr, (64,))
    g3_B_12 = (g3_B + g3_offsets_r)
    g3_B_13 = tl.load(g3_B_12, mask=g3_mask_r_3, other=g3_cst_2)
    g3_n_cols_inv = n_cols.to(tl.float32)
    g3_n_cols_inv_14 = g3_cst_1 / g3_n_cols_inv
    g3_X_row_ptr = g3_pid * X_row_stride
    g3_X_row_ptr_15 = (X_ptr + g3_X_row_ptr)
    g3_Y_row_ptr = g3_pid * Y_row_stride
    g3_Y_row_ptr_16 = (Y_ptr + g3_Y_row_ptr)
    g3_Mean_row_ptr = (Mean_ptr + g3_pid)
    g3_RSTD_row_ptr = (RSTD_ptr + g3_pid)
    g3_global_row = tl.broadcast_to(g3_pid, (4,))
    g3_global_row_17 = g3_global_row + g3_offsets_a
    g3_mask_a = g3_local_index < g3_cst_0
    g3_mask_a_18 = tl.broadcast_to(n_rows, (4,))
    g3_mask_a_19 = g3_global_row_17 < g3_mask_a_18
    g3_mask_a_20 = g3_mask_a & g3_mask_a_19
    g3_mask_ar = tl.expand_dims(g3_mask_a_20, 1)
    g3_mask_ar_21 = tl.expand_dims(g3_mask_r_3, 0)
    g3_mask_ar_22 = tl.broadcast_to(g3_mask_ar, (4, 64))
    g3_mask_ar_23 = tl.broadcast_to(g3_mask_ar_21, (4, 64))
    g3_mask_ar_24 = g3_mask_ar_22 & g3_mask_ar_23
    g3_X = tl.broadcast_to(g3_X_row_ptr_15, (4, 64))
    g3_X_25 = (g3_X + g3_X_lane_offsets)
    g3_X_26 = tl.load(g3_X_25, mask=g3_mask_ar_24, other=g3_cst)
    g3_mean = tl.sum(g3_X_26, axis=1)
    g3_mean_27 = tl.broadcast_to(g3_n_cols_inv_14, (4,))
    g3_mean_28 = g3_mean * g3_mean_27
    g3_X_centered = tl.expand_dims(g3_mean_28, 1)
    g3_X_centered_29 = tl.broadcast_to(g3_X_centered, (4, 64))
    g3_X_centered_30 = g3_X_26 - g3_X_centered_29
    g3_X_centered_31 = tl.where(g3_mask_ar_24, g3_X_centered_30, g3_cst)
    g3_var = g3_X_centered_31 * g3_X_centered_31
    g3_var_32 = tl.sum(g3_var, axis=1)
    g3_var_33 = g3_var_32 * g3_mean_27
    g3_rstd = tl.broadcast_to(eps, (4,))
    g3_rstd_34 = g3_var_33 + g3_rstd
    g3_rstd_35 = tl.rsqrt(g3_rstd_34)
    g3_0 = tl.broadcast_to(g3_Mean_row_ptr, (4,))
    g3_1 = (g3_0 + g3_offsets_a)
    tl.store(g3_1, g3_mean_28, mask=g3_mask_a_20)
    g3_2 = tl.broadcast_to(g3_RSTD_row_ptr, (4,))
    g3_3 = (g3_2 + g3_offsets_a)
    tl.store(g3_3, g3_rstd_35, mask=g3_mask_a_20)
    g3_Y = tl.expand_dims(g3_rstd_35, 1)
    g3_Y_36 = tl.broadcast_to(g3_Y, (4, 64))
    g3_Y_37 = g3_X_centered_31 * g3_Y_36
    g3_Y_38 = tl.expand_dims(g3_W_11, 0)
    g3_Y_39 = tl.broadcast_to(g3_Y_38, (4, 64))
    g3_Y_40 = g3_Y_37 * g3_Y_39
    g3_Y_41 = tl.expand_dims(g3_B_13, 0)
    g3_Y_42 = tl.broadcast_to(g3_Y_41, (4, 64))
    g3_Y_43 = g3_Y_40 + g3_Y_42
    g3_4 = tl.broadcast_to(g3_Y_row_ptr_16, (4, 64))
    g3_5 = (g3_4 + g3_Y_lane_offsets)
    tl.store(g3_5, g3_Y_43, mask=g3_mask_ar_24)
    return
