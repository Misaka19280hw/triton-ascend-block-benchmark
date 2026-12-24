"""Reconstructed from merged.ttir for K33-04.

Specialized to spec.json and physical grid (7, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 6ecfb169733944fbcbaa93812bfd5a81911208b13ddcc0978deafa03381ac795
"""
import triton
import triton.language as tl


@triton.jit
def add_gemma_rms_norm_kernel(
    hidden_state_ptr,
    hidden_state_stride_bs,
    weight_ptr,
    residual_ptr,
    add_output_ptr,
    norm_output_ptr,
    variance_epsilon,
    batch,
    dim: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    blockPID = tl.program_id(0)
    blockN = tl.num_programs(0)
    factor = tl.full((), 8, tl.int32)
    first = blockPID * factor
    logicalN = blockN * factor
    j0 = tl.full((), 0, tl.int32)
    copy0_cst = tl.full((1, 256), 0.000000e+00, tl.float16)
    copy0_cst_0 = tl.full((256,), 1.000000e+00, tl.float32)
    copy0_cst_1 = tl.full((1,), 2.560000e+02, tl.float32)
    copy0_c1_i32 = tl.full((), 1, tl.int32)
    copy0_core_id = first + j0
    copy0_core_num = logicalN + j0
    copy0_batch_per_core = copy0_core_num // copy0_core_num
    copy0_start_batch = copy0_core_id * copy0_batch_per_core
    copy0_end_batch = copy0_start_batch + copy0_batch_per_core
    copy0_end_batch_2 = tl.minimum(copy0_end_batch, copy0_c1_i32)
    copy0_offset_d = tl.arange(0, 256)
    copy0_offset_hidden = tl.expand_dims(copy0_offset_d, 0)
    copy0_x = tl.broadcast_to(hidden_state_ptr, (1, 256))
    copy0_residual = tl.broadcast_to(residual_ptr, (1, 256))
    copy0_0 = tl.broadcast_to(add_output_ptr, (1, 256))
    copy0_w = tl.broadcast_to(weight_ptr, (256,))
    copy0_w_3 = (copy0_w + copy0_offset_d)
    copy0_x_fp32 = tl.broadcast_to(variance_epsilon, (1, 1))
    copy0_1 = tl.broadcast_to(norm_output_ptr, (1, 256))
    for copy0_row_start in tl.range(copy0_start_batch, copy0_end_batch_2, copy0_c1_i32):
        copy0_offset_hidden_4 = copy0_row_start * hidden_state_stride_bs
        copy0_offset_hidden_5 = tl.broadcast_to(copy0_offset_hidden_4, (1, 256))
        copy0_offset_hidden_6 = copy0_offset_hidden_5 + copy0_offset_hidden
        copy0_mask_hidden = copy0_row_start < copy0_c1_i32
        copy0_x_7 = (copy0_x + copy0_offset_hidden_6)
        copy0_x_8 = tl.broadcast_to(copy0_mask_hidden, (1, 256))
        copy0_x_9 = tl.load(copy0_x_7, mask=copy0_x_8, other=copy0_cst)
        copy0_residual_10 = (copy0_residual + copy0_offset_hidden_6)
        copy0_residual_11 = tl.load(copy0_residual_10, mask=copy0_x_8, other=copy0_cst)
        copy0_add_val = copy0_x_9 + copy0_residual_11
        copy0_2 = (copy0_0 + copy0_offset_hidden_6)
        tl.store(copy0_2, copy0_add_val, mask=copy0_x_8)
        copy0_x_fp32_12 = copy0_add_val.to(tl.float32)
        copy0_w_13 = tl.load(copy0_w_3)
        copy0_w_14 = copy0_w_13.to(tl.float32)
        copy0_variance = copy0_x_fp32_12 * copy0_x_fp32_12
        copy0_variance_15 = tl.sum(copy0_variance, axis=1)
        copy0_variance_16 = copy0_variance_15 / copy0_cst_1
        copy0_x_fp32_17 = tl.expand_dims(copy0_variance_16, 1)
        copy0_x_fp32_18 = copy0_x_fp32_17 + copy0_x_fp32
        copy0_x_fp32_19 = tl.rsqrt(copy0_x_fp32_18)
        copy0_x_fp32_20 = tl.broadcast_to(copy0_x_fp32_19, (1, 256))
        copy0_x_fp32_21 = copy0_x_fp32_12 * copy0_x_fp32_20
        copy0_x_fp32_22 = copy0_w_14 + copy0_cst_0
        copy0_x_fp32_23 = tl.expand_dims(copy0_x_fp32_22, 0)
        copy0_x_fp32_24 = copy0_x_fp32_21 * copy0_x_fp32_23
        copy0_output = copy0_x_fp32_24.to(tl.float16)
        copy0_3 = (copy0_1 + copy0_offset_hidden_6)
        tl.store(copy0_3, copy0_output, mask=copy0_x_8)
    j1 = tl.full((), 1, tl.int32)
    copy1_cst = tl.full((1, 256), 0.000000e+00, tl.float16)
    copy1_cst_0 = tl.full((256,), 1.000000e+00, tl.float32)
    copy1_cst_1 = tl.full((1,), 2.560000e+02, tl.float32)
    copy1_c1_i32 = tl.full((), 1, tl.int32)
    copy1_core_id = first + j1
    copy1_core_num = logicalN + j0
    copy1_batch_per_core = copy1_core_num // copy1_core_num
    copy1_start_batch = copy1_core_id * copy1_batch_per_core
    copy1_end_batch = copy1_start_batch + copy1_batch_per_core
    copy1_end_batch_2 = tl.minimum(copy1_end_batch, copy1_c1_i32)
    copy1_offset_d = tl.arange(0, 256)
    copy1_offset_hidden = tl.expand_dims(copy1_offset_d, 0)
    copy1_x = tl.broadcast_to(hidden_state_ptr, (1, 256))
    copy1_residual = tl.broadcast_to(residual_ptr, (1, 256))
    copy1_0 = tl.broadcast_to(add_output_ptr, (1, 256))
    copy1_w = tl.broadcast_to(weight_ptr, (256,))
    copy1_w_3 = (copy1_w + copy1_offset_d)
    copy1_x_fp32 = tl.broadcast_to(variance_epsilon, (1, 1))
    copy1_1 = tl.broadcast_to(norm_output_ptr, (1, 256))
    for copy1_row_start in tl.range(copy1_start_batch, copy1_end_batch_2, copy1_c1_i32):
        copy1_offset_hidden_4 = copy1_row_start * hidden_state_stride_bs
        copy1_offset_hidden_5 = tl.broadcast_to(copy1_offset_hidden_4, (1, 256))
        copy1_offset_hidden_6 = copy1_offset_hidden_5 + copy1_offset_hidden
        copy1_mask_hidden = copy1_row_start < copy1_c1_i32
        copy1_x_7 = (copy1_x + copy1_offset_hidden_6)
        copy1_x_8 = tl.broadcast_to(copy1_mask_hidden, (1, 256))
        copy1_x_9 = tl.load(copy1_x_7, mask=copy1_x_8, other=copy1_cst)
        copy1_residual_10 = (copy1_residual + copy1_offset_hidden_6)
        copy1_residual_11 = tl.load(copy1_residual_10, mask=copy1_x_8, other=copy1_cst)
        copy1_add_val = copy1_x_9 + copy1_residual_11
        copy1_2 = (copy1_0 + copy1_offset_hidden_6)
        tl.store(copy1_2, copy1_add_val, mask=copy1_x_8)
        copy1_x_fp32_12 = copy1_add_val.to(tl.float32)
        copy1_w_13 = tl.load(copy1_w_3)
        copy1_w_14 = copy1_w_13.to(tl.float32)
        copy1_variance = copy1_x_fp32_12 * copy1_x_fp32_12
        copy1_variance_15 = tl.sum(copy1_variance, axis=1)
        copy1_variance_16 = copy1_variance_15 / copy1_cst_1
        copy1_x_fp32_17 = tl.expand_dims(copy1_variance_16, 1)
        copy1_x_fp32_18 = copy1_x_fp32_17 + copy1_x_fp32
        copy1_x_fp32_19 = tl.rsqrt(copy1_x_fp32_18)
        copy1_x_fp32_20 = tl.broadcast_to(copy1_x_fp32_19, (1, 256))
        copy1_x_fp32_21 = copy1_x_fp32_12 * copy1_x_fp32_20
        copy1_x_fp32_22 = copy1_w_14 + copy1_cst_0
        copy1_x_fp32_23 = tl.expand_dims(copy1_x_fp32_22, 0)
        copy1_x_fp32_24 = copy1_x_fp32_21 * copy1_x_fp32_23
        copy1_output = copy1_x_fp32_24.to(tl.float16)
        copy1_3 = (copy1_1 + copy1_offset_hidden_6)
        tl.store(copy1_3, copy1_output, mask=copy1_x_8)
    j2 = tl.full((), 2, tl.int32)
    copy2_cst = tl.full((1, 256), 0.000000e+00, tl.float16)
    copy2_cst_0 = tl.full((256,), 1.000000e+00, tl.float32)
    copy2_cst_1 = tl.full((1,), 2.560000e+02, tl.float32)
    copy2_c1_i32 = tl.full((), 1, tl.int32)
    copy2_core_id = first + j2
    copy2_core_num = logicalN + j0
    copy2_batch_per_core = copy2_core_num // copy2_core_num
    copy2_start_batch = copy2_core_id * copy2_batch_per_core
    copy2_end_batch = copy2_start_batch + copy2_batch_per_core
    copy2_end_batch_2 = tl.minimum(copy2_end_batch, copy2_c1_i32)
    copy2_offset_d = tl.arange(0, 256)
    copy2_offset_hidden = tl.expand_dims(copy2_offset_d, 0)
    copy2_x = tl.broadcast_to(hidden_state_ptr, (1, 256))
    copy2_residual = tl.broadcast_to(residual_ptr, (1, 256))
    copy2_0 = tl.broadcast_to(add_output_ptr, (1, 256))
    copy2_w = tl.broadcast_to(weight_ptr, (256,))
    copy2_w_3 = (copy2_w + copy2_offset_d)
    copy2_x_fp32 = tl.broadcast_to(variance_epsilon, (1, 1))
    copy2_1 = tl.broadcast_to(norm_output_ptr, (1, 256))
    for copy2_row_start in tl.range(copy2_start_batch, copy2_end_batch_2, copy2_c1_i32):
        copy2_offset_hidden_4 = copy2_row_start * hidden_state_stride_bs
        copy2_offset_hidden_5 = tl.broadcast_to(copy2_offset_hidden_4, (1, 256))
        copy2_offset_hidden_6 = copy2_offset_hidden_5 + copy2_offset_hidden
        copy2_mask_hidden = copy2_row_start < copy2_c1_i32
        copy2_x_7 = (copy2_x + copy2_offset_hidden_6)
        copy2_x_8 = tl.broadcast_to(copy2_mask_hidden, (1, 256))
        copy2_x_9 = tl.load(copy2_x_7, mask=copy2_x_8, other=copy2_cst)
        copy2_residual_10 = (copy2_residual + copy2_offset_hidden_6)
        copy2_residual_11 = tl.load(copy2_residual_10, mask=copy2_x_8, other=copy2_cst)
        copy2_add_val = copy2_x_9 + copy2_residual_11
        copy2_2 = (copy2_0 + copy2_offset_hidden_6)
        tl.store(copy2_2, copy2_add_val, mask=copy2_x_8)
        copy2_x_fp32_12 = copy2_add_val.to(tl.float32)
        copy2_w_13 = tl.load(copy2_w_3)
        copy2_w_14 = copy2_w_13.to(tl.float32)
        copy2_variance = copy2_x_fp32_12 * copy2_x_fp32_12
        copy2_variance_15 = tl.sum(copy2_variance, axis=1)
        copy2_variance_16 = copy2_variance_15 / copy2_cst_1
        copy2_x_fp32_17 = tl.expand_dims(copy2_variance_16, 1)
        copy2_x_fp32_18 = copy2_x_fp32_17 + copy2_x_fp32
        copy2_x_fp32_19 = tl.rsqrt(copy2_x_fp32_18)
        copy2_x_fp32_20 = tl.broadcast_to(copy2_x_fp32_19, (1, 256))
        copy2_x_fp32_21 = copy2_x_fp32_12 * copy2_x_fp32_20
        copy2_x_fp32_22 = copy2_w_14 + copy2_cst_0
        copy2_x_fp32_23 = tl.expand_dims(copy2_x_fp32_22, 0)
        copy2_x_fp32_24 = copy2_x_fp32_21 * copy2_x_fp32_23
        copy2_output = copy2_x_fp32_24.to(tl.float16)
        copy2_3 = (copy2_1 + copy2_offset_hidden_6)
        tl.store(copy2_3, copy2_output, mask=copy2_x_8)
    j3 = tl.full((), 3, tl.int32)
    copy3_cst = tl.full((1, 256), 0.000000e+00, tl.float16)
    copy3_cst_0 = tl.full((256,), 1.000000e+00, tl.float32)
    copy3_cst_1 = tl.full((1,), 2.560000e+02, tl.float32)
    copy3_c1_i32 = tl.full((), 1, tl.int32)
    copy3_core_id = first + j3
    copy3_core_num = logicalN + j0
    copy3_batch_per_core = copy3_core_num // copy3_core_num
    copy3_start_batch = copy3_core_id * copy3_batch_per_core
    copy3_end_batch = copy3_start_batch + copy3_batch_per_core
    copy3_end_batch_2 = tl.minimum(copy3_end_batch, copy3_c1_i32)
    copy3_offset_d = tl.arange(0, 256)
    copy3_offset_hidden = tl.expand_dims(copy3_offset_d, 0)
    copy3_x = tl.broadcast_to(hidden_state_ptr, (1, 256))
    copy3_residual = tl.broadcast_to(residual_ptr, (1, 256))
    copy3_0 = tl.broadcast_to(add_output_ptr, (1, 256))
    copy3_w = tl.broadcast_to(weight_ptr, (256,))
    copy3_w_3 = (copy3_w + copy3_offset_d)
    copy3_x_fp32 = tl.broadcast_to(variance_epsilon, (1, 1))
    copy3_1 = tl.broadcast_to(norm_output_ptr, (1, 256))
    for copy3_row_start in tl.range(copy3_start_batch, copy3_end_batch_2, copy3_c1_i32):
        copy3_offset_hidden_4 = copy3_row_start * hidden_state_stride_bs
        copy3_offset_hidden_5 = tl.broadcast_to(copy3_offset_hidden_4, (1, 256))
        copy3_offset_hidden_6 = copy3_offset_hidden_5 + copy3_offset_hidden
        copy3_mask_hidden = copy3_row_start < copy3_c1_i32
        copy3_x_7 = (copy3_x + copy3_offset_hidden_6)
        copy3_x_8 = tl.broadcast_to(copy3_mask_hidden, (1, 256))
        copy3_x_9 = tl.load(copy3_x_7, mask=copy3_x_8, other=copy3_cst)
        copy3_residual_10 = (copy3_residual + copy3_offset_hidden_6)
        copy3_residual_11 = tl.load(copy3_residual_10, mask=copy3_x_8, other=copy3_cst)
        copy3_add_val = copy3_x_9 + copy3_residual_11
        copy3_2 = (copy3_0 + copy3_offset_hidden_6)
        tl.store(copy3_2, copy3_add_val, mask=copy3_x_8)
        copy3_x_fp32_12 = copy3_add_val.to(tl.float32)
        copy3_w_13 = tl.load(copy3_w_3)
        copy3_w_14 = copy3_w_13.to(tl.float32)
        copy3_variance = copy3_x_fp32_12 * copy3_x_fp32_12
        copy3_variance_15 = tl.sum(copy3_variance, axis=1)
        copy3_variance_16 = copy3_variance_15 / copy3_cst_1
        copy3_x_fp32_17 = tl.expand_dims(copy3_variance_16, 1)
        copy3_x_fp32_18 = copy3_x_fp32_17 + copy3_x_fp32
        copy3_x_fp32_19 = tl.rsqrt(copy3_x_fp32_18)
        copy3_x_fp32_20 = tl.broadcast_to(copy3_x_fp32_19, (1, 256))
        copy3_x_fp32_21 = copy3_x_fp32_12 * copy3_x_fp32_20
        copy3_x_fp32_22 = copy3_w_14 + copy3_cst_0
        copy3_x_fp32_23 = tl.expand_dims(copy3_x_fp32_22, 0)
        copy3_x_fp32_24 = copy3_x_fp32_21 * copy3_x_fp32_23
        copy3_output = copy3_x_fp32_24.to(tl.float16)
        copy3_3 = (copy3_1 + copy3_offset_hidden_6)
        tl.store(copy3_3, copy3_output, mask=copy3_x_8)
    j4 = tl.full((), 4, tl.int32)
    copy4_cst = tl.full((1, 256), 0.000000e+00, tl.float16)
    copy4_cst_0 = tl.full((256,), 1.000000e+00, tl.float32)
    copy4_cst_1 = tl.full((1,), 2.560000e+02, tl.float32)
    copy4_c1_i32 = tl.full((), 1, tl.int32)
    copy4_core_id = first + j4
    copy4_core_num = logicalN + j0
    copy4_batch_per_core = copy4_core_num // copy4_core_num
    copy4_start_batch = copy4_core_id * copy4_batch_per_core
    copy4_end_batch = copy4_start_batch + copy4_batch_per_core
    copy4_end_batch_2 = tl.minimum(copy4_end_batch, copy4_c1_i32)
    copy4_offset_d = tl.arange(0, 256)
    copy4_offset_hidden = tl.expand_dims(copy4_offset_d, 0)
    copy4_x = tl.broadcast_to(hidden_state_ptr, (1, 256))
    copy4_residual = tl.broadcast_to(residual_ptr, (1, 256))
    copy4_0 = tl.broadcast_to(add_output_ptr, (1, 256))
    copy4_w = tl.broadcast_to(weight_ptr, (256,))
    copy4_w_3 = (copy4_w + copy4_offset_d)
    copy4_x_fp32 = tl.broadcast_to(variance_epsilon, (1, 1))
    copy4_1 = tl.broadcast_to(norm_output_ptr, (1, 256))
    for copy4_row_start in tl.range(copy4_start_batch, copy4_end_batch_2, copy4_c1_i32):
        copy4_offset_hidden_4 = copy4_row_start * hidden_state_stride_bs
        copy4_offset_hidden_5 = tl.broadcast_to(copy4_offset_hidden_4, (1, 256))
        copy4_offset_hidden_6 = copy4_offset_hidden_5 + copy4_offset_hidden
        copy4_mask_hidden = copy4_row_start < copy4_c1_i32
        copy4_x_7 = (copy4_x + copy4_offset_hidden_6)
        copy4_x_8 = tl.broadcast_to(copy4_mask_hidden, (1, 256))
        copy4_x_9 = tl.load(copy4_x_7, mask=copy4_x_8, other=copy4_cst)
        copy4_residual_10 = (copy4_residual + copy4_offset_hidden_6)
        copy4_residual_11 = tl.load(copy4_residual_10, mask=copy4_x_8, other=copy4_cst)
        copy4_add_val = copy4_x_9 + copy4_residual_11
        copy4_2 = (copy4_0 + copy4_offset_hidden_6)
        tl.store(copy4_2, copy4_add_val, mask=copy4_x_8)
        copy4_x_fp32_12 = copy4_add_val.to(tl.float32)
        copy4_w_13 = tl.load(copy4_w_3)
        copy4_w_14 = copy4_w_13.to(tl.float32)
        copy4_variance = copy4_x_fp32_12 * copy4_x_fp32_12
        copy4_variance_15 = tl.sum(copy4_variance, axis=1)
        copy4_variance_16 = copy4_variance_15 / copy4_cst_1
        copy4_x_fp32_17 = tl.expand_dims(copy4_variance_16, 1)
        copy4_x_fp32_18 = copy4_x_fp32_17 + copy4_x_fp32
        copy4_x_fp32_19 = tl.rsqrt(copy4_x_fp32_18)
        copy4_x_fp32_20 = tl.broadcast_to(copy4_x_fp32_19, (1, 256))
        copy4_x_fp32_21 = copy4_x_fp32_12 * copy4_x_fp32_20
        copy4_x_fp32_22 = copy4_w_14 + copy4_cst_0
        copy4_x_fp32_23 = tl.expand_dims(copy4_x_fp32_22, 0)
        copy4_x_fp32_24 = copy4_x_fp32_21 * copy4_x_fp32_23
        copy4_output = copy4_x_fp32_24.to(tl.float16)
        copy4_3 = (copy4_1 + copy4_offset_hidden_6)
        tl.store(copy4_3, copy4_output, mask=copy4_x_8)
    j5 = tl.full((), 5, tl.int32)
    copy5_cst = tl.full((1, 256), 0.000000e+00, tl.float16)
    copy5_cst_0 = tl.full((256,), 1.000000e+00, tl.float32)
    copy5_cst_1 = tl.full((1,), 2.560000e+02, tl.float32)
    copy5_c1_i32 = tl.full((), 1, tl.int32)
    copy5_core_id = first + j5
    copy5_core_num = logicalN + j0
    copy5_batch_per_core = copy5_core_num // copy5_core_num
    copy5_start_batch = copy5_core_id * copy5_batch_per_core
    copy5_end_batch = copy5_start_batch + copy5_batch_per_core
    copy5_end_batch_2 = tl.minimum(copy5_end_batch, copy5_c1_i32)
    copy5_offset_d = tl.arange(0, 256)
    copy5_offset_hidden = tl.expand_dims(copy5_offset_d, 0)
    copy5_x = tl.broadcast_to(hidden_state_ptr, (1, 256))
    copy5_residual = tl.broadcast_to(residual_ptr, (1, 256))
    copy5_0 = tl.broadcast_to(add_output_ptr, (1, 256))
    copy5_w = tl.broadcast_to(weight_ptr, (256,))
    copy5_w_3 = (copy5_w + copy5_offset_d)
    copy5_x_fp32 = tl.broadcast_to(variance_epsilon, (1, 1))
    copy5_1 = tl.broadcast_to(norm_output_ptr, (1, 256))
    for copy5_row_start in tl.range(copy5_start_batch, copy5_end_batch_2, copy5_c1_i32):
        copy5_offset_hidden_4 = copy5_row_start * hidden_state_stride_bs
        copy5_offset_hidden_5 = tl.broadcast_to(copy5_offset_hidden_4, (1, 256))
        copy5_offset_hidden_6 = copy5_offset_hidden_5 + copy5_offset_hidden
        copy5_mask_hidden = copy5_row_start < copy5_c1_i32
        copy5_x_7 = (copy5_x + copy5_offset_hidden_6)
        copy5_x_8 = tl.broadcast_to(copy5_mask_hidden, (1, 256))
        copy5_x_9 = tl.load(copy5_x_7, mask=copy5_x_8, other=copy5_cst)
        copy5_residual_10 = (copy5_residual + copy5_offset_hidden_6)
        copy5_residual_11 = tl.load(copy5_residual_10, mask=copy5_x_8, other=copy5_cst)
        copy5_add_val = copy5_x_9 + copy5_residual_11
        copy5_2 = (copy5_0 + copy5_offset_hidden_6)
        tl.store(copy5_2, copy5_add_val, mask=copy5_x_8)
        copy5_x_fp32_12 = copy5_add_val.to(tl.float32)
        copy5_w_13 = tl.load(copy5_w_3)
        copy5_w_14 = copy5_w_13.to(tl.float32)
        copy5_variance = copy5_x_fp32_12 * copy5_x_fp32_12
        copy5_variance_15 = tl.sum(copy5_variance, axis=1)
        copy5_variance_16 = copy5_variance_15 / copy5_cst_1
        copy5_x_fp32_17 = tl.expand_dims(copy5_variance_16, 1)
        copy5_x_fp32_18 = copy5_x_fp32_17 + copy5_x_fp32
        copy5_x_fp32_19 = tl.rsqrt(copy5_x_fp32_18)
        copy5_x_fp32_20 = tl.broadcast_to(copy5_x_fp32_19, (1, 256))
        copy5_x_fp32_21 = copy5_x_fp32_12 * copy5_x_fp32_20
        copy5_x_fp32_22 = copy5_w_14 + copy5_cst_0
        copy5_x_fp32_23 = tl.expand_dims(copy5_x_fp32_22, 0)
        copy5_x_fp32_24 = copy5_x_fp32_21 * copy5_x_fp32_23
        copy5_output = copy5_x_fp32_24.to(tl.float16)
        copy5_3 = (copy5_1 + copy5_offset_hidden_6)
        tl.store(copy5_3, copy5_output, mask=copy5_x_8)
    j6 = tl.full((), 6, tl.int32)
    copy6_cst = tl.full((1, 256), 0.000000e+00, tl.float16)
    copy6_cst_0 = tl.full((256,), 1.000000e+00, tl.float32)
    copy6_cst_1 = tl.full((1,), 2.560000e+02, tl.float32)
    copy6_c1_i32 = tl.full((), 1, tl.int32)
    copy6_core_id = first + j6
    copy6_core_num = logicalN + j0
    copy6_batch_per_core = copy6_core_num // copy6_core_num
    copy6_start_batch = copy6_core_id * copy6_batch_per_core
    copy6_end_batch = copy6_start_batch + copy6_batch_per_core
    copy6_end_batch_2 = tl.minimum(copy6_end_batch, copy6_c1_i32)
    copy6_offset_d = tl.arange(0, 256)
    copy6_offset_hidden = tl.expand_dims(copy6_offset_d, 0)
    copy6_x = tl.broadcast_to(hidden_state_ptr, (1, 256))
    copy6_residual = tl.broadcast_to(residual_ptr, (1, 256))
    copy6_0 = tl.broadcast_to(add_output_ptr, (1, 256))
    copy6_w = tl.broadcast_to(weight_ptr, (256,))
    copy6_w_3 = (copy6_w + copy6_offset_d)
    copy6_x_fp32 = tl.broadcast_to(variance_epsilon, (1, 1))
    copy6_1 = tl.broadcast_to(norm_output_ptr, (1, 256))
    for copy6_row_start in tl.range(copy6_start_batch, copy6_end_batch_2, copy6_c1_i32):
        copy6_offset_hidden_4 = copy6_row_start * hidden_state_stride_bs
        copy6_offset_hidden_5 = tl.broadcast_to(copy6_offset_hidden_4, (1, 256))
        copy6_offset_hidden_6 = copy6_offset_hidden_5 + copy6_offset_hidden
        copy6_mask_hidden = copy6_row_start < copy6_c1_i32
        copy6_x_7 = (copy6_x + copy6_offset_hidden_6)
        copy6_x_8 = tl.broadcast_to(copy6_mask_hidden, (1, 256))
        copy6_x_9 = tl.load(copy6_x_7, mask=copy6_x_8, other=copy6_cst)
        copy6_residual_10 = (copy6_residual + copy6_offset_hidden_6)
        copy6_residual_11 = tl.load(copy6_residual_10, mask=copy6_x_8, other=copy6_cst)
        copy6_add_val = copy6_x_9 + copy6_residual_11
        copy6_2 = (copy6_0 + copy6_offset_hidden_6)
        tl.store(copy6_2, copy6_add_val, mask=copy6_x_8)
        copy6_x_fp32_12 = copy6_add_val.to(tl.float32)
        copy6_w_13 = tl.load(copy6_w_3)
        copy6_w_14 = copy6_w_13.to(tl.float32)
        copy6_variance = copy6_x_fp32_12 * copy6_x_fp32_12
        copy6_variance_15 = tl.sum(copy6_variance, axis=1)
        copy6_variance_16 = copy6_variance_15 / copy6_cst_1
        copy6_x_fp32_17 = tl.expand_dims(copy6_variance_16, 1)
        copy6_x_fp32_18 = copy6_x_fp32_17 + copy6_x_fp32
        copy6_x_fp32_19 = tl.rsqrt(copy6_x_fp32_18)
        copy6_x_fp32_20 = tl.broadcast_to(copy6_x_fp32_19, (1, 256))
        copy6_x_fp32_21 = copy6_x_fp32_12 * copy6_x_fp32_20
        copy6_x_fp32_22 = copy6_w_14 + copy6_cst_0
        copy6_x_fp32_23 = tl.expand_dims(copy6_x_fp32_22, 0)
        copy6_x_fp32_24 = copy6_x_fp32_21 * copy6_x_fp32_23
        copy6_output = copy6_x_fp32_24.to(tl.float16)
        copy6_3 = (copy6_1 + copy6_offset_hidden_6)
        tl.store(copy6_3, copy6_output, mask=copy6_x_8)
    j7 = tl.full((), 7, tl.int32)
    copy7_cst = tl.full((1, 256), 0.000000e+00, tl.float16)
    copy7_cst_0 = tl.full((256,), 1.000000e+00, tl.float32)
    copy7_cst_1 = tl.full((1,), 2.560000e+02, tl.float32)
    copy7_c1_i32 = tl.full((), 1, tl.int32)
    copy7_core_id = first + j7
    copy7_core_num = logicalN + j0
    copy7_batch_per_core = copy7_core_num // copy7_core_num
    copy7_start_batch = copy7_core_id * copy7_batch_per_core
    copy7_end_batch = copy7_start_batch + copy7_batch_per_core
    copy7_end_batch_2 = tl.minimum(copy7_end_batch, copy7_c1_i32)
    copy7_offset_d = tl.arange(0, 256)
    copy7_offset_hidden = tl.expand_dims(copy7_offset_d, 0)
    copy7_x = tl.broadcast_to(hidden_state_ptr, (1, 256))
    copy7_residual = tl.broadcast_to(residual_ptr, (1, 256))
    copy7_0 = tl.broadcast_to(add_output_ptr, (1, 256))
    copy7_w = tl.broadcast_to(weight_ptr, (256,))
    copy7_w_3 = (copy7_w + copy7_offset_d)
    copy7_x_fp32 = tl.broadcast_to(variance_epsilon, (1, 1))
    copy7_1 = tl.broadcast_to(norm_output_ptr, (1, 256))
    for copy7_row_start in tl.range(copy7_start_batch, copy7_end_batch_2, copy7_c1_i32):
        copy7_offset_hidden_4 = copy7_row_start * hidden_state_stride_bs
        copy7_offset_hidden_5 = tl.broadcast_to(copy7_offset_hidden_4, (1, 256))
        copy7_offset_hidden_6 = copy7_offset_hidden_5 + copy7_offset_hidden
        copy7_mask_hidden = copy7_row_start < copy7_c1_i32
        copy7_x_7 = (copy7_x + copy7_offset_hidden_6)
        copy7_x_8 = tl.broadcast_to(copy7_mask_hidden, (1, 256))
        copy7_x_9 = tl.load(copy7_x_7, mask=copy7_x_8, other=copy7_cst)
        copy7_residual_10 = (copy7_residual + copy7_offset_hidden_6)
        copy7_residual_11 = tl.load(copy7_residual_10, mask=copy7_x_8, other=copy7_cst)
        copy7_add_val = copy7_x_9 + copy7_residual_11
        copy7_2 = (copy7_0 + copy7_offset_hidden_6)
        tl.store(copy7_2, copy7_add_val, mask=copy7_x_8)
        copy7_x_fp32_12 = copy7_add_val.to(tl.float32)
        copy7_w_13 = tl.load(copy7_w_3)
        copy7_w_14 = copy7_w_13.to(tl.float32)
        copy7_variance = copy7_x_fp32_12 * copy7_x_fp32_12
        copy7_variance_15 = tl.sum(copy7_variance, axis=1)
        copy7_variance_16 = copy7_variance_15 / copy7_cst_1
        copy7_x_fp32_17 = tl.expand_dims(copy7_variance_16, 1)
        copy7_x_fp32_18 = copy7_x_fp32_17 + copy7_x_fp32
        copy7_x_fp32_19 = tl.rsqrt(copy7_x_fp32_18)
        copy7_x_fp32_20 = tl.broadcast_to(copy7_x_fp32_19, (1, 256))
        copy7_x_fp32_21 = copy7_x_fp32_12 * copy7_x_fp32_20
        copy7_x_fp32_22 = copy7_w_14 + copy7_cst_0
        copy7_x_fp32_23 = tl.expand_dims(copy7_x_fp32_22, 0)
        copy7_x_fp32_24 = copy7_x_fp32_21 * copy7_x_fp32_23
        copy7_output = copy7_x_fp32_24.to(tl.float16)
        copy7_3 = (copy7_1 + copy7_offset_hidden_6)
        tl.store(copy7_3, copy7_output, mask=copy7_x_8)
    return
