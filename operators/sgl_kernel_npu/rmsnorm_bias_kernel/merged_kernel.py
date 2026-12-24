"""Reconstructed from merged.ttir for sg036.

Specialized to spec.json and physical grid (14, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 2e0030abefb8119d73b2ec84487d35d8a88324b2a65de6f1a4d60ba5698cb846
"""
import triton
import triton.language as tl


@triton.jit
def rmsnorm_bias_kernel(
    input_ptr,
    norm_weight_ptr,
    norm_bias_ptr,
    quant_scale_ptr,
    quant_offset_ptr,
    output_ptr,
    batch_size,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    COL_BLOCK_SIZE: tl.constexpr,
    SCALE: tl.constexpr,
):
    cst = tl.full((4, 1024), 0.000000e+00, tl.bfloat16)
    cst_0 = tl.full((), 1.000000e+00, tl.float32)
    cst_1 = tl.full((), 9.99999997E-7, tl.float32)
    cst_2 = tl.full((), 1.024000e+03, tl.float32)
    valid_mask = tl.full((4, 1024), 1024, tl.int32)
    c1024_i32 = tl.full((), 1024, tl.int32)
    mPid = tl.program_id(0)
    mFactor = tl.full((), 4, tl.int32)
    row_start = mPid * mFactor
    mCount = tl.num_programs(0)
    row_step = mCount * mFactor
    mC = tl.arange(0, 1024)
    mC1 = tl.expand_dims(mC, 0)
    cols = tl.broadcast_to(mC1, (4, 1024))
    mLanes = tl.arange(0, 4)
    mWidth = tl.full((4,), 1024, tl.int32)
    mBase = mLanes * mWidth
    mBase1 = tl.expand_dims(mBase, 1)
    mBase2 = tl.broadcast_to(mBase1, (4, 1024))
    mCols = mBase2 + cols
    valid_mask_3 = cols < valid_mask
    norm_weight_values = tl.broadcast_to(norm_weight_ptr, (4, 1024))
    norm_weight_values_4 = (norm_weight_values + cols)
    norm_weight_values_5 = tl.load(norm_weight_values_4, mask=valid_mask_3, other=cst)
    input_offsets = row_start * c1024_i32
    input_offsets_6 = tl.broadcast_to(input_offsets, (4, 1024))
    input_offsets_7 = input_offsets_6 + mCols
    buffered_values = tl.broadcast_to(input_ptr, (4, 1024))
    buffered_values_8 = norm_weight_values_5.to(tl.float32)
    norm_bias_values = tl.broadcast_to(norm_bias_ptr, (4, 1024))
    norm_bias_values_9 = (norm_bias_values + cols)
    v0 = tl.broadcast_to(output_ptr, (4, 1024))
    input_offsets_10 = row_step * c1024_i32
    input_offsets_11 = tl.broadcast_to(input_offsets_10, (4, 1024))
    mcst_0 = tl.broadcast_to(cst_0, (4,))
    mcst_1 = tl.broadcast_to(cst_1, (4,))
    mcst_2 = tl.broadcast_to(cst_2, (4,))
    input_offsets_13 = input_offsets_7
    for i in tl.range(row_start, batch_size, row_step):
        buffered_values_14 = (buffered_values + input_offsets_13)
        buffered_values_15 = tl.load(buffered_values_14, mask=valid_mask_3, other=cst)
        buffered_values_16 = buffered_values_15.to(tl.float32)
        squares = buffered_values_16 * buffered_values_16
        variance = tl.reshape(squares, (4, 1024), can_reorder=True)
        variance_17 = tl.sum(variance, axis=1)
        variance_18 = variance_17 / mcst_2
        reciprocal_std = variance_18 + mcst_1
        reciprocal_std_19 = tl.sqrt(reciprocal_std)
        reciprocal_std_20 = mcst_0 / reciprocal_std_19
        mbuffered_values_21_tmp = tl.expand_dims(reciprocal_std_20, 1)
        buffered_values_21 = tl.broadcast_to(mbuffered_values_21_tmp, (4, 1024))
        buffered_values_22 = buffered_values_16 * buffered_values_21
        buffered_values_23 = buffered_values_22 * buffered_values_8
        norm_bias_values_24 = tl.load(norm_bias_values_9, mask=valid_mask_3, other=cst)
        buffered_values_25 = norm_bias_values_24.to(tl.float32)
        buffered_values_26 = buffered_values_23 + buffered_values_25
        v1 = (v0 + input_offsets_13)
        v2 = buffered_values_26.to(tl.bfloat16)
        tl.store(v1, v2, mask=valid_mask_3)
        input_offsets_27 = input_offsets_13 + input_offsets_11
        input_offsets_13 = input_offsets_27
    input_offsets_12 = input_offsets_13
    return
