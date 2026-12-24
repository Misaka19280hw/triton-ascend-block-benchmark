"""Reconstructed from merged.ttir for sg031.

Specialized to spec.json and physical grid (7, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 6bf0a2487bb4af30b1381891dbeabf12ab1383b5cac6e5c7827c3f43aca1050a
"""
import triton
import triton.language as tl


@triton.jit
def add_rmsnorm_bias_kernel(
    input_ptr,
    residual_ptr,
    norm_weight_ptr,
    norm_bias_ptr,
    quant_scale_ptr,
    quant_offset_ptr,
    output_ptr,
    output2_ptr,
    batch_size,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    COL_BLOCK_SIZE: tl.constexpr,
    SCALE: tl.constexpr,
):
    cst = tl.full((), 1.000000e+00, tl.float32)
    cst_0 = tl.full((), 9.99999997E-7, tl.float32)
    cst_1 = tl.full((), 1.280000e+02, tl.float32)
    cst_2 = tl.full((8, 128), 0.000000e+00, tl.float32)
    valid_mask = tl.full((8, 128), 128, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    mPid = tl.program_id(0)
    mFactor = tl.full((), 8, tl.int32)
    row_start = mPid * mFactor
    mCount = tl.num_programs(0)
    row_step = mCount * mFactor
    mC = tl.arange(0, 128)
    mC1 = tl.expand_dims(mC, 0)
    cols = tl.broadcast_to(mC1, (8, 128))
    mLanes = tl.arange(0, 8)
    mWidth = tl.full((8,), 128, tl.int32)
    mBase = mLanes * mWidth
    mBase1 = tl.expand_dims(mBase, 1)
    mBase2 = tl.broadcast_to(mBase1, (8, 128))
    mCols = mBase2 + cols
    valid_mask_3 = cols < valid_mask
    norm_weight_values = tl.broadcast_to(norm_weight_ptr, (8, 128))
    norm_weight_values_4 = (norm_weight_values + cols)
    norm_weight_values_5 = tl.load(norm_weight_values_4, mask=valid_mask_3, other=cst_2)
    input_offsets = row_start * c128_i32
    input_offsets_6 = tl.broadcast_to(input_offsets, (8, 128))
    input_offsets_7 = input_offsets_6 + mCols
    buffered_values = tl.broadcast_to(input_ptr, (8, 128))
    buffered_values_8 = tl.broadcast_to(residual_ptr, (8, 128))
    v0 = tl.broadcast_to(output2_ptr, (8, 128))
    norm_bias_values = tl.broadcast_to(norm_bias_ptr, (8, 128))
    norm_bias_values_9 = (norm_bias_values + cols)
    v1 = tl.broadcast_to(output_ptr, (8, 128))
    input_offsets_10 = row_step * c128_i32
    input_offsets_11 = tl.broadcast_to(input_offsets_10, (8, 128))
    mcst_0 = tl.broadcast_to(cst_0, (8,))
    mcst_1 = tl.broadcast_to(cst_1, (8,))
    mOne = tl.broadcast_to(cst, (8,))
    input_offsets_13 = input_offsets_7
    for i in tl.range(row_start, batch_size, row_step):
        buffered_values_14 = (buffered_values + input_offsets_13)
        buffered_values_15 = tl.load(buffered_values_14, mask=valid_mask_3, other=cst_2)
        buffered_values_16 = (buffered_values_8 + input_offsets_13)
        buffered_values_17 = tl.load(buffered_values_16, mask=valid_mask_3, other=cst_2)
        buffered_values_18 = buffered_values_15 + buffered_values_17
        v2 = (v0 + input_offsets_13)
        tl.store(v2, buffered_values_18, mask=valid_mask_3)
        squares = buffered_values_18 * buffered_values_18
        variance = tl.reshape(squares, (8, 128), can_reorder=True)
        variance_19 = tl.sum(variance, axis=1)
        variance_20 = variance_19 / mcst_1
        reciprocal_std = variance_20 + mcst_0
        reciprocal_std_21 = tl.sqrt(reciprocal_std)
        reciprocal_std_22 = mOne / reciprocal_std_21
        mbuffered_values_23_tmp = tl.expand_dims(reciprocal_std_22, 1)
        buffered_values_23 = tl.broadcast_to(mbuffered_values_23_tmp, (8, 128))
        buffered_values_24 = buffered_values_18 * buffered_values_23
        buffered_values_25 = buffered_values_24 * norm_weight_values_5
        norm_bias_values_26 = tl.load(norm_bias_values_9, mask=valid_mask_3, other=cst_2)
        buffered_values_27 = buffered_values_25 + norm_bias_values_26
        v3 = (v1 + input_offsets_13)
        tl.store(v3, buffered_values_27, mask=valid_mask_3)
        input_offsets_28 = input_offsets_13 + input_offsets_11
        input_offsets_13 = input_offsets_28
    input_offsets_12 = input_offsets_13
    return
