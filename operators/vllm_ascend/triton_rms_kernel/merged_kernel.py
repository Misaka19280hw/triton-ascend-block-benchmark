"""Reconstructed from merged.ttir for vl043_1x64_16_8_pid.

Specialized to spec.json and physical grid (7, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 82afa2b215cfa8a7c99b2c32fcf80cb0555cb4d02665252dd9a84db09011bce5
"""
import triton
import triton.language as tl


@triton.jit
def triton_rms_kernel(
    hidden_state_ptr,
    hidden_state_stride_bs,
    norm_output_ptr,
    variance_epsilon,
    TOTAL_BATCH: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    batch_per_core = tl.full((), 63, tl.int32)
    c2_i32 = tl.full((), 2, tl.int32)
    cst = tl.full((16,), 1.600000e+01, tl.float32)
    cst_0 = tl.full((16, 16), 0.000000e+00, tl.float32)
    cst_1 = tl.full((16,), 64, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    group = tl.program_id(0)
    groups = tl.num_programs(0)
    factor = tl.full((), 8, tl.int32)
    core_id = group * factor
    core_num = groups * factor
    batch_per_core_2 = core_num + batch_per_core
    batch_per_core_3 = batch_per_core_2 // core_num
    start_batch = core_id * batch_per_core_3
    end_batch = start_batch + batch_per_core_3
    end_batch_4 = tl.minimum(end_batch, c64_i32)
    offset_d = tl.arange(0, 16)
    offset_row = tl.arange(0, 16)
    offset_hidden = tl.broadcast_to(hidden_state_stride_bs, (16, 1))
    offset_hidden_5 = tl.expand_dims(offset_d, 0)
    offset_hidden_6 = tl.broadcast_to(offset_hidden_5, (16, 16))
    x = tl.broadcast_to(hidden_state_ptr, (16, 16))
    output = tl.broadcast_to(variance_epsilon, (16, 1))
    v0 = tl.broadcast_to(norm_output_ptr, (16, 16))
    for row_start in tl.range(start_batch, end_batch_4, c2_i32):
        offset_row_7 = tl.broadcast_to(row_start, (16,))
        offset_row_8 = offset_row_7 + offset_row
        mask_r = offset_row_8 < cst_1
        mask_row = tl.expand_dims(mask_r, 1)
        offset_hidden_9 = tl.expand_dims(offset_row_8, 1)
        offset_hidden_10 = offset_hidden_9 * offset_hidden
        offset_hidden_11 = tl.broadcast_to(offset_hidden_10, (16, 16))
        offset_hidden_12 = offset_hidden_11 + offset_hidden_6
        x_13 = (x + offset_hidden_12)
        x_14 = tl.broadcast_to(mask_row, (16, 16))
        x_15 = tl.load(x_13, mask=x_14, other=cst_0)
        variance = x_15 * x_15
        variance_16 = tl.sum(variance, axis=1)
        variance_17 = variance_16 / cst
        output_18 = tl.expand_dims(variance_17, 1)
        output_19 = output_18 + output
        output_20 = tl.rsqrt(output_19)
        output_21 = tl.broadcast_to(output_20, (16, 16))
        output_22 = x_15 * output_21
        v1 = (v0 + offset_hidden_12)
        tl.store(v1, output_22, mask=x_14)
    return
