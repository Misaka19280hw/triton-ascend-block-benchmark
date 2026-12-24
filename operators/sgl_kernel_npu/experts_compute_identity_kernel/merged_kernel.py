"""Reconstructed from merged.ttir for sg030_2048_128_8.

Specialized to spec.json and physical grid (256, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 38e49fa75a8f0208344b846f886cf926d5e5702724100166af17ff4cf7311a25
"""
import triton
import triton.language as tl


@triton.jit
def experts_compute_identity_kernel(
    expert_indices_ptr,
    expert_scales_ptr,
    hidden_states_ptr,
    zero_result_ptr,
    num_experts: tl.constexpr,
    D: tl.constexpr,
    NBD: tl.constexpr,
    BD: tl.constexpr,
    K: tl.constexpr,
    identity_mask_value: tl.constexpr,
):
    hid = tl.full((8, 128), 0.000000e+00, tl.bfloat16)
    cst = tl.full((8, 128), 128, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    cst_0 = tl.full((8, 8), 0, tl.int32)
    cst_1 = tl.full((8, 8), 0.000000e+00, tl.float32)
    mask = tl.full((8, 8), 64, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    physical = tl.program_id(0)
    factor = tl.full((), 8, tl.int32)
    i_s = physical * factor
    idx_ptr = i_s * c8_i32
    idx_ptr_2 = (expert_indices_ptr + idx_ptr)
    kall = tl.arange(0, 64)
    idx_ptr_3 = tl.reshape(kall, (8, 8))
    idx_ptr_4 = tl.broadcast_to(idx_ptr_2, (8, 8))
    idx_ptr_5 = (idx_ptr_4 + idx_ptr_3)
    sca_ptr = (expert_scales_ptr + idx_ptr)
    sca_ptr_6 = tl.broadcast_to(sca_ptr, (8, 8))
    sca_ptr_7 = (sca_ptr_6 + idx_ptr_3)
    idx = tl.load(idx_ptr_5)
    mask_8 = idx >= mask
    scales = tl.load(sca_ptr_7, mask=mask_8, other=cst_1)
    sum_scales = tl.sum(scales, axis=1)
    column = tl.arange(0, 128)
    columnE = tl.expand_dims(column, 0)
    mask_d = tl.broadcast_to(columnE, (8, 128))
    lanes = tl.arange(0, 8)
    stride = tl.broadcast_to(c128_i32, (8,))
    steps = lanes * stride
    stepsE = tl.expand_dims(steps, 1)
    stepsB = tl.broadcast_to(stepsE, (8, 128))
    offsets = stepsB + mask_d
    mask_d_9 = mask_d < cst
    hid_ptr = i_s * c128_i32
    hid_ptr_10 = (hidden_states_ptr + hid_ptr)
    hid_ptr_11 = tl.broadcast_to(hid_ptr_10, (8, 128))
    hid_ptr_12 = (hid_ptr_11 + offsets)
    res_ptr = (zero_result_ptr + hid_ptr)
    res_ptr_13 = tl.broadcast_to(res_ptr, (8, 128))
    res_ptr_14 = (res_ptr_13 + offsets)
    hid_15 = tl.load(hid_ptr_12, mask=mask_d_9, other=hid)
    hid_16 = hid_15.to(tl.float32)
    sumE = tl.expand_dims(sum_scales, 1)
    hid_17 = tl.broadcast_to(sumE, (8, 128))
    hid_18 = hid_16 * hid_17
    v0 = hid_18.to(tl.bfloat16)
    tl.store(res_ptr_14, v0, mask=mask_d_9)
    tl.store(sca_ptr_7, cst_1, mask=mask_8)
    tl.store(idx_ptr_5, cst_0, mask=mask_8)
    return
