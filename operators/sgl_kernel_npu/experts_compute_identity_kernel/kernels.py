# Extracted from TritonAscendTest/sgl-kernel-npu at 9b71a11897bc29322a1effd87c5d97eeac1eaa38
# python/sgl_kernel_npu/sgl_kernel_npu/moe/zero_experts_compute_identity.py (definition line 7)
# Standalone F1 adapter with benchmark-specific imports and dependencies.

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
    i_s = tl.program_id(0)

    idx_ptr = expert_indices_ptr + i_s * K + tl.arange(0, K)
    sca_ptr = expert_scales_ptr + i_s * K + tl.arange(0, K)

    idx = tl.load(idx_ptr)
    mask = idx >= num_experts
    scales = tl.load(sca_ptr, mask=mask, other=0.0)
    sum_scales = tl.sum(scales, axis=0)
    zero_tensor = tl.zeros([K], dtype=scales.dtype)
    identity_tensor = tl.full([K], identity_mask_value, dtype=tl.int32)
    mask_sum = tl.sum(~mask, axis=None)
    if mask_sum == 0:
        is_first_mask = tl.arange(0, K) == 0
        identity_tensor = tl.where(is_first_mask, 0, identity_tensor)

    for i_d in range(NBD):
        mask_d = (i_d * BD + tl.arange(0, BD)) < D
        hid_ptr = hidden_states_ptr + i_s * D + i_d * BD + tl.arange(0, BD)
        res_ptr = zero_result_ptr + i_s * D + i_d * BD + tl.arange(0, BD)

        hid = tl.load(hid_ptr, mask=mask_d)

        hid *= sum_scales

        tl.store(res_ptr, hid, mask=mask_d)

    tl.store(sca_ptr, zero_tensor, mask=mask)
    tl.store(idx_ptr, identity_tensor, mask=mask)
