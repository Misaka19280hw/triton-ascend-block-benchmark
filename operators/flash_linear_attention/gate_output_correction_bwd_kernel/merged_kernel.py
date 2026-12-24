"""Reconstructed from merged.ttir for gc120.

Specialized to spec.json and physical grid (2, 32, 16).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 3a9d0a3d784376c4d501c17cd28afd8062cc84efefd992181403c73b9be80071
"""
import triton
import triton.language as tl


@triton.jit
def gate_output_correction_bwd_kernel(
    grad_output_ptr,
    o_ptr,
    r_ptr,
    k_ptr,
    r_k_ptr,
    v_ptr,
    g_ptr,
    grad_o_ptr,
    grad_r_ptr,
    grad_k_ptr,
    grad_r_k_intermediate_ptr,
    grad_v_ptr,
    grad_g_ptr,
    r_b_stride,
    r_t_stride,
    r_h_stride,
    o_b_stride,
    o_t_stride,
    r_k_h_stride,
    T,
    T_OFFSET,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
    BT: tl.constexpr,
):
    vec_r_k = tl.full((1, 64), 0.000000e+00, tl.float32)
    cst = tl.full((32, 64), 0.000000e+00, tl.float32)
    mask_d = tl.full((1, 64), 64, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    v0 = tl.program_id(0)
    adjRoot = tl.program_id(1)
    adjFactor = tl.full((), 8, tl.int32)
    v1 = adjRoot * adjFactor
    pid_h = tl.program_id(2)
    t_local = v1 * c4_i32
    t_local_0 = tl.arange(0, 32)
    t_local_1 = tl.expand_dims(t_local_0, 1)
    t_local_2 = tl.broadcast_to(t_local, (32, 1))
    t_local_3 = t_local_2 + t_local_1
    t_idx = tl.broadcast_to(T_OFFSET, (32, 1))
    t_idx_4 = t_idx + t_local_3
    mask_t = tl.broadcast_to(T, (32, 1))
    mask_t_5 = t_local_3 < mask_t
    d_idx = tl.arange(0, 64)
    d_idx_6 = tl.expand_dims(d_idx, 0)
    mask_d_7 = d_idx_6 < mask_d
    mask = tl.broadcast_to(mask_t_5, (32, 64))
    mask_8 = tl.broadcast_to(mask_d_7, (32, 64))
    mask_9 = mask & mask_8
    rkv_offset = v0 * r_b_stride
    rkv_offset_10 = tl.broadcast_to(r_t_stride, (32, 1))
    rkv_offset_11 = t_idx_4 * rkv_offset_10
    rkv_offset_12 = tl.broadcast_to(rkv_offset, (32, 1))
    rkv_offset_13 = rkv_offset_12 + rkv_offset_11
    rkv_offset_14 = pid_h * r_h_stride
    rkv_offset_15 = tl.broadcast_to(rkv_offset_14, (32, 1))
    rkv_offset_16 = rkv_offset_13 + rkv_offset_15
    vec_r = tl.broadcast_to(r_ptr, (32, 1))
    vec_r_17 = (vec_r + rkv_offset_16)
    vec_r_18 = tl.broadcast_to(vec_r_17, (32, 64))
    vec_r_19 = tl.broadcast_to(d_idx_6, (32, 64))
    vec_r_20 = (vec_r_18 + vec_r_19)
    vec_r_21 = tl.load(vec_r_20, mask=mask_9, other=cst)
    vec_k = tl.broadcast_to(k_ptr, (32, 1))
    vec_k_22 = (vec_k + rkv_offset_16)
    vec_k_23 = tl.broadcast_to(vec_k_22, (32, 64))
    vec_k_24 = (vec_k_23 + vec_r_19)
    vec_k_25 = tl.load(vec_k_24, mask=mask_9, other=cst)
    vec_v = tl.broadcast_to(v_ptr, (32, 1))
    vec_v_26 = (vec_v + rkv_offset_16)
    vec_v_27 = tl.broadcast_to(vec_v_26, (32, 64))
    vec_v_28 = (vec_v_27 + vec_r_19)
    vec_v_29 = tl.load(vec_v_28, mask=mask_9, other=cst)
    og_offset = v0 * o_b_stride
    og_offset_30 = tl.broadcast_to(o_t_stride, (32, 1))
    og_offset_31 = t_idx_4 * og_offset_30
    og_offset_32 = tl.broadcast_to(og_offset, (32, 1))
    og_offset_33 = og_offset_32 + og_offset_31
    og_offset_34 = pid_h * c64_i32
    og_offset_35 = tl.broadcast_to(og_offset_34, (32, 1))
    og_offset_36 = og_offset_33 + og_offset_35
    vec_o = tl.broadcast_to(o_ptr, (32, 1))
    vec_o_37 = (vec_o + og_offset_36)
    vec_o_38 = tl.broadcast_to(vec_o_37, (32, 64))
    vec_o_39 = (vec_o_38 + vec_r_19)
    vec_o_40 = tl.load(vec_o_39, mask=mask_9, other=cst)
    vec_g = tl.broadcast_to(g_ptr, (32, 1))
    vec_g_41 = (vec_g + og_offset_36)
    vec_g_42 = tl.broadcast_to(vec_g_41, (32, 64))
    vec_g_43 = (vec_g_42 + vec_r_19)
    vec_g_44 = tl.load(vec_g_43, mask=mask_9, other=cst)
    vec_grad_output = tl.broadcast_to(grad_output_ptr, (32, 1))
    vec_grad_output_45 = (vec_grad_output + og_offset_36)
    vec_grad_output_46 = tl.broadcast_to(vec_grad_output_45, (32, 64))
    vec_grad_output_47 = (vec_grad_output_46 + vec_r_19)
    vec_grad_output_48 = tl.load(vec_grad_output_47, mask=mask_9, other=cst)
    offset_rk_h = pid_h * r_k_h_stride
    vec_r_k_49 = (r_k_ptr + offset_rk_h)
    vec_r_k_50 = tl.broadcast_to(vec_r_k_49, (1, 64))
    vec_r_k_51 = (vec_r_k_50 + d_idx_6)
    vec_r_k_52 = tl.load(vec_r_k_51, mask=mask_d_7, other=vec_r_k)
    prod_r_k_rk = vec_r_21 * vec_k_25
    prod_r_k_rk_53 = tl.broadcast_to(vec_r_k_52, (32, 64))
    prod_r_k_rk_54 = prod_r_k_rk * prod_r_k_rk_53
    corr_scalar = tl.sum(prod_r_k_rk_54, axis=1)
    corr_vec = tl.expand_dims(corr_scalar, 1)
    corr_vec_55 = tl.broadcast_to(corr_vec, (32, 64))
    corr_vec_56 = corr_vec_55 * vec_v_29
    gated_input = vec_o_40 + corr_vec_56
    vec_grad_g = vec_grad_output_48 * gated_input
    vec_grad_gate = vec_grad_output_48 * vec_g_44
    vec_grad_v = vec_grad_gate * corr_vec_55
    grad_corr_s = vec_grad_gate * vec_v_29
    grad_corr_s_57 = tl.sum(grad_corr_s, axis=1)
    grad_corr_s_58 = tl.expand_dims(grad_corr_s_57, 1)
    vec_grad_r = tl.broadcast_to(grad_corr_s_58, (32, 64))
    vec_grad_r_59 = vec_grad_r * vec_k_25
    vec_grad_r_60 = vec_grad_r_59 * prod_r_k_rk_53
    vec_grad_k = vec_grad_r * vec_r_21
    vec_grad_k_61 = vec_grad_k * prod_r_k_rk_53
    local_grad_rk = vec_grad_k * vec_k_25
    v2 = tl.broadcast_to(grad_o_ptr, (32, 1))
    v3 = (v2 + og_offset_36)
    v4 = tl.broadcast_to(v3, (32, 64))
    v5 = (v4 + vec_r_19)
    tl.store(v5, vec_grad_gate, mask=mask_9)
    v6 = tl.broadcast_to(grad_g_ptr, (32, 1))
    v7 = (v6 + og_offset_36)
    v8 = tl.broadcast_to(v7, (32, 64))
    v9 = (v8 + vec_r_19)
    tl.store(v9, vec_grad_g, mask=mask_9)
    v10 = tl.broadcast_to(grad_r_ptr, (32, 1))
    v11 = (v10 + rkv_offset_16)
    v12 = tl.broadcast_to(v11, (32, 64))
    v13 = (v12 + vec_r_19)
    tl.store(v13, vec_grad_r_60, mask=mask_9)
    v14 = tl.broadcast_to(grad_k_ptr, (32, 1))
    v15 = (v14 + rkv_offset_16)
    v16 = tl.broadcast_to(v15, (32, 64))
    v17 = (v16 + vec_r_19)
    tl.store(v17, vec_grad_k_61, mask=mask_9)
    v18 = tl.broadcast_to(grad_v_ptr, (32, 1))
    v19 = (v18 + rkv_offset_16)
    v20 = tl.broadcast_to(v19, (32, 64))
    v21 = (v20 + vec_r_19)
    tl.store(v21, vec_grad_v, mask=mask_9)
    v22 = tl.broadcast_to(grad_r_k_intermediate_ptr, (32, 1))
    v23 = (v22 + rkv_offset_16)
    v24 = tl.broadcast_to(v23, (32, 64))
    v25 = (v24 + vec_r_19)
    tl.store(v25, local_grad_rk, mask=mask_9)
    return
