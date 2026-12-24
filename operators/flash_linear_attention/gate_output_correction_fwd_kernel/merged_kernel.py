"""Reconstructed from merged.ttir for gc121.

Specialized to spec.json and physical grid (2, 32, 16).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 c62d6c6a2d5996d97b8f8ad31781a004aa1bbbf92f555144ab4a71d5e6b4a92a
"""
import triton
import triton.language as tl


@triton.jit
def gate_output_correction_fwd_kernel(
    o_ptr,
    r_ptr,
    k_ptr,
    r_k_ptr,
    v_ptr,
    g_ptr,
    output_ptr,
    o_b_stride,
    o_t_stride,
    r_b_stride,
    r_t_stride,
    r_h_stride,
    v_b_stride,
    v_t_stride,
    v_h_stride,
    r_k_h_stride,
    T,
    T_OFFSET,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
    BT: tl.constexpr,
):
    cst = tl.full((32, 64), 0.000000e+00, tl.float32)
    vec_r_k = tl.full((1, 64), 0.000000e+00, tl.float32)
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
    offset_rk_h = pid_h * r_k_h_stride
    vec_r_k_10 = (r_k_ptr + offset_rk_h)
    vec_r_k_11 = tl.broadcast_to(vec_r_k_10, (1, 64))
    vec_r_k_12 = (vec_r_k_11 + d_idx_6)
    vec_r_k_13 = tl.load(vec_r_k_12, mask=mask_d_7, other=vec_r_k)
    offset_rh = v0 * r_b_stride
    offset_rh_14 = tl.broadcast_to(r_t_stride, (32, 1))
    offset_rh_15 = t_idx_4 * offset_rh_14
    offset_rh_16 = tl.broadcast_to(offset_rh, (32, 1))
    offset_rh_17 = offset_rh_16 + offset_rh_15
    offset_rh_18 = pid_h * r_h_stride
    offset_rh_19 = tl.broadcast_to(offset_rh_18, (32, 1))
    offset_rh_20 = offset_rh_17 + offset_rh_19
    offset_vh = v0 * v_b_stride
    offset_vh_21 = tl.broadcast_to(v_t_stride, (32, 1))
    offset_vh_22 = t_idx_4 * offset_vh_21
    offset_vh_23 = tl.broadcast_to(offset_vh, (32, 1))
    offset_vh_24 = offset_vh_23 + offset_vh_22
    offset_vh_25 = pid_h * v_h_stride
    offset_vh_26 = tl.broadcast_to(offset_vh_25, (32, 1))
    offset_vh_27 = offset_vh_24 + offset_vh_26
    vec_r = tl.broadcast_to(r_ptr, (32, 1))
    vec_r_28 = (vec_r + offset_rh_20)
    vec_r_29 = tl.broadcast_to(vec_r_28, (32, 64))
    vec_r_30 = tl.broadcast_to(d_idx_6, (32, 64))
    vec_r_31 = (vec_r_29 + vec_r_30)
    vec_r_32 = tl.load(vec_r_31, mask=mask_9, other=cst)
    vec_k = tl.broadcast_to(k_ptr, (32, 1))
    vec_k_33 = (vec_k + offset_rh_20)
    vec_k_34 = tl.broadcast_to(vec_k_33, (32, 64))
    vec_k_35 = (vec_k_34 + vec_r_30)
    vec_k_36 = tl.load(vec_k_35, mask=mask_9, other=cst)
    vec_v = tl.broadcast_to(v_ptr, (32, 1))
    vec_v_37 = (vec_v + offset_vh_27)
    vec_v_38 = tl.broadcast_to(vec_v_37, (32, 64))
    vec_v_39 = (vec_v_38 + vec_r_30)
    vec_v_40 = tl.load(vec_v_39, mask=mask_9, other=cst)
    correction = vec_r_32 * vec_k_36
    correction_41 = tl.broadcast_to(vec_r_k_13, (32, 64))
    correction_42 = correction * correction_41
    correction_43 = tl.sum(correction_42, axis=1)
    correction_44 = tl.expand_dims(correction_43, 1)
    correction_45 = tl.broadcast_to(correction_44, (32, 64))
    correction_46 = correction_45 * vec_v_40
    offset_o = v0 * o_b_stride
    offset_o_47 = tl.broadcast_to(o_t_stride, (32, 1))
    offset_o_48 = t_idx_4 * offset_o_47
    offset_o_49 = tl.broadcast_to(offset_o, (32, 1))
    offset_o_50 = offset_o_49 + offset_o_48
    offset_o_51 = pid_h * c64_i32
    offset_o_52 = tl.broadcast_to(offset_o_51, (32, 1))
    offset_o_53 = offset_o_50 + offset_o_52
    vec_o = tl.broadcast_to(o_ptr, (32, 1))
    vec_o_54 = (vec_o + offset_o_53)
    vec_o_55 = tl.broadcast_to(vec_o_54, (32, 64))
    vec_o_56 = (vec_o_55 + vec_r_30)
    vec_o_57 = tl.load(vec_o_56, mask=mask_9, other=cst)
    vec_g = tl.broadcast_to(g_ptr, (32, 1))
    vec_g_58 = (vec_g + offset_o_53)
    vec_g_59 = tl.broadcast_to(vec_g_58, (32, 64))
    vec_g_60 = (vec_g_59 + vec_r_30)
    vec_g_61 = tl.load(vec_g_60, mask=mask_9, other=cst)
    final_output = vec_o_57 + correction_46
    final_output_62 = final_output * vec_g_61
    v2 = tl.broadcast_to(output_ptr, (32, 1))
    v3 = (v2 + offset_o_53)
    v4 = tl.broadcast_to(v3, (32, 64))
    v5 = (v4 + vec_r_30)
    tl.store(v5, final_output_62, mask=mask_9)
    return
