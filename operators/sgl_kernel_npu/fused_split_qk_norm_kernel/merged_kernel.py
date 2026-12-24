"""Reconstructed from merged.ttir for qk4096.

Specialized to spec.json and physical grid (512, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 1e52a8e9b76d2a8a524458d66b363c4fc8d221bbd2e995f6d78cf5e84408aab1
"""
import triton
import triton.language as tl


@triton.jit
def fused_split_qk_norm_kernel(
    fused_ptr,
    q_lora_ptr,
    k_nope_ptr,
    k_pe_ptr,
    q_rms_w_ptr,
    q_rms_b_ptr,
    k_rms_w_ptr,
    k_rms_b_ptr,
    total_hidden: tl.constexpr,
    q_lora_rank: tl.constexpr,
    kv_lora_rank: tl.constexpr,
    qk_rope_dim: tl.constexpr,
    eps: tl.constexpr,
    Q_HAS_BIAS: tl.constexpr,
    K_HAS_BIAS: tl.constexpr,
):
    k_pe = tl.full((64,), 0.000000e+00, tl.bfloat16)
    pe_base = tl.full((), 1024, tl.int32)
    cst = tl.full((512,), 0.000000e+00, tl.bfloat16)
    cst_0 = tl.full((64,), 64, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    cst_1 = tl.full((), 9.99999997E-7, tl.float32)
    cst_2 = tl.full((), 5.120000e+02, tl.float32)
    cst_3 = tl.full((512,), 512, tl.int32)
    c512_i32 = tl.full((), 512, tl.int32)
    c1088_i32 = tl.full((), 1088, tl.int32)
    group = tl.program_id(0)
    factor = tl.full((), 8, tl.int32)
    pid = group * factor
    lane = tl.arange(0, 8)
    x_stride = tl.broadcast_to(c1088_i32, (8,))
    x_offsets = lane * x_stride
    x_offsets_expanded = tl.expand_dims(x_offsets, 1)
    x_offsets_wide = tl.broadcast_to(x_offsets_expanded, (8, 512))
    y_stride = tl.broadcast_to(c512_i32, (8,))
    y_offsets = lane * y_stride
    y_offsets_expanded = tl.expand_dims(y_offsets, 1)
    y_offsets_wide = tl.broadcast_to(y_offsets_expanded, (8, 512))
    p_stride = tl.broadcast_to(c1088_i32, (8,))
    p_offsets = lane * p_stride
    p_offsets_expanded = tl.expand_dims(p_offsets, 1)
    p_offsets_wide = tl.broadcast_to(p_offsets_expanded, (8, 64))
    z_stride = tl.broadcast_to(c64_i32, (8,))
    z_offsets = lane * z_stride
    z_offsets_expanded = tl.expand_dims(z_offsets, 1)
    z_offsets_wide = tl.broadcast_to(z_offsets_expanded, (8, 64))
    base = pid * c1088_i32
    q_offs = tl.arange(0, 512)
    q = q_offs < cst_3
    q_offs_expanded = tl.expand_dims(q_offs, 0)
    q_offs_wide = tl.broadcast_to(q_offs_expanded, (8, 512))
    q_expanded = tl.expand_dims(q, 0)
    q_wide = tl.broadcast_to(q_expanded, (8, 512))
    cst_expanded = tl.expand_dims(cst, 0)
    cst_wide = tl.broadcast_to(cst_expanded, (8, 512))
    den = tl.broadcast_to(cst_2, (8,))
    eps_ = tl.broadcast_to(cst_1, (8,))
    x_idx = x_offsets_wide + q_offs_wide
    y_idx = y_offsets_wide + q_offs_wide
    q_4 = (fused_ptr + base)
    q_5 = tl.broadcast_to(q_4, (8, 512))
    q_6 = (q_5 + x_idx)
    q_7 = tl.load(q_6, mask=q_wide, other=cst_wide)
    q_8 = q_7.to(tl.float32)
    q_var = q_8 * q_8
    q_var_9 = tl.sum(q_var, axis=1)
    q_var_10 = q_var_9 / den
    q_rstd = q_var_10 + eps_
    q_rstd_11 = tl.rsqrt(q_rstd)
    qw = tl.broadcast_to(q_rms_w_ptr, (512,))
    qw_12 = (qw + q_offs)
    qw_13 = tl.load(qw_12, mask=q, other=cst)
    q_rstd_11_expanded = tl.expand_dims(q_rstd_11, 1)
    q_14 = tl.broadcast_to(q_rstd_11_expanded, (8, 512))
    q_15 = q_8 * q_14
    q_16 = qw_13.to(tl.float32)
    q_16_expanded = tl.expand_dims(q_16, 0)
    q_16_wide = tl.broadcast_to(q_16_expanded, (8, 512))
    q_17 = q_15 * q_16_wide
    qb = tl.broadcast_to(q_rms_b_ptr, (512,))
    qb_18 = (qb + q_offs)
    qb_19 = tl.load(qb_18, mask=q, other=cst)
    q_20 = qb_19.to(tl.float32)
    q_20_expanded = tl.expand_dims(q_20, 0)
    q_20_wide = tl.broadcast_to(q_20_expanded, (8, 512))
    q_21 = q_17 + q_20_wide
    v0 = pid * c512_i32
    v1 = (q_lora_ptr + v0)
    v2 = tl.broadcast_to(v1, (8, 512))
    v3 = (v2 + y_idx)
    v4 = q_21.to(tl.bfloat16)
    tl.store(v3, v4, mask=q_wide)
    k_base = base + c512_i32
    k = (fused_ptr + k_base)
    k_22 = tl.broadcast_to(k, (8, 512))
    k_23 = (k_22 + x_idx)
    k_24 = tl.load(k_23, mask=q_wide, other=cst_wide)
    k_25 = k_24.to(tl.float32)
    k_var = k_25 * k_25
    k_var_26 = tl.sum(k_var, axis=1)
    k_var_27 = k_var_26 / den
    k_rstd = k_var_27 + eps_
    k_rstd_28 = tl.rsqrt(k_rstd)
    kw = tl.broadcast_to(k_rms_w_ptr, (512,))
    kw_29 = (kw + q_offs)
    kw_30 = tl.load(kw_29, mask=q, other=cst)
    k_rstd_28_expanded = tl.expand_dims(k_rstd_28, 1)
    k_31 = tl.broadcast_to(k_rstd_28_expanded, (8, 512))
    k_32 = k_25 * k_31
    k_33 = kw_30.to(tl.float32)
    k_33_expanded = tl.expand_dims(k_33, 0)
    k_33_wide = tl.broadcast_to(k_33_expanded, (8, 512))
    k_34 = k_32 * k_33_wide
    kb = tl.broadcast_to(k_rms_b_ptr, (512,))
    kb_35 = (kb + q_offs)
    kb_36 = tl.load(kb_35, mask=q, other=cst)
    k_37 = kb_36.to(tl.float32)
    k_37_expanded = tl.expand_dims(k_37, 0)
    k_37_wide = tl.broadcast_to(k_37_expanded, (8, 512))
    k_38 = k_34 + k_37_wide
    v5 = (k_nope_ptr + v0)
    v6 = tl.broadcast_to(v5, (8, 512))
    v7 = (v6 + y_idx)
    v8 = k_38.to(tl.bfloat16)
    tl.store(v7, v8, mask=q_wide)
    pe_offs = tl.arange(0, 64)
    pe_base_39 = base + pe_base
    k_pe_40 = pe_offs < cst_0
    pe_offs_expanded = tl.expand_dims(pe_offs, 0)
    pe_offs_wide = tl.broadcast_to(pe_offs_expanded, (8, 64))
    k_pe_40_expanded = tl.expand_dims(k_pe_40, 0)
    k_pe_40_wide = tl.broadcast_to(k_pe_40_expanded, (8, 64))
    k_pe_expanded = tl.expand_dims(k_pe, 0)
    k_pe_wide = tl.broadcast_to(k_pe_expanded, (8, 64))
    p_idx = p_offsets_wide + pe_offs_wide
    z_idx = z_offsets_wide + pe_offs_wide
    k_pe_41 = (fused_ptr + pe_base_39)
    k_pe_42 = tl.broadcast_to(k_pe_41, (8, 64))
    k_pe_43 = (k_pe_42 + p_idx)
    k_pe_44 = tl.load(k_pe_43, mask=k_pe_40_wide, other=k_pe_wide)
    v9 = pid * c64_i32
    v10 = (k_pe_ptr + v9)
    v11 = tl.broadcast_to(v10, (8, 64))
    v12 = (v11 + z_idx)
    tl.store(v12, k_pe_44, mask=k_pe_40_wide)
    return
