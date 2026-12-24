# Extracted from TritonAscendTest/sgl-kernel-npu at 9b71a11897bc29322a1effd87c5d97eeac1eaa38
# python/sgl_kernel_npu/sgl_kernel_npu/norm/split_qkv_tp_rmsnorm_rope.py (definition line 77)
# Source excerpt only. Imports and enclosing module are omitted.

@triton.jit
def _apply_global_rmsnorm_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    rotary_dim: tl.constexpr,
    q_weight_ptr,
    k_weight_ptr,
    qk_global_var_ptr,
    eps: tl.constexpr,
    inv_tp_world: tl.constexpr,
    batch_size,
    q_cols: tl.constexpr,
    k_cols: tl.constexpr,
    q_num_heads,
    k_num_heads,
    head_dim: tl.constexpr,
    PAD_Q: tl.constexpr,
    PAD_K: tl.constexpr,
    PAD_QH: tl.constexpr,
    PAD_KH: tl.constexpr,
    PAD_HALF: tl.constexpr,
    Q_BLOCK_SIZE: tl.constexpr,
    KV_BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0)

    for idx in tl.range(pid, batch_size, num_programs):
        q_gv = tl.load(qk_global_var_ptr + idx * 2).to(tl.float32) * inv_tp_world
        k_gv = tl.load(qk_global_var_ptr + idx * 2 + 1).to(tl.float32) * inv_tp_world
        q_scale = 1.0 / tl.sqrt(q_gv + eps)
        k_scale = 1.0 / tl.sqrt(k_gv + eps)

        q_base = q_ptr + idx * q_cols
        for q_off in tl.static_range(0, PAD_Q, Q_BLOCK_SIZE):
            q_offsets = q_off + tl.arange(0, Q_BLOCK_SIZE)
            q_mask = q_offsets < q_cols
            q_vals = tl.load(q_base + q_offsets, mask=q_mask, other=0.0)
            q_weight = tl.load(q_weight_ptr + q_offsets, mask=q_mask, other=1.0).to(
                tl.float32
            )
            q_vals = (q_vals.to(tl.float32) * q_scale * q_weight).to(q_vals.dtype)
            tl.store(q_base + q_offsets, q_vals, mask=q_mask)

        k_base = k_ptr + idx * k_cols
        for k_off in tl.static_range(0, PAD_K, KV_BLOCK_SIZE):
            k_offsets = k_off + tl.arange(0, KV_BLOCK_SIZE)
            k_mask = k_offsets < k_cols
            k_vals = tl.load(k_base + k_offsets, mask=k_mask, other=0.0)
            k_weight = tl.load(k_weight_ptr + k_offsets, mask=k_mask, other=1.0).to(
                tl.float32
            )
            k_vals = (k_vals.to(tl.float32) * k_scale * k_weight).to(k_vals.dtype)
            tl.store(k_base + k_offsets, k_vals, mask=k_mask)

        half = rotary_dim // 2
        half_offsets = tl.arange(0, PAD_HALF)
        half_mask = half_offsets < half
        cos_row = tl.load(
            cos_ptr + idx * rotary_dim + half_offsets,
            mask=half_mask,
            other=0.0,
        ).to(tl.float32)
        sin_row = tl.load(
            sin_ptr + idx * rotary_dim + half_offsets,
            mask=half_mask,
            other=0.0,
        ).to(tl.float32)

        qh_offsets = tl.arange(0, PAD_QH)[:, None] * head_dim + half_offsets[None, :]
        qh_mask = (tl.arange(0, PAD_QH)[:, None] < q_num_heads) & half_mask[None, :]
        qh_offsets_2 = qh_offsets + half
        q1_raw = tl.load(q_base + qh_offsets, mask=qh_mask, other=0.0)
        q2_raw = tl.load(q_base + qh_offsets_2, mask=qh_mask, other=0.0)
        q1 = q1_raw.to(tl.float32)
        q2 = q2_raw.to(tl.float32)
        qn1 = q1 * cos_row[None, :] - q2 * sin_row[None, :]
        qn2 = q2 * cos_row[None, :] + q1 * sin_row[None, :]
        tl.store(q_base + qh_offsets, qn1.to(q1_raw.dtype), mask=qh_mask)
        tl.store(q_base + qh_offsets_2, qn2.to(q2_raw.dtype), mask=qh_mask)

        kh_offsets = tl.arange(0, PAD_KH)[:, None] * head_dim + half_offsets[None, :]
        kh_mask = (tl.arange(0, PAD_KH)[:, None] < k_num_heads) & half_mask[None, :]
        kh_offsets_2 = kh_offsets + half
        k1_raw = tl.load(k_base + kh_offsets, mask=kh_mask, other=0.0)
        k2_raw = tl.load(k_base + kh_offsets_2, mask=kh_mask, other=0.0)
        k1 = k1_raw.to(tl.float32)
        k2 = k2_raw.to(tl.float32)
        kn1 = k1 * cos_row[None, :] - k2 * sin_row[None, :]
        kn2 = k2 * cos_row[None, :] + k1 * sin_row[None, :]
        tl.store(k_base + kh_offsets, kn1.to(k1_raw.dtype), mask=kh_mask)
        tl.store(k_base + kh_offsets_2, kn2.to(k2_raw.dtype), mask=kh_mask)
