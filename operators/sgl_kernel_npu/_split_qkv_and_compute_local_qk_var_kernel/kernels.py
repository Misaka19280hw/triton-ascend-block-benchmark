# Extracted from TritonAscendTest/sgl-kernel-npu at 9b71a11897bc29322a1effd87c5d97eeac1eaa38
# python/sgl_kernel_npu/sgl_kernel_npu/norm/split_qkv_tp_rmsnorm_rope.py (definition line 9)
# Standalone F1 adapter with benchmark-specific imports and dependencies.

import triton

import triton.language as tl

@triton.jit
def _split_qkv_and_compute_local_qk_var_kernel(
    input_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    qk_var_ptr,
    batch_size,
    q_cols: tl.constexpr,
    k_cols: tl.constexpr,
    PAD_Q: tl.constexpr,
    PAD_K: tl.constexpr,
    KV_BLOCK_SIZE: tl.constexpr,
    Q_BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0)
    input_row_stride = q_cols + 2 * k_cols

    for idx in tl.range(pid, batch_size, num_programs):
        input_base = input_ptr + idx * input_row_stride

        q_in_base = input_base
        q_out_base = q_out_ptr + idx * q_cols
        q_sum = tl.zeros((), dtype=tl.float32)
        q_comp = tl.zeros((), dtype=tl.float32)
        for q_off in tl.static_range(0, PAD_Q, Q_BLOCK_SIZE):
            q_offsets = q_off + tl.arange(0, Q_BLOCK_SIZE)
            q_mask = q_offsets < q_cols
            q_vals = tl.load(q_in_base + q_offsets, mask=q_mask, other=0.0)
            q_vals_f32 = q_vals.to(tl.float32)
            q_chunk = tl.sum(q_vals_f32 * q_vals_f32, axis=0)
            y = q_chunk - q_comp
            t = q_sum + y
            q_comp = (t - q_sum) - y
            q_sum = t
            tl.store(q_out_base + q_offsets, q_vals, mask=q_mask)
        q_var = q_sum / q_cols

        k_in_base = input_base + q_cols
        k_out_base = k_out_ptr + idx * k_cols
        k_sum = tl.zeros((), dtype=tl.float32)
        k_comp = tl.zeros((), dtype=tl.float32)
        for k_off in tl.static_range(0, PAD_K, KV_BLOCK_SIZE):
            k_offsets = k_off + tl.arange(0, KV_BLOCK_SIZE)
            k_mask = k_offsets < k_cols
            k_vals = tl.load(k_in_base + k_offsets, mask=k_mask, other=0.0)
            k_vals_f32 = k_vals.to(tl.float32)
            k_chunk = tl.sum(k_vals_f32 * k_vals_f32, axis=0)
            y = k_chunk - k_comp
            t = k_sum + y
            k_comp = (t - k_sum) - y
            k_sum = t
            tl.store(k_out_base + k_offsets, k_vals, mask=k_mask)
        k_var = k_sum / k_cols

        v_in_base = input_base + q_cols + k_cols
        v_out_base = v_out_ptr + idx * k_cols
        for v_off in tl.static_range(0, PAD_K, KV_BLOCK_SIZE):
            v_offsets = v_off + tl.arange(0, KV_BLOCK_SIZE)
            v_mask = v_offsets < k_cols
            v_vals = tl.load(v_in_base + v_offsets, mask=v_mask, other=0.0)
            tl.store(v_out_base + v_offsets, v_vals, mask=v_mask)

        tl.store(qk_var_ptr + idx * 2, q_var)
        tl.store(qk_var_ptr + idx * 2 + 1, k_var)
