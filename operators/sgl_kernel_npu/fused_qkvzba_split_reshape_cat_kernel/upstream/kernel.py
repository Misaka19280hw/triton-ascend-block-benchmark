# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/utils.py
# Copied from https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/fla/utils.py
# -*- coding: utf-8 -*-

# Extracted from TritonAscendTest/sgl-kernel-npu at 9b71a11897bc29322a1effd87c5d97eeac1eaa38
# python/sgl_kernel_npu/sgl_kernel_npu/fla/utils.py (definition line 235)
# Source excerpt only. Imports and enclosing module are omitted.

@triton.jit(do_not_specialize=["total_rows", "rows_per_vec"])
def fused_qkvzba_split_reshape_cat_kernel(
    mixed_qkv,
    z,
    b,
    a,
    mixed_qkvz,
    mixed_ba,
    NUM_HEADS_QK: tl.constexpr,
    NUM_HEADS_V: tl.constexpr,
    HEAD_QK: tl.constexpr,
    HEAD_V: tl.constexpr,
    total_rows,
    rows_per_vec,
    QKVZ_ROW_STRIDE: tl.constexpr,
    BA_ROW_STRIDE: tl.constexpr,
    QKV_ROW_STRIDE: tl.constexpr,
    Z_ROW_STRIDE: tl.constexpr,
    BA_OUT_ROW_STRIDE: tl.constexpr,
    ROWS_PER_ITER: tl.constexpr,
):
    vec_id = tl.program_id(0)

    V_HEADS_PER_QK: tl.constexpr = NUM_HEADS_V // NUM_HEADS_QK
    V_DIM_PER_QK: tl.constexpr = V_HEADS_PER_QK * HEAD_V
    QKVZ_DIM_T: tl.constexpr = HEAD_QK * 2 + V_DIM_PER_QK * 2
    BA_DIM_T: tl.constexpr = V_HEADS_PER_QK * 2

    Q_TOTAL: tl.constexpr = NUM_HEADS_QK * HEAD_QK
    K_TOTAL: tl.constexpr = NUM_HEADS_QK * HEAD_QK

    row_start = vec_id * rows_per_vec
    row_end = min(row_start + rows_per_vec, total_rows)

    row_offset = row_start

    iter_count = (row_end - row_start + ROWS_PER_ITER - 1) // ROWS_PER_ITER

    for _ in tl.range(iter_count):
        row_indices = tl.arange(0, ROWS_PER_ITER) + row_offset
        row_mask = row_indices < row_end

        for head_id in tl.static_range(NUM_HEADS_QK):
            src_head_offset = head_id * QKVZ_DIM_T

            q_range = tl.arange(0, HEAD_QK)
            q_src = (
                row_indices[:, None] * QKVZ_ROW_STRIDE
                + src_head_offset
                + q_range[None, :]
            )
            q_dst = (
                row_indices[:, None] * QKV_ROW_STRIDE
                + head_id * HEAD_QK
                + q_range[None, :]
            )
            q_data = tl.load(mixed_qkvz + q_src, mask=row_mask[:, None])
            tl.store(mixed_qkv + q_dst, q_data, mask=row_mask[:, None])

            k_src = (
                row_indices[:, None] * QKVZ_ROW_STRIDE
                + src_head_offset
                + HEAD_QK
                + q_range[None, :]
            )
            k_dst = (
                row_indices[:, None] * QKV_ROW_STRIDE
                + Q_TOTAL
                + head_id * HEAD_QK
                + q_range[None, :]
            )
            k_data = tl.load(mixed_qkvz + k_src, mask=row_mask[:, None])
            tl.store(mixed_qkv + k_dst, k_data, mask=row_mask[:, None])

            v_range = tl.arange(0, V_DIM_PER_QK)
            v_src = (
                row_indices[:, None] * QKVZ_ROW_STRIDE
                + src_head_offset
                + HEAD_QK * 2
                + v_range[None, :]
            )
            v_dst = (
                row_indices[:, None] * QKV_ROW_STRIDE
                + Q_TOTAL
                + K_TOTAL
                + head_id * V_DIM_PER_QK
                + v_range[None, :]
            )
            v_data = tl.load(mixed_qkvz + v_src, mask=row_mask[:, None])
            tl.store(mixed_qkv + v_dst, v_data, mask=row_mask[:, None])

            z_src = (
                row_indices[:, None] * QKVZ_ROW_STRIDE
                + src_head_offset
                + HEAD_QK * 2
                + V_DIM_PER_QK
                + v_range[None, :]
            )
            z_dst = (
                row_indices[:, None] * Z_ROW_STRIDE
                + head_id * V_DIM_PER_QK
                + v_range[None, :]
            )
            z_data = tl.load(mixed_qkvz + z_src, mask=row_mask[:, None])
            tl.store(z + z_dst, z_data, mask=row_mask[:, None])

            b_range = tl.arange(0, V_HEADS_PER_QK)
            ba_head_offset = head_id * BA_DIM_T
            b_src = (
                row_indices[:, None] * BA_ROW_STRIDE + ba_head_offset + b_range[None, :]
            )
            b_dst = (
                row_indices[:, None] * BA_OUT_ROW_STRIDE
                + head_id * V_HEADS_PER_QK
                + b_range[None, :]
            )
            b_data = tl.load(mixed_ba + b_src, mask=row_mask[:, None])
            tl.store(b + b_dst, b_data, mask=row_mask[:, None])

            a_src = (
                row_indices[:, None] * BA_ROW_STRIDE
                + ba_head_offset
                + V_HEADS_PER_QK
                + b_range[None, :]
            )
            a_data = tl.load(mixed_ba + a_src, mask=row_mask[:, None])
            tl.store(a + b_dst, a_data, mask=row_mask[:, None])

        row_offset += ROWS_PER_ITER
