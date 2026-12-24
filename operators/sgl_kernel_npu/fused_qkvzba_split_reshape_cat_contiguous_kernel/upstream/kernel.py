# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/utils.py
# Copied from https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/attention/fla/utils.py
# -*- coding: utf-8 -*-

# Extracted from TritonAscendTest/sgl-kernel-npu at 9b71a11897bc29322a1effd87c5d97eeac1eaa38
# python/sgl_kernel_npu/sgl_kernel_npu/fla/utils.py (definition line 465)
# Source excerpt only. Imports and enclosing module are omitted.

@triton.jit
def fused_qkvzba_split_reshape_cat_contiguous_kernel(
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
    BLOCK_SIZE_COL: tl.constexpr,
):
    vec_id = tl.program_id(0)

    TOTAL_Q: tl.constexpr = NUM_HEADS_QK * HEAD_QK
    TOTAL_K: tl.constexpr = NUM_HEADS_QK * HEAD_QK
    TOTAL_V: tl.constexpr = NUM_HEADS_V * HEAD_V

    row_start = vec_id * rows_per_vec
    row_end = tl.minimum(row_start + rows_per_vec, total_rows)
    row_offset = row_start

    iter_count = (row_end - row_start + ROWS_PER_ITER - 1) // ROWS_PER_ITER

    for _ in tl.range(iter_count):
        row_indices = tl.arange(0, ROWS_PER_ITER) + row_offset
        row_mask = row_indices < row_end

        for col_start in tl.static_range(0, TOTAL_Q, BLOCK_SIZE_COL):
            col_range = tl.arange(0, BLOCK_SIZE_COL) + col_start
            col_mask = col_range < TOTAL_Q
            combined_mask = row_mask[:, None] & col_mask[None, :]

            q_src = row_indices[:, None] * QKVZ_ROW_STRIDE + col_range[None, :]
            q_dst = row_indices[:, None] * QKV_ROW_STRIDE + col_range[None, :]

            q_data = tl.load(mixed_qkvz + q_src, mask=combined_mask)
            tl.store(mixed_qkv + q_dst, q_data, mask=combined_mask)

        for col_start in tl.static_range(0, TOTAL_K, BLOCK_SIZE_COL):
            col_range = tl.arange(0, BLOCK_SIZE_COL) + col_start
            col_mask = col_range < TOTAL_K
            combined_mask = row_mask[:, None] & col_mask[None, :]

            k_src = (
                row_indices[:, None] * QKVZ_ROW_STRIDE + TOTAL_Q + col_range[None, :]
            )
            k_dst = row_indices[:, None] * QKV_ROW_STRIDE + TOTAL_Q + col_range[None, :]

            k_data = tl.load(mixed_qkvz + k_src, mask=combined_mask)
            tl.store(mixed_qkv + k_dst, k_data, mask=combined_mask)

        for col_start in tl.static_range(0, TOTAL_V, BLOCK_SIZE_COL):
            col_range = tl.arange(0, BLOCK_SIZE_COL) + col_start
            col_mask = col_range < TOTAL_V
            combined_mask = row_mask[:, None] & col_mask[None, :]

            v_src = (
                row_indices[:, None] * QKVZ_ROW_STRIDE
                + TOTAL_Q
                + TOTAL_K
                + col_range[None, :]
            )
            v_dst = (
                row_indices[:, None] * QKV_ROW_STRIDE
                + TOTAL_Q
                + TOTAL_K
                + col_range[None, :]
            )

            v_data = tl.load(mixed_qkvz + v_src, mask=combined_mask)
            tl.store(mixed_qkv + v_dst, v_data, mask=combined_mask)

        for col_start in tl.static_range(0, TOTAL_V, BLOCK_SIZE_COL):
            col_range = tl.arange(0, BLOCK_SIZE_COL) + col_start
            col_mask = col_range < TOTAL_V
            combined_mask = row_mask[:, None] & col_mask[None, :]

            z_src = (
                row_indices[:, None] * QKVZ_ROW_STRIDE
                + TOTAL_Q
                + TOTAL_K
                + TOTAL_V
                + col_range[None, :]
            )
            z_dst = row_indices[:, None] * Z_ROW_STRIDE + col_range[None, :]

            z_data = tl.load(mixed_qkvz + z_src, mask=combined_mask)
            tl.store(z + z_dst, z_data, mask=combined_mask)

        ba_range = tl.arange(0, NUM_HEADS_V)
        b_src = row_indices[:, None] * BA_ROW_STRIDE + ba_range[None, :]
        b_dst = row_indices[:, None] * BA_OUT_ROW_STRIDE + ba_range[None, :]

        b_data = tl.load(mixed_ba + b_src, mask=row_mask[:, None])
        tl.store(b + b_dst, b_data, mask=row_mask[:, None])

        a_src = row_indices[:, None] * BA_ROW_STRIDE + NUM_HEADS_V + ba_range[None, :]
        a_data = tl.load(mixed_ba + a_src, mask=row_mask[:, None])
        tl.store(a + b_dst, a_data, mask=row_mask[:, None])

        row_offset += ROWS_PER_ITER
