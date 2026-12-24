"""Reconstructed from merged.ttir for lk037_1.

Specialized to spec.json and physical grid (512, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 b7d84efca01e79be9d30314b416b1372534281e79b88e8ae4577461f1e65b0fe
"""
import triton
import triton.language as tl


@triton.jit
def _fused_neighborhood_attention_av_kernel(
    Attn_ptr,
    V_ptr,
    Out_ptr,
    attn_batch_stride,
    attn_head_stride,
    attn_seq_stride,
    attn_seq2_stride,
    v_batch_stride,
    v_head_stride,
    v_seq_stride,
    v_dim_stride,
    out_batch_stride,
    out_head_stride,
    out_seq_stride,
    out_dim_stride,
    batch_size: tl.constexpr,
    num_heads: tl.constexpr,
    seq_len: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    num_stages: tl.constexpr,
    num_warps: tl.constexpr,
):
    cst = tl.full((16, 64), 0.000000e+00, tl.float32)
    cst_0 = tl.full((64, 64), 0.000000e+00, tl.float32)
    cst_1 = tl.full((1, 64), 64, tl.int32)
    cst_2 = tl.full((16, 64), 0.000000e+00, tl.float32)
    cst_3 = tl.full((16, 1), 16, tl.int32)
    cst_4 = tl.full((64,), 16, tl.int32)
    c16_i32 = tl.full((), 16, tl.int32)
    batch_head_id = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    batch_id = batch_head_id // c16_i32
    head_id = batch_head_id % c16_i32
    row_start = tile_m * c16_i32
    span = tl.full((), 64, tl.int32)
    columns = tl.arange(0, 64)
    col_start = tile_n * span
    row_offsets = tl.arange(0, 16)
    row_offsets_5 = tl.broadcast_to(row_start, (16,))
    row_offsets_6 = row_offsets_5 + row_offsets
    col_offsets = tl.broadcast_to(col_start, (64,))
    col_offsets_7 = col_offsets + columns
    k_offsets = tl.arange(0, 64)
    k_mask = k_offsets < cst_4
    attn_ptrs = batch_id * attn_batch_stride
    attn_ptrs_8 = (Attn_ptr + attn_ptrs)
    attn_ptrs_9 = head_id * attn_head_stride
    attn_ptrs_10 = (attn_ptrs_8 + attn_ptrs_9)
    attn_ptrs_11 = tl.expand_dims(row_offsets_6, 1)
    attn_ptrs_12 = tl.broadcast_to(attn_seq_stride, (16, 1))
    attn_ptrs_13 = attn_ptrs_11 * attn_ptrs_12
    attn_ptrs_14 = tl.broadcast_to(attn_ptrs_10, (16, 1))
    attn_ptrs_15 = (attn_ptrs_14 + attn_ptrs_13)
    attn_ptrs_16 = tl.expand_dims(k_offsets, 0)
    attn_ptrs_17 = tl.broadcast_to(attn_ptrs_15, (16, 64))
    attn_ptrs_18 = tl.broadcast_to(attn_ptrs_16, (16, 64))
    attn_ptrs_19 = (attn_ptrs_17 + attn_ptrs_18)
    attn_mask = attn_ptrs_11 < cst_3
    attn_mask_20 = tl.expand_dims(k_mask, 0)
    attn_mask_21 = tl.broadcast_to(attn_mask, (16, 64))
    attn_mask_22 = tl.broadcast_to(attn_mask_20, (16, 64))
    attn_mask_23 = attn_mask_21 & attn_mask_22
    attn_chunk = tl.load(attn_ptrs_19, mask=attn_mask_23, other=cst_2)
    v_ptrs = batch_id * v_batch_stride
    v_ptrs_24 = (V_ptr + v_ptrs)
    v_ptrs_25 = head_id * v_head_stride
    v_ptrs_26 = (v_ptrs_24 + v_ptrs_25)
    v_ptrs_27 = tl.expand_dims(k_offsets, 1)
    v_ptrs_28 = tl.broadcast_to(v_seq_stride, (64, 1))
    v_ptrs_29 = v_ptrs_27 * v_ptrs_28
    v_ptrs_30 = tl.broadcast_to(v_ptrs_26, (64, 1))
    v_ptrs_31 = (v_ptrs_30 + v_ptrs_29)
    v_ptrs_32 = tl.expand_dims(col_offsets_7, 0)
    v_ptrs_33 = tl.broadcast_to(v_ptrs_31, (64, 64))
    v_ptrs_34 = tl.broadcast_to(v_ptrs_32, (64, 64))
    v_ptrs_35 = (v_ptrs_33 + v_ptrs_34)
    v_mask = tl.expand_dims(k_mask, 1)
    v_mask_36 = v_ptrs_32 < cst_1
    v_mask_37 = tl.broadcast_to(v_mask, (64, 64))
    v_mask_38 = tl.broadcast_to(v_mask_36, (64, 64))
    v_mask_39 = v_mask_37 & v_mask_38
    v_chunk = tl.load(v_ptrs_35, mask=v_mask_39, other=cst_0)
    acc = tl.dot(attn_chunk, v_chunk, acc=cst, input_precision="ieee", out_dtype=tl.float32)
    out_ptrs = batch_id * out_batch_stride
    out_ptrs_40 = (Out_ptr + out_ptrs)
    out_ptrs_41 = head_id * out_head_stride
    out_ptrs_42 = (out_ptrs_40 + out_ptrs_41)
    out_ptrs_43 = tl.broadcast_to(out_seq_stride, (16, 1))
    out_ptrs_44 = attn_ptrs_11 * out_ptrs_43
    out_ptrs_45 = tl.broadcast_to(out_ptrs_42, (16, 1))
    out_ptrs_46 = (out_ptrs_45 + out_ptrs_44)
    out_ptrs_47 = tl.broadcast_to(out_ptrs_46, (16, 64))
    out_ptrs_48 = tl.broadcast_to(v_ptrs_32, (16, 64))
    out_ptrs_49 = (out_ptrs_47 + out_ptrs_48)
    valid_mask = tl.broadcast_to(attn_mask, (16, 64))
    valid_mask_50 = tl.broadcast_to(v_mask_36, (16, 64))
    valid_mask_51 = valid_mask & valid_mask_50
    tl.store(out_ptrs_49, acc, mask=valid_mask_51)
    return
