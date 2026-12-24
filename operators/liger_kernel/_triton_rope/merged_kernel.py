"""Reconstructed from merged.ttir for lk064.

Specialized to spec.json and physical grid (32, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 2ae8722cb1990fa11e8a6005ae1aee5414ee6b6a3a10872a9e2c8ee0031f4c66
"""
import triton
import triton.language as tl


@triton.jit
def _triton_rope(
    q_ptr,
    q_row_stride,
    k_ptr,
    k_row_stride,
    cos,
    cos_row_stride,
    sin,
    sin_row_stride,
    sl,
    bs: tl.constexpr,
    cos_bs: tl.constexpr,
    n_qh: tl.constexpr,
    n_kh: tl.constexpr,
    hd: tl.constexpr,
    pad_n_qh: tl.constexpr,
    pad_n_kh: tl.constexpr,
    pad_hd: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BACKWARD_PASS: tl.constexpr,
):
    cst = tl.full((4, 64), 0.000000e+00, tl.float32)
    cst_0 = tl.full((8, 64), 0.000000e+00, tl.float32)
    cst_1 = tl.full((64,), 0.000000e+00, tl.float32)
    second_half_k_offsets = tl.full((4, 64), 64, tl.int32)
    second_half_q_offsets = tl.full((8, 64), 64, tl.int32)
    first_k_mask = tl.full((4, 1), 4, tl.int32)
    cst_2 = tl.full((1, 64), 64, tl.int32)
    first_q_mask = tl.full((8, 1), 8, tl.int32)
    first_half_k_offsets = tl.full((4, 1), 128, tl.int32)
    first_half_q_offsets = tl.full((8, 1), 128, tl.int32)
    cos_mask = tl.full((64,), 64, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 8, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 8)
    lp1 = tl.broadcast_to(lpBase, (8,))
    pid = lp1 + lpOffsets
    pid_3 = pid.to(tl.int64)
    q_ptr_4 = q_row_stride.to(tl.int64)
    lp2 = tl.broadcast_to(q_ptr_4, (8,))
    q_ptr_5 = pid_3 * lp2
    lp3 = tl.broadcast_to(q_ptr, (8,))
    q_ptr_6 = (lp3 + q_ptr_5)
    k_ptr_7 = k_row_stride.to(tl.int64)
    lp4 = tl.broadcast_to(k_ptr_7, (8,))
    k_ptr_8 = pid_3 * lp4
    lp5 = tl.broadcast_to(k_ptr, (8,))
    k_ptr_9 = (lp5 + k_ptr_8)
    batch_idx = sl.to(tl.int64)
    lp6 = tl.broadcast_to(batch_idx, (8,))
    batch_idx_10 = pid_3 // lp6
    lp7 = tl.broadcast_to(batch_idx, (8,))
    cos_row_idx = pid_3 % lp7
    cos_11 = sl * cos_row_stride
    cos_12 = cos_11.to(tl.int64)
    lp8 = tl.broadcast_to(cos_12, (8,))
    cos_13 = batch_idx_10 * lp8
    cos_14 = cos_row_stride.to(tl.int64)
    lp9 = tl.broadcast_to(cos_14, (8,))
    cos_15 = cos_row_idx * lp9
    cos_16 = cos_13 + cos_15
    lp10 = tl.broadcast_to(cos, (8,))
    cos_17 = (lp10 + cos_16)
    sin_18 = sl * sin_row_stride
    sin_19 = sin_18.to(tl.int64)
    lp11 = tl.broadcast_to(sin_19, (8,))
    sin_20 = batch_idx_10 * lp11
    sin_21 = sin_row_stride.to(tl.int64)
    lp12 = tl.broadcast_to(sin_21, (8,))
    sin_22 = cos_row_idx * lp12
    sin_23 = sin_20 + sin_22
    lp13 = tl.broadcast_to(sin, (8,))
    sin_24 = (lp13 + sin_23)
    cos_offsets = tl.arange(0, 64)
    cos_mask_25 = cos_offsets < cos_mask
    lp14 = tl.expand_dims(cos_17, 1)
    cos_row = tl.broadcast_to(lp14, (8, 64))
    lp16 = tl.expand_dims(cos_offsets, 0)
    lp15 = tl.broadcast_to(lp16, (8, 64))
    cos_row_26 = (cos_row + lp15)
    lp18 = tl.expand_dims(cos_mask_25, 0)
    lp17 = tl.broadcast_to(lp18, (8, 64))
    lp20 = tl.expand_dims(cst_1, 0)
    lp19 = tl.broadcast_to(lp20, (8, 64))
    cos_row_27 = tl.load(cos_row_26, mask=lp17, other=lp19)
    lp21 = tl.expand_dims(sin_24, 1)
    sin_row = tl.broadcast_to(lp21, (8, 64))
    lp23 = tl.expand_dims(cos_offsets, 0)
    lp22 = tl.broadcast_to(lp23, (8, 64))
    sin_row_28 = (sin_row + lp22)
    lp25 = tl.expand_dims(cos_mask_25, 0)
    lp24 = tl.broadcast_to(lp25, (8, 64))
    lp27 = tl.expand_dims(cst_1, 0)
    lp26 = tl.broadcast_to(lp27, (8, 64))
    sin_row_29 = tl.load(sin_row_28, mask=lp24, other=lp26)
    first_half_q_offsets_30 = tl.arange(0, 8)
    first_half_q_offsets_31 = tl.expand_dims(first_half_q_offsets_30, 1)
    first_half_q_offsets_32 = first_half_q_offsets_31 * first_half_q_offsets
    first_half_q_offsets_33 = tl.expand_dims(cos_offsets, 0)
    first_half_q_offsets_34 = tl.broadcast_to(first_half_q_offsets_32, (8, 64))
    first_half_q_offsets_35 = tl.broadcast_to(first_half_q_offsets_33, (8, 64))
    first_half_q_offsets_36 = first_half_q_offsets_34 + first_half_q_offsets_35
    first_half_k_offsets_37 = tl.arange(0, 4)
    first_half_k_offsets_38 = tl.expand_dims(first_half_k_offsets_37, 1)
    first_half_k_offsets_39 = first_half_k_offsets_38 * first_half_k_offsets
    first_half_k_offsets_40 = tl.broadcast_to(first_half_k_offsets_39, (4, 64))
    first_half_k_offsets_41 = tl.broadcast_to(first_half_q_offsets_33, (4, 64))
    first_half_k_offsets_42 = first_half_k_offsets_40 + first_half_k_offsets_41
    first_q_mask_43 = first_half_q_offsets_31 < first_q_mask
    first_q_mask_44 = first_half_q_offsets_33 < cst_2
    first_q_mask_45 = tl.broadcast_to(first_q_mask_43, (8, 64))
    first_q_mask_46 = tl.broadcast_to(first_q_mask_44, (8, 64))
    first_q_mask_47 = first_q_mask_45 & first_q_mask_46
    first_k_mask_48 = first_half_k_offsets_38 < first_k_mask
    first_k_mask_49 = tl.broadcast_to(first_k_mask_48, (4, 64))
    first_k_mask_50 = tl.broadcast_to(first_q_mask_44, (4, 64))
    first_k_mask_51 = first_k_mask_49 & first_k_mask_50
    lp28 = tl.expand_dims(q_ptr_6, 1)
    lp29 = tl.expand_dims(lp28, 2)
    q_tile_1 = tl.broadcast_to(lp29, (8, 8, 64))
    lp31 = tl.expand_dims(first_half_q_offsets_36, 0)
    lp30 = tl.broadcast_to(lp31, (8, 8, 64))
    q_tile_1_52 = (q_tile_1 + lp30)
    lp33 = tl.expand_dims(first_q_mask_47, 0)
    lp32 = tl.broadcast_to(lp33, (8, 8, 64))
    lp35 = tl.expand_dims(cst_0, 0)
    lp34 = tl.broadcast_to(lp35, (8, 8, 64))
    q_tile_1_53 = tl.load(q_tile_1_52, mask=lp32, other=lp34)
    lp36 = tl.expand_dims(k_ptr_9, 1)
    lp37 = tl.expand_dims(lp36, 2)
    k_tile_1 = tl.broadcast_to(lp37, (8, 4, 64))
    lp39 = tl.expand_dims(first_half_k_offsets_42, 0)
    lp38 = tl.broadcast_to(lp39, (8, 4, 64))
    k_tile_1_54 = (k_tile_1 + lp38)
    lp41 = tl.expand_dims(first_k_mask_51, 0)
    lp40 = tl.broadcast_to(lp41, (8, 4, 64))
    lp43 = tl.expand_dims(cst, 0)
    lp42 = tl.broadcast_to(lp43, (8, 4, 64))
    k_tile_1_55 = tl.load(k_tile_1_54, mask=lp40, other=lp42)
    second_half_q_offsets_56 = first_half_q_offsets_36 + second_half_q_offsets
    second_half_k_offsets_57 = first_half_k_offsets_42 + second_half_k_offsets
    lp45 = tl.expand_dims(second_half_q_offsets_56, 0)
    lp44 = tl.broadcast_to(lp45, (8, 8, 64))
    q_tile_2 = (q_tile_1 + lp44)
    lp47 = tl.expand_dims(first_q_mask_47, 0)
    lp46 = tl.broadcast_to(lp47, (8, 8, 64))
    lp49 = tl.expand_dims(cst_0, 0)
    lp48 = tl.broadcast_to(lp49, (8, 8, 64))
    q_tile_2_58 = tl.load(q_tile_2, mask=lp46, other=lp48)
    lp51 = tl.expand_dims(second_half_k_offsets_57, 0)
    lp50 = tl.broadcast_to(lp51, (8, 4, 64))
    k_tile_2 = (k_tile_1 + lp50)
    lp53 = tl.expand_dims(first_k_mask_51, 0)
    lp52 = tl.broadcast_to(lp53, (8, 4, 64))
    lp55 = tl.expand_dims(cst, 0)
    lp54 = tl.broadcast_to(lp55, (8, 4, 64))
    k_tile_2_59 = tl.load(k_tile_2, mask=lp52, other=lp54)
    new_q_tile_1 = tl.expand_dims(cos_row_27, 1)
    new_q_tile_1_60 = tl.broadcast_to(new_q_tile_1, (8, 8, 64))
    new_q_tile_1_61 = q_tile_1_53 * new_q_tile_1_60
    new_q_tile_1_62 = tl.expand_dims(sin_row_29, 1)
    new_q_tile_1_63 = tl.broadcast_to(new_q_tile_1_62, (8, 8, 64))
    new_q_tile_1_64 = q_tile_2_58 * new_q_tile_1_63
    new_q_tile_1_65 = new_q_tile_1_61 - new_q_tile_1_64
    lp57 = tl.expand_dims(first_q_mask_47, 0)
    lp56 = tl.broadcast_to(lp57, (8, 8, 64))
    tl.store(q_tile_1_52, new_q_tile_1_65, mask=lp56)
    new_q_tile_2 = q_tile_2_58 * new_q_tile_1_60
    new_q_tile_2_66 = q_tile_1_53 * new_q_tile_1_63
    new_q_tile_2_67 = new_q_tile_2 + new_q_tile_2_66
    lp59 = tl.expand_dims(first_q_mask_47, 0)
    lp58 = tl.broadcast_to(lp59, (8, 8, 64))
    tl.store(q_tile_2, new_q_tile_2_67, mask=lp58)
    new_k_tile_1 = tl.broadcast_to(new_q_tile_1, (8, 4, 64))
    new_k_tile_1_68 = k_tile_1_55 * new_k_tile_1
    new_k_tile_1_69 = tl.broadcast_to(new_q_tile_1_62, (8, 4, 64))
    new_k_tile_1_70 = k_tile_2_59 * new_k_tile_1_69
    new_k_tile_1_71 = new_k_tile_1_68 - new_k_tile_1_70
    lp61 = tl.expand_dims(first_k_mask_51, 0)
    lp60 = tl.broadcast_to(lp61, (8, 4, 64))
    tl.store(k_tile_1_54, new_k_tile_1_71, mask=lp60)
    new_k_tile_2 = k_tile_2_59 * new_k_tile_1
    new_k_tile_2_72 = k_tile_1_55 * new_k_tile_1_69
    new_k_tile_2_73 = new_k_tile_2 + new_k_tile_2_72
    lp63 = tl.expand_dims(first_k_mask_51, 0)
    lp62 = tl.broadcast_to(lp63, (8, 4, 64))
    tl.store(k_tile_2, new_k_tile_2_73, mask=lp62)
    return
