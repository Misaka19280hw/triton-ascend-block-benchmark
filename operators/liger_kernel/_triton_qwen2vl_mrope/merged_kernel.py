"""Reconstructed from merged.ttir for lk059.

Specialized to spec.json and physical grid (64, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 727fb7dac107cd407bdc7f0c2219d555c568657447d430dbd5c616b2647d54ab
"""
import triton
import triton.language as tl


@triton.jit
def _triton_qwen2vl_mrope(
    q_ptr,
    k_ptr,
    cos,
    sin,
    sl,
    bs: tl.constexpr,
    n_qh: tl.constexpr,
    n_kh: tl.constexpr,
    hd: tl.constexpr,
    pad_n_qh: tl.constexpr,
    pad_n_kh: tl.constexpr,
    pad_hd: tl.constexpr,
    mrope_section_t: tl.constexpr,
    mrope_section_h: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    BACKWARD_PASS: tl.constexpr,
):
    cst = tl.full((4, 64), 0.000000e+00, tl.float32)
    cst_0 = tl.full((8, 64), 0.000000e+00, tl.float32)
    cst_1 = tl.full((64,), 0.000000e+00, tl.float32)
    cst_2 = tl.full((64,), 40, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    second_half_k_offsets = tl.full((4, 64), 64, tl.int32)
    second_half_q_offsets = tl.full((8, 64), 64, tl.int32)
    first_k_mask = tl.full((4, 1), 4, tl.int32)
    cst_3 = tl.full((1, 64), 64, tl.int32)
    first_q_mask = tl.full((8, 1), 8, tl.int32)
    first_half_k_offsets = tl.full((4, 1), 128, tl.int32)
    first_half_q_offsets = tl.full((8, 1), 128, tl.int32)
    w_mask = tl.full((64,), 64, tl.int32)
    cst_4 = tl.full((64,), 16, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    c512_i32 = tl.full((), 512, tl.int32)
    c1024_i32 = tl.full((), 1024, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 4, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 4)
    lp1 = tl.broadcast_to(lpBase, (4,))
    pid = lp1 + lpOffsets
    lp2 = tl.broadcast_to(c1024_i32, (4,))
    q_ptr_5 = pid * lp2
    lp3 = tl.broadcast_to(q_ptr, (4,))
    q_ptr_6 = (lp3 + q_ptr_5)
    lp4 = tl.broadcast_to(c512_i32, (4,))
    k_ptr_7 = pid * lp4
    lp5 = tl.broadcast_to(k_ptr, (4,))
    k_ptr_8 = (lp5 + k_ptr_7)
    lp6 = tl.broadcast_to(c128_i32, (4,))
    t_cos = pid * lp6
    lp7 = tl.broadcast_to(cos, (4,))
    t_cos_9 = (lp7 + t_cos)
    h_cos = sl * c256_i32
    lp8 = tl.broadcast_to(h_cos, (4,))
    h_cos_10 = (t_cos_9 + lp8)
    lp9 = tl.broadcast_to(h_cos, (4,))
    w_cos = (h_cos_10 + lp9)
    lp10 = tl.broadcast_to(sin, (4,))
    t_sin = (lp10 + t_cos)
    lp11 = tl.broadcast_to(h_cos, (4,))
    h_sin = (t_sin + lp11)
    lp12 = tl.broadcast_to(h_cos, (4,))
    w_sin = (h_sin + lp12)
    cos_offsets = tl.arange(0, 64)
    t_mask = cos_offsets < cst_4
    h_mask = cos_offsets >= cst_4
    h_mask_11 = cos_offsets < cst_2
    h_mask_12 = h_mask & h_mask_11
    w_mask_13 = cos_offsets >= cst_2
    w_mask_14 = cos_offsets < w_mask
    w_mask_15 = w_mask_13 & w_mask_14
    lp13 = tl.expand_dims(t_cos_9, 1)
    t_cos_row = tl.broadcast_to(lp13, (4, 64))
    lp15 = tl.expand_dims(cos_offsets, 0)
    lp14 = tl.broadcast_to(lp15, (4, 64))
    t_cos_row_16 = (t_cos_row + lp14)
    lp17 = tl.expand_dims(t_mask, 0)
    lp16 = tl.broadcast_to(lp17, (4, 64))
    lp19 = tl.expand_dims(cst_1, 0)
    lp18 = tl.broadcast_to(lp19, (4, 64))
    t_cos_row_17 = tl.load(t_cos_row_16, mask=lp16, other=lp18)
    lp20 = tl.expand_dims(h_cos_10, 1)
    h_cos_row = tl.broadcast_to(lp20, (4, 64))
    lp22 = tl.expand_dims(cos_offsets, 0)
    lp21 = tl.broadcast_to(lp22, (4, 64))
    h_cos_row_18 = (h_cos_row + lp21)
    lp24 = tl.expand_dims(h_mask_12, 0)
    lp23 = tl.broadcast_to(lp24, (4, 64))
    lp26 = tl.expand_dims(cst_1, 0)
    lp25 = tl.broadcast_to(lp26, (4, 64))
    h_cos_row_19 = tl.load(h_cos_row_18, mask=lp23, other=lp25)
    lp27 = tl.expand_dims(w_cos, 1)
    w_cos_row = tl.broadcast_to(lp27, (4, 64))
    lp29 = tl.expand_dims(cos_offsets, 0)
    lp28 = tl.broadcast_to(lp29, (4, 64))
    w_cos_row_20 = (w_cos_row + lp28)
    lp31 = tl.expand_dims(w_mask_15, 0)
    lp30 = tl.broadcast_to(lp31, (4, 64))
    lp33 = tl.expand_dims(cst_1, 0)
    lp32 = tl.broadcast_to(lp33, (4, 64))
    w_cos_row_21 = tl.load(w_cos_row_20, mask=lp30, other=lp32)
    lp34 = tl.expand_dims(t_sin, 1)
    t_sin_row = tl.broadcast_to(lp34, (4, 64))
    lp36 = tl.expand_dims(cos_offsets, 0)
    lp35 = tl.broadcast_to(lp36, (4, 64))
    t_sin_row_22 = (t_sin_row + lp35)
    lp38 = tl.expand_dims(t_mask, 0)
    lp37 = tl.broadcast_to(lp38, (4, 64))
    lp40 = tl.expand_dims(cst_1, 0)
    lp39 = tl.broadcast_to(lp40, (4, 64))
    t_sin_row_23 = tl.load(t_sin_row_22, mask=lp37, other=lp39)
    lp41 = tl.expand_dims(h_sin, 1)
    h_sin_row = tl.broadcast_to(lp41, (4, 64))
    lp43 = tl.expand_dims(cos_offsets, 0)
    lp42 = tl.broadcast_to(lp43, (4, 64))
    h_sin_row_24 = (h_sin_row + lp42)
    lp45 = tl.expand_dims(h_mask_12, 0)
    lp44 = tl.broadcast_to(lp45, (4, 64))
    lp47 = tl.expand_dims(cst_1, 0)
    lp46 = tl.broadcast_to(lp47, (4, 64))
    h_sin_row_25 = tl.load(h_sin_row_24, mask=lp44, other=lp46)
    lp48 = tl.expand_dims(w_sin, 1)
    w_sin_row = tl.broadcast_to(lp48, (4, 64))
    lp50 = tl.expand_dims(cos_offsets, 0)
    lp49 = tl.broadcast_to(lp50, (4, 64))
    w_sin_row_26 = (w_sin_row + lp49)
    lp52 = tl.expand_dims(w_mask_15, 0)
    lp51 = tl.broadcast_to(lp52, (4, 64))
    lp54 = tl.expand_dims(cst_1, 0)
    lp53 = tl.broadcast_to(lp54, (4, 64))
    w_sin_row_27 = tl.load(w_sin_row_26, mask=lp51, other=lp53)
    cos_row = t_cos_row_17 + h_cos_row_19
    cos_row_28 = cos_row + w_cos_row_21
    sin_row = t_sin_row_23 + h_sin_row_25
    sin_row_29 = sin_row + w_sin_row_27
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
    first_q_mask_44 = first_half_q_offsets_33 < cst_3
    first_q_mask_45 = tl.broadcast_to(first_q_mask_43, (8, 64))
    first_q_mask_46 = tl.broadcast_to(first_q_mask_44, (8, 64))
    first_q_mask_47 = first_q_mask_45 & first_q_mask_46
    first_k_mask_48 = first_half_k_offsets_38 < first_k_mask
    first_k_mask_49 = tl.broadcast_to(first_k_mask_48, (4, 64))
    first_k_mask_50 = tl.broadcast_to(first_q_mask_44, (4, 64))
    first_k_mask_51 = first_k_mask_49 & first_k_mask_50
    lp55 = tl.expand_dims(q_ptr_6, 1)
    lp56 = tl.expand_dims(lp55, 2)
    q_tile_1 = tl.broadcast_to(lp56, (4, 8, 64))
    lp58 = tl.expand_dims(first_half_q_offsets_36, 0)
    lp57 = tl.broadcast_to(lp58, (4, 8, 64))
    q_tile_1_52 = (q_tile_1 + lp57)
    lp60 = tl.expand_dims(first_q_mask_47, 0)
    lp59 = tl.broadcast_to(lp60, (4, 8, 64))
    lp62 = tl.expand_dims(cst_0, 0)
    lp61 = tl.broadcast_to(lp62, (4, 8, 64))
    q_tile_1_53 = tl.load(q_tile_1_52, mask=lp59, other=lp61)
    lp63 = tl.expand_dims(k_ptr_8, 1)
    lp64 = tl.expand_dims(lp63, 2)
    k_tile_1 = tl.broadcast_to(lp64, (4, 4, 64))
    lp66 = tl.expand_dims(first_half_k_offsets_42, 0)
    lp65 = tl.broadcast_to(lp66, (4, 4, 64))
    k_tile_1_54 = (k_tile_1 + lp65)
    lp68 = tl.expand_dims(first_k_mask_51, 0)
    lp67 = tl.broadcast_to(lp68, (4, 4, 64))
    lp70 = tl.expand_dims(cst, 0)
    lp69 = tl.broadcast_to(lp70, (4, 4, 64))
    k_tile_1_55 = tl.load(k_tile_1_54, mask=lp67, other=lp69)
    second_half_q_offsets_56 = first_half_q_offsets_36 + second_half_q_offsets
    second_half_k_offsets_57 = first_half_k_offsets_42 + second_half_k_offsets
    lp72 = tl.expand_dims(second_half_q_offsets_56, 0)
    lp71 = tl.broadcast_to(lp72, (4, 8, 64))
    q_tile_2 = (q_tile_1 + lp71)
    lp74 = tl.expand_dims(first_q_mask_47, 0)
    lp73 = tl.broadcast_to(lp74, (4, 8, 64))
    lp76 = tl.expand_dims(cst_0, 0)
    lp75 = tl.broadcast_to(lp76, (4, 8, 64))
    q_tile_2_58 = tl.load(q_tile_2, mask=lp73, other=lp75)
    lp78 = tl.expand_dims(second_half_k_offsets_57, 0)
    lp77 = tl.broadcast_to(lp78, (4, 4, 64))
    k_tile_2 = (k_tile_1 + lp77)
    lp80 = tl.expand_dims(first_k_mask_51, 0)
    lp79 = tl.broadcast_to(lp80, (4, 4, 64))
    lp82 = tl.expand_dims(cst, 0)
    lp81 = tl.broadcast_to(lp82, (4, 4, 64))
    k_tile_2_59 = tl.load(k_tile_2, mask=lp79, other=lp81)
    new_q_tile_1 = tl.expand_dims(cos_row_28, 1)
    new_q_tile_1_60 = tl.broadcast_to(new_q_tile_1, (4, 8, 64))
    new_q_tile_1_61 = q_tile_1_53 * new_q_tile_1_60
    new_q_tile_1_62 = tl.expand_dims(sin_row_29, 1)
    new_q_tile_1_63 = tl.broadcast_to(new_q_tile_1_62, (4, 8, 64))
    new_q_tile_1_64 = q_tile_2_58 * new_q_tile_1_63
    new_q_tile_1_65 = new_q_tile_1_61 - new_q_tile_1_64
    lp84 = tl.expand_dims(first_q_mask_47, 0)
    lp83 = tl.broadcast_to(lp84, (4, 8, 64))
    tl.store(q_tile_1_52, new_q_tile_1_65, mask=lp83)
    new_q_tile_2 = q_tile_2_58 * new_q_tile_1_60
    new_q_tile_2_66 = q_tile_1_53 * new_q_tile_1_63
    new_q_tile_2_67 = new_q_tile_2 + new_q_tile_2_66
    lp86 = tl.expand_dims(first_q_mask_47, 0)
    lp85 = tl.broadcast_to(lp86, (4, 8, 64))
    tl.store(q_tile_2, new_q_tile_2_67, mask=lp85)
    new_k_tile_1 = tl.broadcast_to(new_q_tile_1, (4, 4, 64))
    new_k_tile_1_68 = k_tile_1_55 * new_k_tile_1
    new_k_tile_1_69 = tl.broadcast_to(new_q_tile_1_62, (4, 4, 64))
    new_k_tile_1_70 = k_tile_2_59 * new_k_tile_1_69
    new_k_tile_1_71 = new_k_tile_1_68 - new_k_tile_1_70
    lp88 = tl.expand_dims(first_k_mask_51, 0)
    lp87 = tl.broadcast_to(lp88, (4, 4, 64))
    tl.store(k_tile_1_54, new_k_tile_1_71, mask=lp87)
    new_k_tile_2 = k_tile_2_59 * new_k_tile_1
    new_k_tile_2_72 = k_tile_1_55 * new_k_tile_1_69
    new_k_tile_2_73 = new_k_tile_2 + new_k_tile_2_72
    lp90 = tl.expand_dims(first_k_mask_51, 0)
    lp89 = tl.broadcast_to(lp90, (4, 4, 64))
    tl.store(k_tile_2, new_k_tile_2_73, mask=lp89)
    return
