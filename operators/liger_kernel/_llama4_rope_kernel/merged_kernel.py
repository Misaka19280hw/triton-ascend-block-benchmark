"""Reconstructed from merged.ttir for lk054.

Specialized to spec.json and physical grid (8, 8, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 981cdad47ea746bf06933b450d070d8618f1ef0c7eecf24a978a18bc5ae1448c
"""
import triton
import triton.language as tl


@triton.jit
def _llama4_rope_kernel(
    q_ptr,
    k_ptr,
    freqs_complex_ptr,
    q_row_stride,
    k_row_stride,
    q_head_stride,
    k_head_stride,
    freqs_row_stride,
    seq_len,
    batch_size,
    imag_sign,
    head_dim_half: tl.constexpr,
    n_q_heads: tl.constexpr,
    n_k_heads: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    c4_i32 = tl.full((), 4, tl.int32)
    cst = tl.full((32,), 1, tl.int32)
    cst_0 = tl.full((32,), 0.000000e+00, tl.float32)
    cst_1 = tl.full((32,), 2, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    cst_2 = tl.full((32, 2), 0.000000e+00, tl.float32)
    cst_3 = tl.full((32, 1), 2, tl.int32)
    cst_4 = tl.full((32,), 32, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 32, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 32)
    lp1 = tl.broadcast_to(lpBase, (32,))
    pid_bs = lp1 + lpOffsets
    pid_h = tl.program_id(1)
    lp3 = tl.broadcast_to(seq_len, (32,))
    batch_idx = pid_bs // lp3
    seq_idx = pid_bs % lp3
    batch_limit = tl.broadcast_to(batch_size, (32,))
    v0 = batch_idx < batch_limit
    v1 = seq_idx < lp3
    v2 = v0 & v1
    valid_2d = tl.expand_dims(v2, 1)
    valid_3d = tl.expand_dims(valid_2d, 2)
    lp7 = tl.broadcast_to(seq_len, (32,))
    base_offset = batch_idx * lp7
    base_offset_5 = base_offset + seq_idx
    lp8 = tl.broadcast_to(q_row_stride, (32,))
    q_base = base_offset_5 * lp8
    lp9 = tl.broadcast_to(q_ptr, (32,))
    q_base_6 = (lp9 + q_base)
    lp10 = tl.broadcast_to(k_row_stride, (32,))
    k_base = base_offset_5 * lp10
    lp11 = tl.broadcast_to(k_ptr, (32,))
    k_base_7 = (lp11 + k_base)
    lp12 = tl.broadcast_to(freqs_row_stride, (32,))
    freq_base = seq_idx * lp12
    d_indices = tl.arange(0, 32)
    mask_d = d_indices < cst_4
    freq_offsets = tl.expand_dims(d_indices, 1)
    freq_offsets_8 = freq_offsets * cst_3
    freq_offsets_9 = tl.arange(0, 2)
    freq_offsets_10 = tl.expand_dims(freq_offsets_9, 0)
    freq_offsets_11 = tl.broadcast_to(freq_offsets_8, (32, 2))
    freq_offsets_12 = tl.broadcast_to(freq_offsets_10, (32, 2))
    freq_offsets_13 = freq_offsets_11 + freq_offsets_12
    freqs_complex = tl.expand_dims(mask_d, 1)
    lp13 = tl.broadcast_to(freqs_complex_ptr, (32,))
    freqs_complex_14 = (lp13 + freq_base)
    lp14 = tl.expand_dims(freqs_complex_14, 1)
    lp15 = tl.expand_dims(lp14, 2)
    freqs_complex_15 = tl.broadcast_to(lp15, (32, 32, 2))
    lp17 = tl.expand_dims(freq_offsets_13, 0)
    lp16 = tl.broadcast_to(lp17, (32, 32, 2))
    freqs_complex_16 = (freqs_complex_15 + lp16)
    freqs_complex_17 = tl.broadcast_to(freqs_complex, (32, 2))
    lp19 = tl.expand_dims(freqs_complex_17, 0)
    lp18 = tl.broadcast_to(lp19, (32, 32, 2))
    lp21 = tl.expand_dims(cst_2, 0)
    lp20 = tl.broadcast_to(lp21, (32, 32, 2))
    rows1 = tl.broadcast_to(valid_3d, (32, 32, 2))
    safe1 = lp18 & rows1
    freqs_complex_18 = tl.load(freqs_complex_16, mask=safe1, other=lp20)
    outLHS, outRHS = tl.split(freqs_complex_18)
    freqs_imag = tl.broadcast_to(imag_sign, (32,))
    lp23 = tl.expand_dims(freqs_imag, 0)
    lp22 = tl.broadcast_to(lp23, (32, 32))
    freqs_imag_19 = outRHS * lp22
    v3 = pid_h < c8_i32
    if v3:
        q_head_ptr = pid_h * q_head_stride
        lp24 = tl.broadcast_to(q_head_ptr, (32,))
        q_head_ptr_20 = (q_base_6 + lp24)
        q_real = d_indices * cst_1
        lp25 = tl.expand_dims(q_head_ptr_20, 1)
        q_real_21 = tl.broadcast_to(lp25, (32, 32))
        lp27 = tl.expand_dims(q_real, 0)
        lp26 = tl.broadcast_to(lp27, (32, 32))
        q_real_22 = (q_real_21 + lp26)
        lp29 = tl.expand_dims(mask_d, 0)
        lp28 = tl.broadcast_to(lp29, (32, 32))
        lp31 = tl.expand_dims(cst_0, 0)
        lp30 = tl.broadcast_to(lp31, (32, 32))
        rows2 = tl.broadcast_to(valid_2d, (32, 32))
        safe2 = lp28 & rows2
        q_real_23 = tl.load(q_real_22, mask=safe2, other=lp30)
        lp33 = tl.expand_dims(cst, 0)
        lp32 = tl.broadcast_to(lp33, (32, 32))
        q_imag = (q_real_22 + lp32)
        lp35 = tl.expand_dims(mask_d, 0)
        lp34 = tl.broadcast_to(lp35, (32, 32))
        lp37 = tl.expand_dims(cst_0, 0)
        lp36 = tl.broadcast_to(lp37, (32, 32))
        rows3 = tl.broadcast_to(valid_2d, (32, 32))
        safe3 = lp34 & rows3
        q_imag_24 = tl.load(q_imag, mask=safe3, other=lp36)
        new_q_real = q_imag_24 * freqs_imag_19
        lp39 = tl.expand_dims(cst_0, 0)
        lp38 = tl.broadcast_to(lp39, (32, 32))
        new_q_real_25 = lp38 - new_q_real
        new_q_real_26 = tl.fma(q_real_23, outLHS, new_q_real_25)
        new_q_imag = q_imag_24 * outLHS
        new_q_imag_27 = tl.fma(q_real_23, freqs_imag_19, new_q_imag)
        lp41 = tl.expand_dims(mask_d, 0)
        lp40 = tl.broadcast_to(lp41, (32, 32))
        rows4 = tl.broadcast_to(valid_2d, (32, 32))
        safe4 = lp40 & rows4
        tl.store(q_real_22, new_q_real_26, mask=safe4)
        lp43 = tl.expand_dims(mask_d, 0)
        lp42 = tl.broadcast_to(lp43, (32, 32))
        rows5 = tl.broadcast_to(valid_2d, (32, 32))
        safe5 = lp42 & rows5
        tl.store(q_imag, new_q_imag_27, mask=safe5)
    v4 = pid_h < c4_i32
    if v4:
        k_head_ptr = pid_h * k_head_stride
        lp44 = tl.broadcast_to(k_head_ptr, (32,))
        k_head_ptr_20 = (k_base_7 + lp44)
        k_real = d_indices * cst_1
        lp45 = tl.expand_dims(k_head_ptr_20, 1)
        k_real_21 = tl.broadcast_to(lp45, (32, 32))
        lp47 = tl.expand_dims(k_real, 0)
        lp46 = tl.broadcast_to(lp47, (32, 32))
        k_real_22 = (k_real_21 + lp46)
        lp49 = tl.expand_dims(mask_d, 0)
        lp48 = tl.broadcast_to(lp49, (32, 32))
        lp51 = tl.expand_dims(cst_0, 0)
        lp50 = tl.broadcast_to(lp51, (32, 32))
        rows6 = tl.broadcast_to(valid_2d, (32, 32))
        safe6 = lp48 & rows6
        k_real_23 = tl.load(k_real_22, mask=safe6, other=lp50)
        lp53 = tl.expand_dims(cst, 0)
        lp52 = tl.broadcast_to(lp53, (32, 32))
        k_imag = (k_real_22 + lp52)
        lp55 = tl.expand_dims(mask_d, 0)
        lp54 = tl.broadcast_to(lp55, (32, 32))
        lp57 = tl.expand_dims(cst_0, 0)
        lp56 = tl.broadcast_to(lp57, (32, 32))
        rows7 = tl.broadcast_to(valid_2d, (32, 32))
        safe7 = lp54 & rows7
        k_imag_24 = tl.load(k_imag, mask=safe7, other=lp56)
        new_k_real = k_imag_24 * freqs_imag_19
        lp59 = tl.expand_dims(cst_0, 0)
        lp58 = tl.broadcast_to(lp59, (32, 32))
        new_k_real_25 = lp58 - new_k_real
        new_k_real_26 = tl.fma(k_real_23, outLHS, new_k_real_25)
        new_k_imag = k_imag_24 * outLHS
        new_k_imag_27 = tl.fma(k_real_23, freqs_imag_19, new_k_imag)
        lp61 = tl.expand_dims(mask_d, 0)
        lp60 = tl.broadcast_to(lp61, (32, 32))
        rows8 = tl.broadcast_to(valid_2d, (32, 32))
        safe8 = lp60 & rows8
        tl.store(k_real_22, new_k_real_26, mask=safe8)
        lp63 = tl.expand_dims(mask_d, 0)
        lp62 = tl.broadcast_to(lp63, (32, 32))
        rows9 = tl.broadcast_to(valid_2d, (32, 32))
        safe9 = lp62 & rows9
        tl.store(k_imag, new_k_imag_27, mask=safe9)
    return
