"""Reconstructed from merged.ttir for lk043.

Specialized to spec.json and physical grid (224, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 827d7069887c9cef70da391735ef5cf706916b3f6b001e7430824585352ba76f
"""
import triton
import triton.language as tl

import triton.language.extra.cann.libdevice as _ttir_libdevice


@triton.jit
def _geglu_tanh_backward_kernel(
    dc,
    a,
    b,
    stride,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    cst = tl.full((128,), 0.000000e+00, tl.float32)
    term2 = tl.full((128,), 1.341450e-01, tl.float32)
    cst_0 = tl.full((128,), 1.000000e+00, tl.float32)
    cst_1 = tl.full((128,), 5.000000e-01, tl.float32)
    cst_2 = tl.full((128,), 0.797884583, tl.float32)
    tanh_arg = tl.full((128,), 4.471500e-02, tl.float32)
    mask = tl.full((128,), 128, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 16, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 16)
    lp1 = tl.broadcast_to(lpBase, (16,))
    program_id = lp1 + lpOffsets
    program_id_3 = program_id.to(tl.int64)
    dc_4 = stride.to(tl.int64)
    lp2 = tl.broadcast_to(dc_4, (16,))
    dc_5 = program_id_3 * lp2
    lp3 = tl.broadcast_to(dc, (16,))
    dc_6 = (lp3 + dc_5)
    lp4 = tl.broadcast_to(a, (16,))
    a_7 = (lp4 + dc_5)
    lp5 = tl.broadcast_to(b, (16,))
    b_8 = (lp5 + dc_5)
    col_offsets = tl.arange(0, 128)
    mask_9 = col_offsets < mask
    lp6 = tl.expand_dims(dc_6, 1)
    dc_row = tl.broadcast_to(lp6, (16, 128))
    lp8 = tl.expand_dims(col_offsets, 0)
    lp7 = tl.broadcast_to(lp8, (16, 128))
    dc_row_10 = (dc_row + lp7)
    lp10 = tl.expand_dims(mask_9, 0)
    lp9 = tl.broadcast_to(lp10, (16, 128))
    lp12 = tl.expand_dims(cst, 0)
    lp11 = tl.broadcast_to(lp12, (16, 128))
    dc_row_11 = tl.load(dc_row_10, mask=lp9, other=lp11)
    lp13 = tl.expand_dims(a_7, 1)
    a_row = tl.broadcast_to(lp13, (16, 128))
    lp15 = tl.expand_dims(col_offsets, 0)
    lp14 = tl.broadcast_to(lp15, (16, 128))
    a_row_12 = (a_row + lp14)
    lp17 = tl.expand_dims(mask_9, 0)
    lp16 = tl.broadcast_to(lp17, (16, 128))
    lp19 = tl.expand_dims(cst, 0)
    lp18 = tl.broadcast_to(lp19, (16, 128))
    a_row_13 = tl.load(a_row_12, mask=lp16, other=lp18)
    lp20 = tl.expand_dims(b_8, 1)
    b_row = tl.broadcast_to(lp20, (16, 128))
    lp22 = tl.expand_dims(col_offsets, 0)
    lp21 = tl.broadcast_to(lp22, (16, 128))
    b_row_14 = (b_row + lp21)
    lp24 = tl.expand_dims(mask_9, 0)
    lp23 = tl.broadcast_to(lp24, (16, 128))
    lp26 = tl.expand_dims(cst, 0)
    lp25 = tl.broadcast_to(lp26, (16, 128))
    b_row_15 = tl.load(b_row_14, mask=lp23, other=lp25)
    a_cubed = a_row_13 * a_row_13
    a_cubed_16 = a_cubed * a_row_13
    lp28 = tl.expand_dims(tanh_arg, 0)
    lp27 = tl.broadcast_to(lp28, (16, 128))
    tanh_arg_17 = a_cubed_16 * lp27
    tanh_arg_18 = a_row_13 + tanh_arg_17
    lp30 = tl.expand_dims(cst_2, 0)
    lp29 = tl.broadcast_to(lp30, (16, 128))
    tanh_arg_19 = tanh_arg_18 * lp29
    tanh_result = _ttir_libdevice.fast_tanhf(tanh_arg_19)
    lp32 = tl.expand_dims(cst_1, 0)
    lp31 = tl.broadcast_to(lp32, (16, 128))
    geglu_a = a_row_13 * lp31
    lp34 = tl.expand_dims(cst_0, 0)
    lp33 = tl.broadcast_to(lp34, (16, 128))
    geglu_a_20 = tanh_result + lp33
    geglu_a_21 = geglu_a * geglu_a_20
    db_row = dc_row_11 * geglu_a_21
    lp36 = tl.expand_dims(cst_1, 0)
    lp35 = tl.broadcast_to(lp36, (16, 128))
    term1 = geglu_a_20 * lp35
    tanh_sq = tanh_result * tanh_result
    lp38 = tl.expand_dims(cst_0, 0)
    lp37 = tl.broadcast_to(lp38, (16, 128))
    term2_22 = lp37 - tanh_sq
    term2_23 = geglu_a * term2_22
    lp40 = tl.expand_dims(term2, 0)
    lp39 = tl.broadcast_to(lp40, (16, 128))
    term2_24 = a_row_13 * lp39
    term2_25 = term2_24 * a_row_13
    lp42 = tl.expand_dims(cst_0, 0)
    lp41 = tl.broadcast_to(lp42, (16, 128))
    term2_26 = term2_25 + lp41
    lp44 = tl.expand_dims(cst_2, 0)
    lp43 = tl.broadcast_to(lp44, (16, 128))
    term2_27 = term2_26 * lp43
    term2_28 = term2_23 * term2_27
    da_row = dc_row_11 * b_row_15
    da_row_29 = term1 + term2_28
    da_row_30 = da_row * da_row_29
    lp46 = tl.expand_dims(mask_9, 0)
    lp45 = tl.broadcast_to(lp46, (16, 128))
    tl.store(a_row_12, da_row_30, mask=lp45)
    lp48 = tl.expand_dims(mask_9, 0)
    lp47 = tl.broadcast_to(lp48, (16, 128))
    tl.store(b_row_14, db_row, mask=lp47)
    return
