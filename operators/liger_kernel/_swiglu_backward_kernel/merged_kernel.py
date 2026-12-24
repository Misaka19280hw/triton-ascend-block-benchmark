"""Reconstructed from merged.ttir for lk072.

Specialized to spec.json and physical grid (224, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 e856ac7bdbfd2a857b9f75fe719ba2e44638e2027211088766bd5872ceebccd4
"""
import triton
import triton.language as tl


@triton.jit
def _swiglu_backward_kernel(
    dc_ptr,
    a_ptr,
    b_ptr,
    stride,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    cst = tl.full((128,), 0.000000e+00, tl.float32)
    cst_0 = tl.full((128,), 1.000000e+00, tl.float32)
    mask = tl.full((128,), 128, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 16, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 16)
    lp1 = tl.broadcast_to(lpBase, (16,))
    program_id = lp1 + lpOffsets
    program_id_1 = program_id.to(tl.int64)
    dc_ptr_2 = stride.to(tl.int64)
    lp2 = tl.broadcast_to(dc_ptr_2, (16,))
    dc_ptr_3 = program_id_1 * lp2
    lp3 = tl.broadcast_to(dc_ptr, (16,))
    dc_ptr_4 = (lp3 + dc_ptr_3)
    lp4 = tl.broadcast_to(a_ptr, (16,))
    a_ptr_5 = (lp4 + dc_ptr_3)
    lp5 = tl.broadcast_to(b_ptr, (16,))
    b_ptr_6 = (lp5 + dc_ptr_3)
    col_offsets = tl.arange(0, 128)
    mask_7 = col_offsets < mask
    lp6 = tl.expand_dims(dc_ptr_4, 1)
    dc_row = tl.broadcast_to(lp6, (16, 128))
    lp8 = tl.expand_dims(col_offsets, 0)
    lp7 = tl.broadcast_to(lp8, (16, 128))
    dc_row_8 = (dc_row + lp7)
    lp10 = tl.expand_dims(mask_7, 0)
    lp9 = tl.broadcast_to(lp10, (16, 128))
    lp12 = tl.expand_dims(cst, 0)
    lp11 = tl.broadcast_to(lp12, (16, 128))
    dc_row_9 = tl.load(dc_row_8, mask=lp9, other=lp11)
    lp13 = tl.expand_dims(a_ptr_5, 1)
    a_row = tl.broadcast_to(lp13, (16, 128))
    lp15 = tl.expand_dims(col_offsets, 0)
    lp14 = tl.broadcast_to(lp15, (16, 128))
    a_row_10 = (a_row + lp14)
    lp17 = tl.expand_dims(mask_7, 0)
    lp16 = tl.broadcast_to(lp17, (16, 128))
    lp19 = tl.expand_dims(cst, 0)
    lp18 = tl.broadcast_to(lp19, (16, 128))
    a_row_11 = tl.load(a_row_10, mask=lp16, other=lp18)
    lp20 = tl.expand_dims(b_ptr_6, 1)
    b_row = tl.broadcast_to(lp20, (16, 128))
    lp22 = tl.expand_dims(col_offsets, 0)
    lp21 = tl.broadcast_to(lp22, (16, 128))
    b_row_12 = (b_row + lp21)
    lp24 = tl.expand_dims(mask_7, 0)
    lp23 = tl.broadcast_to(lp24, (16, 128))
    lp26 = tl.expand_dims(cst, 0)
    lp25 = tl.broadcast_to(lp26, (16, 128))
    b_row_13 = tl.load(b_row_12, mask=lp23, other=lp25)
    lp28 = tl.expand_dims(cst, 0)
    lp27 = tl.broadcast_to(lp28, (16, 128))
    sig_a = lp27 - a_row_11
    sig_a_14 = tl.exp(sig_a)
    lp30 = tl.expand_dims(cst_0, 0)
    lp29 = tl.broadcast_to(lp30, (16, 128))
    sig_a_15 = sig_a_14 + lp29
    lp32 = tl.expand_dims(cst_0, 0)
    lp31 = tl.broadcast_to(lp32, (16, 128))
    sig_a_16 = lp31 / sig_a_15
    silu_a = a_row_11 * sig_a_16
    db_row = dc_row_9 * silu_a
    lp34 = tl.expand_dims(cst_0, 0)
    lp33 = tl.broadcast_to(lp34, (16, 128))
    da_row = lp33 - sig_a_16
    da_row_17 = silu_a * da_row
    da_row_18 = da_row_17 + sig_a_16
    da_row_19 = dc_row_9 * da_row_18
    da_row_20 = da_row_19 * b_row_13
    lp36 = tl.expand_dims(mask_7, 0)
    lp35 = tl.broadcast_to(lp36, (16, 128))
    tl.store(a_row_10, da_row_20, mask=lp35)
    lp38 = tl.expand_dims(mask_7, 0)
    lp37 = tl.broadcast_to(lp38, (16, 128))
    tl.store(b_row_12, db_row, mask=lp37)
    return
