"""Reconstructed from merged.ttir for lk071.

Specialized to spec.json and physical grid (224, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 f4ee2b136e76ad83dc4d71b948d80462e847de443ce6ebea059649e960daaf7f
"""
import triton
import triton.language as tl


@triton.jit
def _swiglu_forward_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    stride,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    c_row = tl.full((128,), 1.000000e+00, tl.float32)
    cst = tl.full((128,), 0.000000e+00, tl.float32)
    mask = tl.full((128,), 128, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 16, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 16)
    lp1 = tl.broadcast_to(lpBase, (16,))
    program_id = lp1 + lpOffsets
    program_id_0 = program_id.to(tl.int64)
    a_ptr_1 = stride.to(tl.int64)
    lp2 = tl.broadcast_to(a_ptr_1, (16,))
    a_ptr_2 = program_id_0 * lp2
    lp3 = tl.broadcast_to(a_ptr, (16,))
    a_ptr_3 = (lp3 + a_ptr_2)
    lp4 = tl.broadcast_to(b_ptr, (16,))
    b_ptr_4 = (lp4 + a_ptr_2)
    lp5 = tl.broadcast_to(c_ptr, (16,))
    c_ptr_5 = (lp5 + a_ptr_2)
    col_offsets = tl.arange(0, 128)
    mask_6 = col_offsets < mask
    lp6 = tl.expand_dims(a_ptr_3, 1)
    a_row = tl.broadcast_to(lp6, (16, 128))
    lp8 = tl.expand_dims(col_offsets, 0)
    lp7 = tl.broadcast_to(lp8, (16, 128))
    a_row_7 = (a_row + lp7)
    lp10 = tl.expand_dims(mask_6, 0)
    lp9 = tl.broadcast_to(lp10, (16, 128))
    lp12 = tl.expand_dims(cst, 0)
    lp11 = tl.broadcast_to(lp12, (16, 128))
    a_row_8 = tl.load(a_row_7, mask=lp9, other=lp11)
    lp13 = tl.expand_dims(b_ptr_4, 1)
    b_row = tl.broadcast_to(lp13, (16, 128))
    lp15 = tl.expand_dims(col_offsets, 0)
    lp14 = tl.broadcast_to(lp15, (16, 128))
    b_row_9 = (b_row + lp14)
    lp17 = tl.expand_dims(mask_6, 0)
    lp16 = tl.broadcast_to(lp17, (16, 128))
    lp19 = tl.expand_dims(cst, 0)
    lp18 = tl.broadcast_to(lp19, (16, 128))
    b_row_10 = tl.load(b_row_9, mask=lp16, other=lp18)
    lp21 = tl.expand_dims(cst, 0)
    lp20 = tl.broadcast_to(lp21, (16, 128))
    c_row_11 = lp20 - a_row_8
    c_row_12 = tl.exp(c_row_11)
    lp23 = tl.expand_dims(c_row, 0)
    lp22 = tl.broadcast_to(lp23, (16, 128))
    c_row_13 = c_row_12 + lp22
    lp25 = tl.expand_dims(c_row, 0)
    lp24 = tl.broadcast_to(lp25, (16, 128))
    c_row_14 = lp24 / c_row_13
    c_row_15 = a_row_8 * c_row_14
    c_row_16 = c_row_15 * b_row_10
    lp26 = tl.expand_dims(c_ptr_5, 1)
    v0 = tl.broadcast_to(lp26, (16, 128))
    lp28 = tl.expand_dims(col_offsets, 0)
    lp27 = tl.broadcast_to(lp28, (16, 128))
    v1 = (v0 + lp27)
    lp30 = tl.expand_dims(mask_6, 0)
    lp29 = tl.broadcast_to(lp30, (16, 128))
    tl.store(v1, c_row_16, mask=lp29)
    return
