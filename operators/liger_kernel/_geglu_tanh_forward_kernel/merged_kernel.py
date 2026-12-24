"""Reconstructed from merged.ttir for lk042.

Specialized to spec.json and physical grid (224, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 ab3b2fdfe8b4cec2c9392187fdd0f100d29ab9b5fc45b167cb2e8ac1fe92d0b2
"""
import triton
import triton.language as tl

import triton.language.extra.cann.libdevice as _ttir_libdevice


@triton.jit
def _geglu_tanh_forward_kernel(
    a,
    b,
    c,
    stride,
    n_cols: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    cst = tl.full((128,), 0.000000e+00, tl.float32)
    geglu_a = tl.full((128,), 1.000000e+00, tl.float32)
    geglu_a_0 = tl.full((128,), 5.000000e-01, tl.float32)
    tanh_arg = tl.full((128,), 0.797884583, tl.float32)
    tanh_arg_1 = tl.full((128,), 4.471500e-02, tl.float32)
    mask = tl.full((128,), 128, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 16, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 16)
    lp1 = tl.broadcast_to(lpBase, (16,))
    program_id = lp1 + lpOffsets
    program_id_2 = program_id.to(tl.int64)
    a_3 = stride.to(tl.int64)
    lp2 = tl.broadcast_to(a_3, (16,))
    a_4 = program_id_2 * lp2
    lp3 = tl.broadcast_to(a, (16,))
    a_5 = (lp3 + a_4)
    lp4 = tl.broadcast_to(b, (16,))
    b_6 = (lp4 + a_4)
    lp5 = tl.broadcast_to(c, (16,))
    c_7 = (lp5 + a_4)
    col_offsets = tl.arange(0, 128)
    mask_8 = col_offsets < mask
    lp6 = tl.expand_dims(a_5, 1)
    a_row = tl.broadcast_to(lp6, (16, 128))
    lp8 = tl.expand_dims(col_offsets, 0)
    lp7 = tl.broadcast_to(lp8, (16, 128))
    a_row_9 = (a_row + lp7)
    lp10 = tl.expand_dims(mask_8, 0)
    lp9 = tl.broadcast_to(lp10, (16, 128))
    lp12 = tl.expand_dims(cst, 0)
    lp11 = tl.broadcast_to(lp12, (16, 128))
    a_row_10 = tl.load(a_row_9, mask=lp9, other=lp11)
    lp13 = tl.expand_dims(b_6, 1)
    b_row = tl.broadcast_to(lp13, (16, 128))
    lp15 = tl.expand_dims(col_offsets, 0)
    lp14 = tl.broadcast_to(lp15, (16, 128))
    b_row_11 = (b_row + lp14)
    lp17 = tl.expand_dims(mask_8, 0)
    lp16 = tl.broadcast_to(lp17, (16, 128))
    lp19 = tl.expand_dims(cst, 0)
    lp18 = tl.broadcast_to(lp19, (16, 128))
    b_row_12 = tl.load(b_row_11, mask=lp16, other=lp18)
    a_cubed = a_row_10 * a_row_10
    a_cubed_13 = a_cubed * a_row_10
    lp21 = tl.expand_dims(tanh_arg_1, 0)
    lp20 = tl.broadcast_to(lp21, (16, 128))
    tanh_arg_14 = a_cubed_13 * lp20
    tanh_arg_15 = a_row_10 + tanh_arg_14
    lp23 = tl.expand_dims(tanh_arg, 0)
    lp22 = tl.broadcast_to(lp23, (16, 128))
    tanh_arg_16 = tanh_arg_15 * lp22
    tanh_result = _ttir_libdevice.fast_tanhf(tanh_arg_16)
    lp25 = tl.expand_dims(geglu_a_0, 0)
    lp24 = tl.broadcast_to(lp25, (16, 128))
    geglu_a_17 = a_row_10 * lp24
    lp27 = tl.expand_dims(geglu_a, 0)
    lp26 = tl.broadcast_to(lp27, (16, 128))
    geglu_a_18 = tanh_result + lp26
    geglu_a_19 = geglu_a_17 * geglu_a_18
    c_row = geglu_a_19 * b_row_12
    lp28 = tl.expand_dims(c_7, 1)
    v0 = tl.broadcast_to(lp28, (16, 128))
    lp30 = tl.expand_dims(col_offsets, 0)
    lp29 = tl.broadcast_to(lp30, (16, 128))
    v1 = (v0 + lp29)
    lp32 = tl.expand_dims(mask_8, 0)
    lp31 = tl.broadcast_to(lp32, (16, 128))
    tl.store(v1, c_row, mask=lp31)
    return
