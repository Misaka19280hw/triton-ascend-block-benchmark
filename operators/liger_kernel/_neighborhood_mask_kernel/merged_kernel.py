"""Reconstructed from merged.ttir for lk035.

Specialized to spec.json and physical grid (8, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 ef195e6b07e5ff1738efec7deb8df03212eb96888b56b3afa850da8504f443bb
"""
import triton
import triton.language as tl


@triton.jit
def _neighborhood_mask_kernel(
    mask_ptr,
    seq_len: tl.constexpr,
    kernel_size: tl.constexpr,
    dilation: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    num_stages: tl.constexpr,
    num_warps: tl.constexpr,
):
    end = tl.full((), 4, tl.int32)
    cst = tl.full((128,), 0.000000e+00, tl.float32)
    cst_0 = tl.full((128,), 1.000000e+00, tl.float32)
    cst_1 = tl.full((128,), 128, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    half_kernel = tl.full((), 3, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 16, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 16)
    lpInitial = tl.broadcast_to(lpBase, (16,))
    row_id = lpInitial + lpOffsets
    lp1 = tl.broadcast_to(half_kernel, (16,))
    start = row_id - lp1
    lp2 = tl.broadcast_to(c0_i32, (16,))
    start_2 = tl.maximum(start, lp2)
    lp3 = tl.broadcast_to(end, (16,))
    end_3 = row_id + lp3
    lp4 = tl.broadcast_to(c128_i32, (16,))
    end_4 = tl.minimum(end_3, lp4)
    _col_offsets = tl.arange(0, 128)
    mask = _col_offsets < cst_1
    lp5 = tl.expand_dims(start_2, 1)
    valid_neighbors = tl.broadcast_to(lp5, (16, 128))
    lp7 = tl.expand_dims(_col_offsets, 0)
    lp6 = tl.broadcast_to(lp7, (16, 128))
    valid_neighbors_5 = lp6 >= valid_neighbors
    lp8 = tl.expand_dims(end_4, 1)
    valid_neighbors_6 = tl.broadcast_to(lp8, (16, 128))
    lp10 = tl.expand_dims(_col_offsets, 0)
    lp9 = tl.broadcast_to(lp10, (16, 128))
    valid_neighbors_7 = lp9 < valid_neighbors_6
    valid_neighbors_8 = valid_neighbors_5 & valid_neighbors_7
    lp12 = tl.expand_dims(mask, 0)
    lp11 = tl.broadcast_to(lp12, (16, 128))
    mask_values = valid_neighbors_8 & lp11
    lp14 = tl.expand_dims(cst_0, 0)
    lp13 = tl.broadcast_to(lp14, (16, 128))
    lp16 = tl.expand_dims(cst, 0)
    lp15 = tl.broadcast_to(lp16, (16, 128))
    mask_values_9 = tl.where(mask_values, lp13, lp15)
    lp17 = tl.broadcast_to(c128_i32, (16,))
    base_offset = row_id * lp17
    lp18 = tl.broadcast_to(mask_ptr, (16,))
    v0 = (lp18 + base_offset)
    lp19 = tl.expand_dims(v0, 1)
    v1 = tl.broadcast_to(lp19, (16, 128))
    lp21 = tl.expand_dims(_col_offsets, 0)
    lp20 = tl.broadcast_to(lp21, (16, 128))
    v2 = (v1 + lp20)
    lp23 = tl.expand_dims(mask, 0)
    lp22 = tl.broadcast_to(lp23, (16, 128))
    tl.store(v2, mask_values_9, mask=lp22)
    return
