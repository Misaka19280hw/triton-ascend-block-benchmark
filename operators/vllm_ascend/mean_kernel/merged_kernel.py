"""Reconstructed from merged.ttir for V04-04.

Specialized to spec.json and physical grid (512, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 67e6acf8ac1868f5f2ef7b25c9ac250f32ded95566636fdbb2997a65485fa5d1
"""
import triton
import triton.language as tl


@triton.jit
def mean_kernel(
    input_ptr,
    output_ptr,
    input_stride0,
    input_stride1,
    input_stride2,
    output_stride0,
    output_stride1,
    M,
    N,
    K,
    BLOCK_SIZE: tl.constexpr,
):
    cst = tl.full((16, 1024), 0.000000e+00, tl.bfloat16)
    c1024_i32 = tl.full((), 1024, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst_0 = tl.full((16,), 0.000000e+00, tl.float32)
    q = tl.program_id(0)
    width = tl.full((), 16, tl.int32)
    pid = q * width
    n_offsets = tl.arange(0, 1024)
    mask = tl.broadcast_to(N, (1024,))
    rows = tl.arange(0, 16)
    base = tl.broadcast_to(pid, (16,))
    pids = base + rows
    limits = tl.broadcast_to(M, (16,))
    valid = pids < limits
    valid_col = tl.expand_dims(valid, 1)
    valid_tile = tl.broadcast_to(valid_col, (16, 1024))
    strides = tl.broadcast_to(input_stride0, (16,))
    input_idx = pids * strides
    row_offsets = tl.expand_dims(input_idx, 1)
    input_idx_1 = tl.broadcast_to(row_offsets, (16, 1024))
    vals = tl.broadcast_to(input_ptr, (16, 1024))
    acc_3 = cst_0
    for n_start in tl.range(c0_i32, N, c1024_i32):
        n_offsets_4 = tl.broadcast_to(n_start, (1024,))
        n_offsets_5 = n_offsets_4 + n_offsets
        mask_6 = n_offsets_5 < mask
        col_offsets = tl.expand_dims(n_offsets_5, 0)
        cols = tl.broadcast_to(col_offsets, (16, 1024))
        col_mask = tl.expand_dims(mask_6, 0)
        tile_mask = tl.broadcast_to(col_mask, (16, 1024))
        safe = tile_mask & valid_tile
        input_idx_7 = input_idx_1 + cols
        vals_8 = (vals + input_idx_7)
        vals_9 = tl.load(vals_8, mask=safe, other=cst)
        acc_10 = tl.reshape(vals_9, (16, 1024), can_reorder=True)
        acc_11 = tl.sum(acc_10, axis=1, dtype=tl.bfloat16)
        acc_12 = acc_11.to(tl.float32)
        acc_13 = acc_3 + acc_12
        acc_3 = acc_13
    acc = acc_3
    mean_val = N.to(tl.float32)
    divisor = tl.broadcast_to(mean_val, (16,))
    mean_val_2 = acc / divisor
    out = tl.broadcast_to(output_ptr, (16,))
    pout = (out + pids)
    trunc = mean_val_2.to(tl.bfloat16)
    tl.store(pout, trunc, mask=valid)
    return
