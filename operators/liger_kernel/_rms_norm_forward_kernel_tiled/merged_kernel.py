"""Reconstructed from merged.ttir for lk016.

Specialized to spec.json and physical grid (56, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 d2bbb9269babde972930fac14329404cb1194632ca14957a60899d130263cc0e
"""
import triton
import triton.language as tl


@triton.jit
def _rms_norm_forward_kernel_tiled(
    Y_ptr,
    Y_row_stride,
    X_ptr,
    X_row_stride,
    W_ptr,
    RSTD_ptr,
    RSTD_row_stride,
    n_rows: tl.constexpr,
    n_cols: tl.constexpr,
    eps,
    offset,
    casting_mode: tl.constexpr,
    elementwise_affine: tl.constexpr,
    X_DTYPE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    c512_i32 = tl.full((), 512, tl.int32)
    cst = tl.full((), 4.096000e+03, tl.float32)
    cst_0 = tl.full((4096,), 0.000000e+00, tl.float32)
    cst_1 = tl.full((4096,), 4096, tl.int32)
    cst_2 = tl.full((), 0.000000e+00, tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 2, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 2)
    lpCount = tl.num_programs(0)
    num_progs = lpCount * lpFactor
    offsets = tl.arange(0, 4096)
    mask = offsets < cst_1
    W_block = tl.broadcast_to(W_ptr, (4096,))
    W_block_3 = (W_block + offsets)
    Y_block = tl.broadcast_to(offset, (4096,))
    for lpStep in tl.range(lpBase, c512_i32, num_progs):
        lpInitial = tl.broadcast_to(lpStep, (2,))
        row_idx = lpInitial + lpOffsets
        lp1 = tl.broadcast_to(Y_row_stride, (2,))
        Y_row_ptr = row_idx * lp1
        lp2 = tl.broadcast_to(Y_ptr, (2,))
        Y_row_ptr_4 = (lp2 + Y_row_ptr)
        lp3 = tl.broadcast_to(X_row_stride, (2,))
        X_row_ptr = row_idx * lp3
        lp4 = tl.broadcast_to(X_ptr, (2,))
        X_row_ptr_5 = (lp4 + X_row_ptr)
        lp5 = tl.broadcast_to(RSTD_ptr, (2,))
        RSTD_row_ptr = (lp5 + row_idx)
        lp6 = tl.expand_dims(X_row_ptr_5, 1)
        X_block = tl.broadcast_to(lp6, (2, 4096))
        lp8 = tl.expand_dims(offsets, 0)
        lp7 = tl.broadcast_to(lp8, (2, 4096))
        X_block_6 = (X_block + lp7)
        lp10 = tl.expand_dims(mask, 0)
        lp9 = tl.broadcast_to(lp10, (2, 4096))
        lp12 = tl.expand_dims(cst_0, 0)
        lp11 = tl.broadcast_to(lp12, (2, 4096))
        X_block_7 = tl.load(X_block_6, mask=lp9, other=lp11, eviction_policy='evict_first')
        sum_square = X_block_7 * X_block_7
        sum_square_8 = tl.reshape(sum_square, (2, 4096), can_reorder=True)
        sum_square_9 = tl.sum(sum_square_8, axis=1)
        lp13 = tl.broadcast_to(cst_2, (2,))
        sum_square_10 = sum_square_9 + lp13
        lp14 = tl.broadcast_to(cst, (2,))
        mean_square = sum_square_10 / lp14
        lp15 = tl.broadcast_to(eps, (2,))
        rstd = mean_square + lp15
        rstd_11 = tl.rsqrt(rstd)
        tl.store(RSTD_row_ptr, rstd_11)
        lp17 = tl.expand_dims(mask, 0)
        lp16 = tl.broadcast_to(lp17, (2, 4096))
        lp19 = tl.expand_dims(cst_0, 0)
        lp18 = tl.broadcast_to(lp19, (2, 4096))
        X_block_12 = tl.load(X_block_6, mask=lp16, other=lp18, cache_modifier='.ca')
        W_block_13 = tl.load(W_block_3, mask=mask, other=cst_0)
        lp20 = tl.expand_dims(rstd_11, 1)
        X_block_14 = tl.broadcast_to(lp20, (2, 4096))
        X_block_15 = X_block_12 * X_block_14
        Y_block_16 = Y_block + W_block_13
        lp22 = tl.expand_dims(Y_block_16, 0)
        lp21 = tl.broadcast_to(lp22, (2, 4096))
        Y_block_17 = X_block_15 * lp21
        lp23 = tl.expand_dims(Y_row_ptr_4, 1)
        v0 = tl.broadcast_to(lp23, (2, 4096))
        lp25 = tl.expand_dims(offsets, 0)
        lp24 = tl.broadcast_to(lp25, (2, 4096))
        v1 = (v0 + lp24)
        lp27 = tl.expand_dims(mask, 0)
        lp26 = tl.broadcast_to(lp27, (2, 4096))
        tl.store(v1, Y_block_17, mask=lp26)
    return
