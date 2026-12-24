"""Reconstructed from merged.ttir for K13-02.

Specialized to spec.json and physical grid (6, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 96f8c5c904b0e59b3d84f1cf684f3f5d04df44b2baef677107e9a1e984c2c10f
"""
import triton
import triton.language as tl


@triton.jit
def fused_gdn_gating_kernel_without_sigmoid_kernel(
    g,
    A_log,
    a,
    dt_bias,
    batch,
    seq_len,
    NUM_HEADS: tl.constexpr,
    beta: tl.constexpr,
    threshold: tl.constexpr,
    BLK_BATCHES: tl.constexpr,
    BLK_HEADS: tl.constexpr,
):
    blk_a = tl.full((8, 8), 0.000000e+00, tl.bfloat16)
    cst = tl.full((8,), 0.000000e+00, tl.bfloat16)
    softplus_x = tl.full((8, 8), 2.000000e+01, tl.float32)
    cst_0 = tl.full((8, 8), 1.000000e+00, tl.float32)
    cst_1 = tl.full((8,), 0.000000e+00, tl.float32)
    head_mask = tl.full((8,), 8, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    v0 = tl.program_id(0)
    mergeF = tl.full((), 8, tl.int32)
    mergeStart = v0 * mergeF
    mergeBase = tl.broadcast_to(mergeStart, (8, 1))
    mergeLane = tl.arange(0, 8)
    mergeLane2D = tl.expand_dims(mergeLane, 1)
    mergeRow = mergeBase + mergeLane2D
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    head_off = v2 * c8_i32
    head_off_2 = tl.arange(0, 8)
    head_off_3 = tl.broadcast_to(head_off, (8,))
    head_off_4 = head_off_3 + head_off_2
    head_mask_5 = head_off_4 < head_mask
    mergeStride = tl.broadcast_to(c8_i32, (8, 1))
    a_off = mergeRow * mergeStride
    a_off_6 = v1 * c8_i32
    mergeSeq = tl.broadcast_to(a_off_6, (8, 1))
    a_off_7 = a_off + mergeSeq
    a_off_8_orig = tl.expand_dims(head_off_4, 0)
    a_off_8 = tl.broadcast_to(a_off_8_orig, (8, 8))
    a_off_9 = tl.broadcast_to(a_off_7, (8, 8))
    a_off_10 = a_off_9 + a_off_8
    mergeBound = tl.broadcast_to(batch, (8, 1))
    a_mask = mergeRow < mergeBound
    a_mask_11_orig = tl.expand_dims(head_mask_5, 0)
    a_mask_11 = tl.broadcast_to(a_mask_11_orig, (8, 8))
    a_mask_12 = tl.broadcast_to(a_mask, (8, 8))
    a_mask_13 = a_mask_12 & a_mask_11
    blk_A_log = tl.broadcast_to(A_log, (8,))
    blk_A_log_14 = (blk_A_log + head_off_4)
    blk_A_log_15 = tl.load(blk_A_log_14, mask=head_mask_5, other=cst)
    blk_bias = tl.broadcast_to(dt_bias, (8,))
    blk_bias_16 = (blk_bias + head_off_4)
    blk_bias_17 = tl.load(blk_bias_16, mask=head_mask_5, other=cst)
    blk_a_18 = tl.broadcast_to(a, (8, 8))
    blk_a_19 = (blk_a_18 + a_off_10)
    blk_a_20 = tl.load(blk_a_19, mask=a_mask_13, other=blk_a)
    x = blk_a_20.to(tl.float32)
    x_21 = blk_bias_17.to(tl.float32)
    x_22_orig = tl.expand_dims(x_21, 0)
    x_22 = tl.broadcast_to(x_22_orig, (8, 8))
    x_23 = x + x_22
    softplus_x_24 = x_23 <= softplus_x
    softplus_x_25 = tl.exp(x_23)
    softplus_x_26 = softplus_x_25 + cst_0
    softplus_x_27 = tl.log(softplus_x_26)
    softplus_x_28 = tl.where(softplus_x_24, softplus_x_27, x_23)
    blk_g = blk_A_log_15.to(tl.float32)
    blk_g_29 = tl.exp(blk_g)
    blk_g_30 = cst_1 - blk_g_29
    blk_g_31_orig = tl.expand_dims(blk_g_30, 0)
    blk_g_31 = tl.broadcast_to(blk_g_31_orig, (8, 8))
    blk_g_32 = blk_g_31 * softplus_x_28
    v3 = tl.broadcast_to(g, (8, 8))
    v4 = (v3 + a_off_10)
    tl.store(v4, blk_g_32, mask=a_mask_13)
    return
