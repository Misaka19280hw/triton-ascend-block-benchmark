"""Reconstructed from merged.ttir for sg011.

Specialized to spec.json and physical grid (7, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 8f4333e60a20932d0532e653de3abca4d20fba80e979074487ccf47c57b56234
"""
import triton
import triton.language as tl


@triton.jit
def fused_gdn_gating_kernel(
    g,
    beta_output,
    A_log,
    a,
    b,
    dt_bias,
    seq_len,
    NUM_HEADS: tl.constexpr,
    NUM_BATCHES: tl.constexpr,
    beta: tl.constexpr,
    threshold: tl.constexpr,
    BLK_HEADS: tl.constexpr,
    COL_ITER: tl.constexpr,
    BLK_BATCHES: tl.constexpr,
    ROW_ITER: tl.constexpr,
):
    c56_i32 = tl.full((), 56, tl.int32)
    cst = tl.full((8, 8), 0.000000e+00, tl.float32)
    cst_0 = tl.full((8, 8), 0.000000e+00, tl.bfloat16)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst_1 = tl.full((8, 8), 2.000000e+01, tl.float32)
    cst_2 = tl.full((8, 8), 1.000000e+00, tl.float32)
    cst_3 = tl.full((8,), 0.000000e+00, tl.float32)
    cst_4 = tl.full((8,), 64, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    mp = tl.program_id(0)
    mf = tl.full((), 8, tl.int32)
    v0 = mp * mf
    v1 = tl.program_id(1)
    head_off = tl.arange(0, 8)
    off = v0 * c64_i32
    off_5 = v1 * c64_i32
    off_6 = off + off_5
    mr = tl.arange(0, 8)
    ms = tl.full((8,), 64, tl.int32)
    mx = mr * ms
    mm = tl.expand_dims(mx, 1)
    md = tl.broadcast_to(mm, (8, 8))
    mb = tl.broadcast_to(off_6, (8, 8))
    off_7 = mb + md
    startP = tl.broadcast_to(v0, (8,))
    logicalP = startP + mr
    limitP = tl.broadcast_to(c56_i32, (8,))
    mask = logicalP < limitP
    mask_expanded = tl.expand_dims(mask, 1)
    mask_8 = tl.broadcast_to(mask_expanded, (8, 8))
    blk_A_log = tl.broadcast_to(A_log, (8,))
    blk_a = tl.broadcast_to(a, (8, 8))
    blk_b = tl.broadcast_to(b, (8, 8))
    blk_bias = tl.broadcast_to(dt_bias, (8,))
    v2 = tl.broadcast_to(g, (8, 8))
    v3 = tl.broadcast_to(beta_output, (8, 8))
    for col_idx in tl.range(c0_i32, c8_i32, c1_i32):
        head_off_9 = col_idx * c8_i32
        head_off_10 = tl.broadcast_to(head_off_9, (8,))
        head_off_11 = head_off_10 + head_off
        m_off_12 = tl.expand_dims(head_off_11, 0)
        off_12 = tl.broadcast_to(m_off_12, (8, 8))
        off_13 = off_7 + off_12
        head_mask = head_off_11 < cst_4
        m_mask_14 = tl.expand_dims(head_mask, 0)
        mask_14 = tl.broadcast_to(m_mask_14, (8, 8))
        mask_15 = mask_14 & mask_8
        blk_A_log_16 = (blk_A_log + head_off_11)
        blk_A_log_17 = tl.load(blk_A_log_16, mask=head_mask, other=cst_3)
        blk_a_18 = (blk_a + off_13)
        blk_a_19 = tl.load(blk_a_18, mask=mask_15, other=cst_0)
        blk_b_20 = (blk_b + off_13)
        blk_b_21 = tl.load(blk_b_20, mask=mask_15, other=cst_0)
        blk_bias_22 = (blk_bias + head_off_11)
        blk_bias_23 = tl.load(blk_bias_22, mask=head_mask, other=cst_3)
        x = blk_a_19.to(tl.float32)
        m_x_24 = tl.expand_dims(blk_bias_23, 0)
        x_24 = tl.broadcast_to(m_x_24, (8, 8))
        x_25 = x + x_24
        softplus_x = x_25 <= cst_1
        softplus_x_26 = tl.exp(x_25)
        softplus_x_27 = softplus_x_26 + cst_2
        softplus_x_28 = tl.log(softplus_x_27)
        softplus_x_29 = tl.where(softplus_x, softplus_x_28, x_25)
        blk_g = tl.exp(blk_A_log_17)
        blk_g_30 = cst_3 - blk_g
        m_blk_g_31 = tl.expand_dims(blk_g_30, 0)
        blk_g_31 = tl.broadcast_to(m_blk_g_31, (8, 8))
        blk_g_32 = blk_g_31 * softplus_x_29
        v4 = (v2 + off_13)
        tl.store(v4, blk_g_32, mask=mask_15)
        blk_beta_output = blk_b_21.to(tl.float32)
        blk_beta_output_33 = cst - blk_beta_output
        blk_beta_output_34 = tl.exp(blk_beta_output_33)
        blk_beta_output_35 = blk_beta_output_34 + cst_2
        blk_beta_output_36 = cst_2 / blk_beta_output_35
        v5 = (v3 + off_13)
        v6 = blk_beta_output_36.to(tl.bfloat16)
        tl.store(v5, v6, mask=mask_15)
    return
