"""Reconstructed from merged.ttir for lk046.

Specialized to spec.json and physical grid (8, 28, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 627516b16a5bbf7e65b752182c7dcff4efa01d8ff04b421a4d8ce5707aff2ebe
"""
import triton
import triton.language as tl


@triton.jit
def _selective_log_softmax_kernel(
    LOGITS,
    INPUT_IDS,
    LOG_P,
    MASK,
    TEMPERATURE,
    stride_input_ids_b,
    L: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    LOGITS_0 = tl.full((), 57600, tl.int64)
    cst = tl.full((2048,), float("-inf"), tl.float32)
    cst_1 = tl.full((2048,), 256, tl.int32)
    l_i = tl.full((), 0.000000e+00, tl.float32)
    cst_2 = tl.full((), float("-inf"), tl.float32)
    LOG_P_3 = tl.full((), 224, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    off_b = tl.program_id(0)
    off_b_4 = off_b.to(tl.int64)
    lpPid = tl.program_id(1)
    lpFactor = tl.full((), 8, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 8)
    lp1 = tl.broadcast_to(lpBase, (8,))
    off_l = lp1 + lpOffsets
    off_l_5 = off_l.to(tl.int64)
    LOGITS_6 = off_b_4 * LOGITS_0
    lp2 = tl.broadcast_to(c256_i64, (8,))
    LOGITS_7 = off_l_5 * lp2
    lp3 = tl.broadcast_to(LOGITS_6, (8,))
    LOGITS_8 = lp3 + LOGITS_7
    lp4 = tl.broadcast_to(LOGITS, (8,))
    LOGITS_9 = (lp4 + LOGITS_8)
    INPUT_IDS_10 = stride_input_ids_b.to(tl.int64)
    INPUT_IDS_11 = off_b_4 * INPUT_IDS_10
    lp5 = tl.broadcast_to(INPUT_IDS_11, (8,))
    INPUT_IDS_12 = lp5 + off_l_5
    lp6 = tl.broadcast_to(INPUT_IDS, (8,))
    INPUT_IDS_13 = (lp6 + INPUT_IDS_12)
    LOG_P_14 = off_b_4 * LOG_P_3
    lp7 = tl.broadcast_to(LOG_P_14, (8,))
    LOG_P_15 = lp7 + off_l_5
    lp8 = tl.broadcast_to(LOG_P, (8,))
    LOG_P_16 = (lp8 + LOG_P_15)
    cols = tl.arange(0, 2048)
    logits = cols < cst_1
    lp9 = tl.expand_dims(LOGITS_9, 1)
    logits_17 = tl.broadcast_to(lp9, (8, 2048))
    lp11 = tl.expand_dims(cols, 0)
    lp10 = tl.broadcast_to(lp11, (8, 2048))
    logits_18 = (logits_17 + lp10)
    lp13 = tl.expand_dims(logits, 0)
    lp12 = tl.broadcast_to(lp13, (8, 2048))
    lp15 = tl.expand_dims(cst, 0)
    lp14 = tl.broadcast_to(lp15, (8, 2048))
    logits_19 = tl.load(logits_18, mask=lp12, other=lp14)
    logits_20 = tl.broadcast_to(TEMPERATURE, (2048,))
    lp17 = tl.expand_dims(logits_20, 0)
    lp16 = tl.broadcast_to(lp17, (8, 2048))
    logits_21 = logits_19 / lp16
    new_m_i = tl.reshape(logits_21, (8, 2048), can_reorder=True)
    new_m_i_22 = tl.max(new_m_i, axis=1)
    lp18 = tl.broadcast_to(cst_2, (8,))
    new_m_i_23 = tl.maximum(new_m_i_22, lp18)
    lp19 = tl.broadcast_to(cst_2, (8,))
    alpha = lp19 - new_m_i_23
    alpha_24 = tl.exp(alpha)
    lp20 = tl.broadcast_to(l_i, (8,))
    l_i_25 = alpha_24 * lp20
    lp21 = tl.expand_dims(new_m_i_23, 1)
    l_i_26 = tl.broadcast_to(lp21, (8, 2048))
    l_i_27 = logits_21 - l_i_26
    l_i_28 = tl.exp(l_i_27)
    l_i_29 = tl.reshape(l_i_28, (8, 2048), can_reorder=True)
    l_i_30 = tl.sum(l_i_29, axis=1)
    l_i_31 = l_i_25 + l_i_30
    lse = tl.log(l_i_31)
    lse_32 = new_m_i_23 + lse
    ids = tl.load(INPUT_IDS_13)
    x = LOGITS_8 + ids
    lp22 = tl.broadcast_to(LOGITS, (8,))
    x_33 = (lp22 + x)
    x_34 = tl.load(x_33)
    lp23 = tl.broadcast_to(TEMPERATURE, (8,))
    x_35 = x_34 / lp23
    logp = x_35 - lse_32
    tl.store(LOG_P_16, logp)
    return
