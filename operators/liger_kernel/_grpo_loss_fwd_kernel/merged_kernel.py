"""Reconstructed from merged.ttir for lk047.

Specialized to spec.json and physical grid (8, 28, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 c39348bb65766597d3a059e042b6adec76c1ba8ceaf7934f199ea891599eb5ce
"""
import triton
import triton.language as tl


@triton.jit
def _grpo_loss_fwd_kernel(
    LOGITS,
    OLD_LOGP,
    REF_LOGP,
    INPUT_IDS,
    COMPLETION_MASK,
    ADVANTAGES,
    LOSS,
    LSE,
    KL,
    IS_CLIPPED,
    TEMPERATURE,
    BETA: tl.constexpr,
    EPS_LOW,
    EPS_HIGH,
    LOSS_TYPE: tl.constexpr,
    SAPO_TEMP_POS,
    SAPO_TEMP_NEG,
    L: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    LOGITS_0 = tl.full((), 57600, tl.int64)
    cst = tl.full((), 1.000000e-01, tl.float32)
    cst_1 = tl.full((), 1.000000e+00, tl.float32)
    cst_2 = tl.full((2048,), float("-inf"), tl.float32)
    cst_3 = tl.full((2048,), 256, tl.int32)
    cst_4 = tl.full((), 0.000000e+00, tl.float32)
    cst_5 = tl.full((), float("-inf"), tl.float32)
    c224_i64 = tl.full((), 224, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    off_b = tl.program_id(0)
    off_b_6 = off_b.to(tl.int64)
    lpPid = tl.program_id(1)
    lpFactor = tl.full((), 8, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 8)
    lp1 = tl.broadcast_to(lpBase, (8,))
    off_l = lp1 + lpOffsets
    off_l_7 = off_l.to(tl.int64)
    LOGITS_8 = off_b_6 * LOGITS_0
    lp2 = tl.broadcast_to(c256_i64, (8,))
    LOGITS_9 = off_l_7 * lp2
    lp3 = tl.broadcast_to(LOGITS_8, (8,))
    LOGITS_10 = lp3 + LOGITS_9
    lp4 = tl.broadcast_to(LOGITS, (8,))
    LOGITS_11 = (lp4 + LOGITS_10)
    INPUT_IDS_12 = off_b_6 * c224_i64
    lp5 = tl.broadcast_to(INPUT_IDS_12, (8,))
    INPUT_IDS_13 = lp5 + off_l_7
    lp6 = tl.broadcast_to(INPUT_IDS, (8,))
    INPUT_IDS_14 = (lp6 + INPUT_IDS_13)
    ADVANTAGES_15 = (ADVANTAGES + off_b_6)
    lp7 = tl.broadcast_to(LOSS, (8,))
    LOSS_16 = (lp7 + INPUT_IDS_13)
    lp8 = tl.broadcast_to(LSE, (8,))
    LSE_17 = (lp8 + INPUT_IDS_13)
    lp9 = tl.broadcast_to(IS_CLIPPED, (8,))
    IS_CLIPPED_18 = (lp9 + INPUT_IDS_13)
    cols = tl.arange(0, 2048)
    logits = cols < cst_3
    lp10 = tl.expand_dims(LOGITS_11, 1)
    logits_19 = tl.broadcast_to(lp10, (8, 2048))
    lp12 = tl.expand_dims(cols, 0)
    lp11 = tl.broadcast_to(lp12, (8, 2048))
    logits_20 = (logits_19 + lp11)
    lp14 = tl.expand_dims(logits, 0)
    lp13 = tl.broadcast_to(lp14, (8, 2048))
    lp16 = tl.expand_dims(cst_2, 0)
    lp15 = tl.broadcast_to(lp16, (8, 2048))
    logits_21 = tl.load(logits_20, mask=lp13, other=lp15)
    logits_22 = tl.broadcast_to(TEMPERATURE, (2048,))
    lp18 = tl.expand_dims(logits_22, 0)
    lp17 = tl.broadcast_to(lp18, (8, 2048))
    logits_23 = logits_21 / lp17
    new_m_i = tl.reshape(logits_23, (8, 2048), can_reorder=True)
    new_m_i_24 = tl.max(new_m_i, axis=1)
    lp19 = tl.broadcast_to(cst_5, (8,))
    new_m_i_25 = tl.maximum(new_m_i_24, lp19)
    lp20 = tl.broadcast_to(cst_5, (8,))
    alpha = lp20 - new_m_i_25
    alpha_26 = tl.exp(alpha)
    lp21 = tl.broadcast_to(cst_4, (8,))
    l_i = alpha_26 * lp21
    lp22 = tl.expand_dims(new_m_i_25, 1)
    l_i_27 = tl.broadcast_to(lp22, (8, 2048))
    l_i_28 = logits_23 - l_i_27
    l_i_29 = tl.exp(l_i_28)
    l_i_30 = tl.reshape(l_i_29, (8, 2048), can_reorder=True)
    l_i_31 = tl.sum(l_i_30, axis=1)
    l_i_32 = l_i + l_i_31
    lse = tl.log(l_i_32)
    lse_33 = new_m_i_25 + lse
    idx = tl.load(INPUT_IDS_14)
    x = LOGITS_10 + idx
    lp23 = tl.broadcast_to(LOGITS, (8,))
    x_34 = (lp23 + x)
    x_35 = tl.load(x_34)
    lp24 = tl.broadcast_to(TEMPERATURE, (8,))
    x_36 = x_35 / lp24
    logp = x_36 - lse_33
    lp25 = tl.broadcast_to(OLD_LOGP, (8,))
    OLD_LOGP_37 = (lp25 + INPUT_IDS_13)
    old_logp = tl.load(OLD_LOGP_37)
    coef_1 = logp - old_logp
    coef_1_38 = tl.exp(coef_1)
    advantage = tl.load(ADVANTAGES_15)
    coef_2 = cst_1 - EPS_LOW
    coef_2_39 = EPS_HIGH + cst_1
    lp26 = tl.broadcast_to(coef_2, (8,))
    lp27 = tl.broadcast_to(coef_2_39, (8,))
    coef_2_40 = tl.clamp(coef_1_38, lp26, lp27, propagate_nan=tl.PropagateNan.NONE)
    lp28 = tl.broadcast_to(advantage, (8,))
    per_token_loss1 = coef_1_38 * lp28
    lp29 = tl.broadcast_to(advantage, (8,))
    per_token_loss2 = coef_2_40 * lp29
    per_token_loss = tl.minimum(per_token_loss1, per_token_loss2)
    lp30 = tl.broadcast_to(cst_4, (8,))
    per_token_loss_41 = lp30 - per_token_loss
    lp31 = tl.broadcast_to(coef_2, (8,))
    is_low_clipped = coef_1_38 < lp31
    is_low_clipped_42 = advantage < cst_4
    lp32 = tl.broadcast_to(is_low_clipped_42, (8,))
    is_low_clipped_43 = is_low_clipped & lp32
    lp33 = tl.broadcast_to(coef_2_39, (8,))
    is_high_clipped = coef_1_38 > lp33
    is_high_clipped_44 = advantage > cst_4
    lp34 = tl.broadcast_to(is_high_clipped_44, (8,))
    is_high_clipped_45 = is_high_clipped & lp34
    is_clipped = is_low_clipped_43 | is_high_clipped_45
    lp35 = tl.broadcast_to(REF_LOGP, (8,))
    REF_LOGP_46 = (lp35 + INPUT_IDS_13)
    lp36 = tl.broadcast_to(KL, (8,))
    KL_47 = (lp36 + INPUT_IDS_13)
    ref_logp = tl.load(REF_LOGP_46)
    kl = ref_logp - logp
    kl_48 = tl.exp(kl)
    kl_49 = kl_48 - kl
    lp37 = tl.broadcast_to(cst_1, (8,))
    kl_50 = kl_49 - lp37
    lp38 = tl.broadcast_to(cst, (8,))
    per_token_loss_51 = kl_50 * lp38
    per_token_loss_52 = per_token_loss_41 + per_token_loss_51
    tl.store(KL_47, kl_50)
    tl.store(LOSS_16, per_token_loss_52)
    tl.store(LSE_17, lse_33)
    v0 = is_clipped.to(tl.float32)
    tl.store(IS_CLIPPED_18, v0)
    return
