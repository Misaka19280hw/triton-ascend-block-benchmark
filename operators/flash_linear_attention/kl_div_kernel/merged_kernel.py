"""Reconstructed from merged.ttir for gc020.

Specialized to spec.json and physical grid (128, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 0f6ba1be597b8494c129ced457cb5df417e9376c91d675a8085b9154b1851720
"""
import triton
import triton.language as tl


@triton.jit
def kl_div_kernel(
    logits,
    target_logits,
    loss,
    s_logits,
    s_loss,
    reduction: tl.constexpr,
    N: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    cst = tl.full((64,), 4.096000e+03, tl.float32)
    cst_0 = tl.full((), 4.096000e+03, tl.float32)
    cst_1 = tl.full((64,), 0.000000e+00, tl.float32)
    cst_2 = tl.full((64,), float("-inf"), tl.float32)
    cst_3 = tl.full((64,), 64, tl.int32)
    cst_4 = tl.full((), 0.000000e+00, tl.float32)
    cst_5 = tl.full((), float("-inf"), tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 32, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 32)
    lp1 = tl.broadcast_to(lpBase, (32,))
    i_n = lp1 + lpOffsets
    i_n_6 = i_n.to(tl.int64)
    logits_7 = s_logits.to(tl.int64)
    lp2 = tl.broadcast_to(logits_7, (32,))
    logits_8 = i_n_6 * lp2
    lp3 = tl.broadcast_to(logits, (32,))
    logits_9 = (lp3 + logits_8)
    lp4 = tl.broadcast_to(target_logits, (32,))
    target_logits_10 = (lp4 + logits_8)
    o_x = tl.arange(0, 64)
    b_sl = o_x < cst_3
    lp5 = tl.expand_dims(logits_9, 1)
    b_sl_11 = tl.broadcast_to(lp5, (32, 64))
    lp7 = tl.expand_dims(o_x, 0)
    lp6 = tl.broadcast_to(lp7, (32, 64))
    b_sl_12 = (b_sl_11 + lp6)
    lp9 = tl.expand_dims(b_sl, 0)
    lp8 = tl.broadcast_to(lp9, (32, 64))
    lp11 = tl.expand_dims(cst_2, 0)
    lp10 = tl.broadcast_to(lp11, (32, 64))
    b_sl_13 = tl.load(b_sl_12, mask=lp8, other=lp10)
    b_sm = tl.reshape(b_sl_13, (32, 64), can_reorder=True)
    b_sm_14 = tl.max(b_sm, axis=1)
    lp12 = tl.broadcast_to(cst_5, (32,))
    m_new = tl.maximum(b_sm_14, lp12)
    lp13 = tl.broadcast_to(cst_5, (32,))
    sd = lp13 - m_new
    sd_15 = tl.exp(sd)
    lp14 = tl.broadcast_to(cst_4, (32,))
    sd_16 = sd_15 * lp14
    lp15 = tl.expand_dims(m_new, 1)
    sd_17 = tl.broadcast_to(lp15, (32, 64))
    sd_18 = b_sl_13 - sd_17
    sd_19 = tl.exp(sd_18)
    sd_20 = tl.reshape(sd_19, (32, 64), can_reorder=True)
    sd_21 = tl.sum(sd_20, axis=1)
    sd_22 = sd_16 + sd_21
    lp16 = tl.expand_dims(target_logits_10, 1)
    b_tl = tl.broadcast_to(lp16, (32, 64))
    lp18 = tl.expand_dims(o_x, 0)
    lp17 = tl.broadcast_to(lp18, (32, 64))
    b_tl_23 = (b_tl + lp17)
    lp20 = tl.expand_dims(b_sl, 0)
    lp19 = tl.broadcast_to(lp20, (32, 64))
    lp22 = tl.expand_dims(cst_2, 0)
    lp21 = tl.broadcast_to(lp22, (32, 64))
    b_tl_24 = tl.load(b_tl_23, mask=lp19, other=lp21)
    b_tm = tl.reshape(b_tl_24, (32, 64), can_reorder=True)
    b_tm_25 = tl.max(b_tm, axis=1)
    lp23 = tl.broadcast_to(cst_5, (32,))
    m_new_26 = tl.maximum(b_tm_25, lp23)
    lp24 = tl.broadcast_to(cst_5, (32,))
    td = lp24 - m_new_26
    td_27 = tl.exp(td)
    lp25 = tl.broadcast_to(cst_4, (32,))
    td_28 = td_27 * lp25
    lp26 = tl.expand_dims(m_new_26, 1)
    td_29 = tl.broadcast_to(lp26, (32, 64))
    td_30 = b_tl_24 - td_29
    td_31 = tl.exp(td_30)
    td_32 = tl.reshape(td_31, (32, 64), can_reorder=True)
    td_33 = tl.sum(td_32, axis=1)
    td_34 = td_28 + td_33
    b_sp_log = tl.log(sd_22)
    lp27 = tl.expand_dims(b_sp_log, 1)
    b_sp_log_35 = tl.broadcast_to(lp27, (32, 64))
    b_sp_log_36 = sd_18 - b_sp_log_35
    b_tp_log = tl.log(td_34)
    lp28 = tl.expand_dims(b_tp_log, 1)
    b_tp_log_37 = tl.broadcast_to(lp28, (32, 64))
    b_tp_log_38 = td_30 - b_tp_log_37
    b_sp = tl.exp(b_sp_log_36)
    b_tp = tl.exp(b_tp_log_38)
    b_kl = b_tp_log_38 - b_sp_log_36
    b_kl_39 = b_tp * b_kl
    lp30 = tl.expand_dims(b_sl, 0)
    lp29 = tl.broadcast_to(lp30, (32, 64))
    lp32 = tl.expand_dims(cst_1, 0)
    lp31 = tl.broadcast_to(lp32, (32, 64))
    b_kl_40 = tl.where(lp29, b_kl_39, lp31)
    lp34 = tl.expand_dims(cst_1, 0)
    lp33 = tl.broadcast_to(lp34, (32, 64))
    b_dl = lp33 - b_tp
    b_dl_41 = b_dl + b_sp
    b_loss = tl.reshape(b_kl_40, (32, 64), can_reorder=True)
    b_loss_42 = tl.sum(b_loss, axis=1)
    lp35 = tl.broadcast_to(cst_4, (32,))
    b_loss_43 = b_loss_42 + lp35
    lp37 = tl.expand_dims(cst, 0)
    lp36 = tl.broadcast_to(lp37, (32, 64))
    b_dl_44 = b_dl_41 / lp36
    lp39 = tl.expand_dims(b_sl, 0)
    lp38 = tl.broadcast_to(lp39, (32, 64))
    tl.store(b_sl_12, b_dl_44, mask=lp38)
    lp40 = tl.broadcast_to(cst_0, (32,))
    b_loss_45 = b_loss_43 / lp40
    lp41 = tl.broadcast_to(loss, (32,))
    v0 = (lp41 + i_n_6)
    tl.store(v0, b_loss_45)
    return
