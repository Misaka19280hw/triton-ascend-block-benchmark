"""Reconstructed from merged.ttir for gc023.

Specialized to spec.json and physical grid (272, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 06884d257088b0ebcbbe1680434d10dee891ecf17e56e789857508c830719641
"""
import triton
import triton.language as tl

@triton.jit
def _ttir_any(a, b):
    return a | b


@triton.jit
def cross_entropy_kernel(
    logits,
    lse,
    target,
    loss,
    total,
    ignore_index,
    label_smoothing: tl.constexpr,
    logit_scale: tl.constexpr,
    logit_softcapping: tl.constexpr,
    reduction: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
):
    cst = tl.full((), -1.000000e+00, tl.float32)
    cst_0 = tl.full((64,), float("-inf"), tl.float32)
    cst_1 = tl.full((64,), 0.000000e+00, tl.float32)
    cst_2 = tl.full((64,), 64, tl.int32)
    logits_3 = tl.full((), 64, tl.int64)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 4, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 4)
    lp1 = tl.broadcast_to(lpBase, (4,))
    i_n = lp1 + lpOffsets
    i_n_4 = i_n.to(tl.int64)
    lp2 = tl.broadcast_to(target, (4,))
    b_y = (lp2 + i_n_4)
    b_y_5 = tl.load(b_y)
    lp3 = tl.broadcast_to(logits_3, (4,))
    logits_6 = i_n_4 * lp3
    lp4 = tl.broadcast_to(logits, (4,))
    logits_7 = (lp4 + logits_6)
    v0 = ignore_index.to(tl.int64)
    lp5 = tl.broadcast_to(v0, (4,))
    v1 = b_y_5 == lp5
    hasIgnored = tl.reduce(v1, 0, _ttir_any)
    if hasIgnored:
        lossZero = tl.full((), 0, tl.int32)
        lossStep = tl.full((), 1, tl.int32)
        for lossLane in tl.range(lossZero, lpFactor, lossStep):
            orig_i_n = lpBase + lossLane
            orig_i_n_4 = orig_i_n.to(tl.int64)
            orig_b_y = (target + orig_i_n_4)
            orig_b_y_5 = tl.load(orig_b_y)
            orig_logits_6 = orig_i_n_4 * logits_3
            orig_logits_7 = (logits + orig_logits_6)
            orig_0 = ignore_index.to(tl.int64)
            orig_1 = orig_b_y_5 == orig_0
            if orig_1:
                orig_o_v = tl.arange(0, 64)
                orig_2 = orig_o_v < cst_2
                orig_3 = tl.broadcast_to(orig_logits_7, (64,))
                orig_4 = (orig_3 + orig_o_v)
                tl.store(orig_4, cst_1, mask=orig_2)
            else:
                orig_b_l = orig_logits_6 + orig_b_y_5
                orig_b_l_8 = (logits + orig_b_l)
                orig_b_l_9 = tl.load(orig_b_l_8)
                orig_b_lse = (lse + orig_i_n_4)
                orig_b_lse_10 = tl.load(orig_b_lse)
                orig_b_loss = orig_b_lse_10 - orig_b_l_9
                tl.debug_barrier()
                orig_o_v_11 = tl.arange(0, 64)
                orig_b_logits = orig_o_v_11 < cst_2
                orig_b_logits_12 = tl.broadcast_to(orig_logits_7, (64,))
                orig_b_logits_13 = (orig_b_logits_12 + orig_o_v_11)
                orig_b_logits_14 = tl.load(orig_b_logits_13, mask=orig_b_logits, other=cst_0)
                orig_b_p = tl.broadcast_to(orig_b_lse_10, (64,))
                orig_b_p_15 = orig_b_logits_14 - orig_b_p
                orig_b_p_16 = tl.exp(orig_b_p_15)
                orig_b_p_17 = total.to(tl.float32)
                orig_b_p_18 = tl.broadcast_to(orig_b_p_17, (64,))
                orig_b_p_19 = orig_b_p_16 / orig_b_p_18
                tl.store(orig_b_logits_13, orig_b_p_19, mask=orig_b_logits)
                tl.debug_barrier()
                orig_b_l_20 = tl.load(orig_b_l_8)
                orig_b_loss_21 = orig_b_loss / orig_b_p_17
                orig_b_l_22 = cst / orig_b_p_17
                orig_b_l_23 = orig_b_l_20 + orig_b_l_22
                orig_5 = (loss + orig_i_n_4)
                tl.store(orig_5, orig_b_loss_21)
                tl.store(orig_b_l_8, orig_b_l_23)
    else:
        b_l = logits_6 + b_y_5
        lp6 = tl.broadcast_to(logits, (4,))
        b_l_8 = (lp6 + b_l)
        b_l_9 = tl.load(b_l_8)
        lp7 = tl.broadcast_to(lse, (4,))
        b_lse = (lp7 + i_n_4)
        b_lse_10 = tl.load(b_lse)
        b_loss = b_lse_10 - b_l_9
        tl.debug_barrier()
        o_v_11 = tl.arange(0, 64)
        b_logits = o_v_11 < cst_2
        lp8 = tl.expand_dims(logits_7, 1)
        b_logits_12 = tl.broadcast_to(lp8, (4, 64))
        lp10 = tl.expand_dims(o_v_11, 0)
        lp9 = tl.broadcast_to(lp10, (4, 64))
        b_logits_13 = (b_logits_12 + lp9)
        lp12 = tl.expand_dims(b_logits, 0)
        lp11 = tl.broadcast_to(lp12, (4, 64))
        lp14 = tl.expand_dims(cst_0, 0)
        lp13 = tl.broadcast_to(lp14, (4, 64))
        b_logits_14 = tl.load(b_logits_13, mask=lp11, other=lp13)
        lp15 = tl.expand_dims(b_lse_10, 1)
        b_p = tl.broadcast_to(lp15, (4, 64))
        b_p_15 = b_logits_14 - b_p
        b_p_16 = tl.exp(b_p_15)
        b_p_17 = total.to(tl.float32)
        b_p_18 = tl.broadcast_to(b_p_17, (64,))
        lp17 = tl.expand_dims(b_p_18, 0)
        lp16 = tl.broadcast_to(lp17, (4, 64))
        b_p_19 = b_p_16 / lp16
        lp19 = tl.expand_dims(b_logits, 0)
        lp18 = tl.broadcast_to(lp19, (4, 64))
        tl.store(b_logits_13, b_p_19, mask=lp18)
        tl.debug_barrier()
        b_l_20 = tl.load(b_l_8)
        lp20 = tl.broadcast_to(b_p_17, (4,))
        b_loss_21 = b_loss / lp20
        b_l_22 = cst / b_p_17
        lp21 = tl.broadcast_to(b_l_22, (4,))
        b_l_23 = b_l_20 + lp21
        lp22 = tl.broadcast_to(loss, (4,))
        v5 = (lp22 + i_n_4)
        tl.store(v5, b_loss_21)
        tl.store(b_l_8, b_l_23)
    return
