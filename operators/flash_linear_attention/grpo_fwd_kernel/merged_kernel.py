"""Reconstructed from merged.ttir for gc029.

Specialized to spec.json and physical grid (1792, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 95172bfc4f9676ec785a1f784ed8d0db2b1460f04cc399d6670fed5cb7377a58
"""
import triton
import triton.language as tl

@triton.jit
def _ttir_all(a, b):
    return a & b


@triton.jit
def grpo_fwd_kernel(
    logits_ptr,
    ref_logp_ptr,
    input_ids_ptr,
    advantages_ptr,
    completion_mask_ptr,
    loss_ptr,
    lse_ptr,
    beta,
    save_kl: tl.constexpr,
    B,
    M,
    N,
    L,
    start_idx,
    BLOCK_SIZE: tl.constexpr,
):
    cst = tl.full((1024,), float("-inf"), tl.bfloat16)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c0_i64 = tl.full((), 0, tl.int64)
    cst_0 = tl.full((), 1.000000e+00, tl.float32)
    cst_1 = tl.full((), 0.000000e+00, tl.float32)
    cst_2 = tl.full((), float("-inf"), tl.float32)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 8, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 8)
    lp1 = tl.broadcast_to(lpBase, (8,))
    row_idx = lp1 + lpOffsets
    lp2 = tl.broadcast_to(L, (8,))
    off_b = row_idx // lp2
    N_3 = N.to(tl.int64)
    lp3 = tl.broadcast_to(loss_ptr, (8,))
    loss_ptr_4 = (lp3 + row_idx)
    lp4 = tl.broadcast_to(completion_mask_ptr, (8,))
    completion_mask_ptr_5 = (lp4 + row_idx)
    not_skip = tl.load(completion_mask_ptr_5)
    lp5 = tl.broadcast_to(c0_i32, (8,))
    not_skip_6 = not_skip != lp5
    v0 = not_skip_6.to(tl.int32)
    lp6 = tl.broadcast_to(c1_i32, (8,))
    v1 = v0 == lp6
    lp7 = tl.reduce(v1, 0, _ttir_all)
    if lp7:
        lp8 = tl.broadcast_to(ref_logp_ptr, (8,))
        ref_logp_ptr_7 = (lp8 + row_idx)
        lp9 = tl.broadcast_to(lse_ptr, (8,))
        lse_ptr_8 = (lp9 + row_idx)
        lp10 = tl.broadcast_to(advantages_ptr, (8,))
        advantages_ptr_9 = (lp10 + off_b)
        logits_ptr_10 = row_idx + off_b
        logits_ptr_11 = logits_ptr_10.to(tl.int64)
        lp11 = tl.broadcast_to(N_3, (8,))
        logits_ptr_12 = lp11 * logits_ptr_11
        lp12 = tl.broadcast_to(logits_ptr, (8,))
        logits_ptr_13 = (lp12 + logits_ptr_12)
        lp13 = tl.broadcast_to(c1_i32, (8,))
        input_ids_ptr_14 = off_b + lp13
        lp14 = tl.broadcast_to(start_idx, (8,))
        input_ids_ptr_15 = input_ids_ptr_14 * lp14
        input_ids_ptr_16 = row_idx + input_ids_ptr_15
        lp15 = tl.broadcast_to(input_ids_ptr, (8,))
        input_ids_ptr_17 = (lp15 + input_ids_ptr_16)
        base_cols = tl.arange(0, 1024)
        cols = base_cols.to(tl.int64)
        mask = tl.broadcast_to(N_3, (1024,))
        lp16 = tl.expand_dims(logits_ptr_13, 1)
        logits = tl.broadcast_to(lp16, (8, 1024))
        lp17 = tl.broadcast_to(cst_2, (8,))
        lp18 = tl.broadcast_to(cst_1, (8,))
        m_i, l_i_25 = lp17, lp18
        for start_n in tl.range(c0_i64, N_3, c1024_i64):
            cols_26 = tl.broadcast_to(start_n, (1024,))
            cols_27 = cols_26 + cols
            mask_28 = cols_27 < mask
            lp20 = tl.expand_dims(cols_27, 0)
            lp19 = tl.broadcast_to(lp20, (8, 1024))
            logits_29 = (logits + lp19)
            lp22 = tl.expand_dims(mask_28, 0)
            lp21 = tl.broadcast_to(lp22, (8, 1024))
            lp24 = tl.expand_dims(cst, 0)
            lp23 = tl.broadcast_to(lp24, (8, 1024))
            logits_30 = tl.load(logits_29, mask=lp21, other=lp23)
            logits_31 = logits_30.to(tl.float32)
            m_ij = tl.reshape(logits_31, (8, 1024), can_reorder=True)
            m_ij_32 = tl.max(m_ij, axis=1)
            new_m_i = tl.maximum(m_i, m_ij_32)
            l_i_33 = m_i - new_m_i
            l_i_34 = tl.exp(l_i_33)
            l_i_35 = l_i_25 * l_i_34
            lp25 = tl.expand_dims(new_m_i, 1)
            l_i_36 = tl.broadcast_to(lp25, (8, 1024))
            l_i_37 = logits_31 - l_i_36
            l_i_38 = tl.exp(l_i_37)
            l_i_39 = tl.reshape(l_i_38, (8, 1024), can_reorder=True)
            l_i_40 = tl.sum(l_i_39, axis=1)
            l_i_41 = l_i_35 + l_i_40
            m_i, l_i_25 = new_m_i, l_i_41
        l_i_result0, l_i_result1 = m_i, l_i_25
        lse = tl.log(l_i_result1)
        lse_18 = lse + l_i_result0
        idx = tl.load(input_ids_ptr_17)
        x = logits_ptr_12 + idx
        lp26 = tl.broadcast_to(logits_ptr, (8,))
        x_19 = (lp26 + x)
        x_20 = tl.load(x_19)
        x_21 = x_20.to(tl.float32)
        advantage = tl.load(advantages_ptr_9)
        ref_logp = tl.load(ref_logp_ptr_7)
        logp = x_21 - lse_18
        diff = ref_logp - logp
        kl = tl.exp(diff)
        kl_22 = kl - diff
        lp27 = tl.broadcast_to(cst_0, (8,))
        kl_23 = kl_22 - lp27
        lp28 = tl.broadcast_to(beta, (8,))
        loss = kl_23 * lp28
        loss_24 = loss - advantage
        tl.store(loss_ptr_4, loss_24)
        tl.store(lse_ptr_8, lse_18)
        lp29 = tl.broadcast_to(M, (8,))
        v2 = (loss_ptr_4 + lp29)
        tl.store(v2, kl_23)
    else:
        r41Step = tl.full((), 1, tl.int32)
        for r41Lane in tl.range(c0_i32, lpFactor, r41Step):
            r41Orig_row_idx = lpBase + r41Lane
            r41Orig_off_b = r41Orig_row_idx // L
            r41Orig_N_3 = N.to(tl.int64)
            r41Orig_loss_ptr_4 = (loss_ptr + r41Orig_row_idx)
            r41Orig_completion_mask_ptr_5 = (completion_mask_ptr + r41Orig_row_idx)
            r41Orig_not_skip = tl.load(r41Orig_completion_mask_ptr_5)
            r41Orig_not_skip_6 = r41Orig_not_skip != c0_i32
            r41Orig_0 = r41Orig_not_skip_6.to(tl.int32)
            r41Orig_1 = r41Orig_0 == c1_i32
            if r41Orig_1:
                r41Orig_ref_logp_ptr_7 = (ref_logp_ptr + r41Orig_row_idx)
                r41Orig_lse_ptr_8 = (lse_ptr + r41Orig_row_idx)
                r41Orig_advantages_ptr_9 = (advantages_ptr + r41Orig_off_b)
                r41Orig_logits_ptr_10 = r41Orig_row_idx + r41Orig_off_b
                r41Orig_logits_ptr_11 = r41Orig_logits_ptr_10.to(tl.int64)
                r41Orig_logits_ptr_12 = r41Orig_N_3 * r41Orig_logits_ptr_11
                r41Orig_logits_ptr_13 = (logits_ptr + r41Orig_logits_ptr_12)
                r41Orig_input_ids_ptr_14 = r41Orig_off_b + c1_i32
                r41Orig_input_ids_ptr_15 = r41Orig_input_ids_ptr_14 * start_idx
                r41Orig_input_ids_ptr_16 = r41Orig_row_idx + r41Orig_input_ids_ptr_15
                r41Orig_input_ids_ptr_17 = (input_ids_ptr + r41Orig_input_ids_ptr_16)
                r41Orig_base_cols = tl.arange(0, 1024)
                r41Orig_cols = r41Orig_base_cols.to(tl.int64)
                r41Orig_mask = tl.broadcast_to(r41Orig_N_3, (1024,))
                r41Orig_logits = tl.broadcast_to(r41Orig_logits_ptr_13, (1024,))
                r41Orig_m_i, r41Orig_l_i_25 = cst_2, cst_1
                for r41Orig_start_n in tl.range(c0_i64, r41Orig_N_3, c1024_i64):
                    r41Orig_cols_26 = tl.broadcast_to(r41Orig_start_n, (1024,))
                    r41Orig_cols_27 = r41Orig_cols_26 + r41Orig_cols
                    r41Orig_mask_28 = r41Orig_cols_27 < r41Orig_mask
                    r41Orig_logits_29 = (r41Orig_logits + r41Orig_cols_27)
                    r41Orig_logits_30 = tl.load(r41Orig_logits_29, mask=r41Orig_mask_28, other=cst)
                    r41Orig_logits_31 = r41Orig_logits_30.to(tl.float32)
                    r41Orig_m_ij = tl.reshape(r41Orig_logits_31, (1024,), can_reorder=True)
                    r41Orig_m_ij_32 = tl.max(r41Orig_m_ij, axis=0)
                    r41Orig_new_m_i = tl.maximum(r41Orig_m_i, r41Orig_m_ij_32)
                    r41Orig_l_i_33 = r41Orig_m_i - r41Orig_new_m_i
                    r41Orig_l_i_34 = tl.exp(r41Orig_l_i_33)
                    r41Orig_l_i_35 = r41Orig_l_i_25 * r41Orig_l_i_34
                    r41Orig_l_i_36 = tl.broadcast_to(r41Orig_new_m_i, (1024,))
                    r41Orig_l_i_37 = r41Orig_logits_31 - r41Orig_l_i_36
                    r41Orig_l_i_38 = tl.exp(r41Orig_l_i_37)
                    r41Orig_l_i_39 = tl.reshape(r41Orig_l_i_38, (1024,), can_reorder=True)
                    r41Orig_l_i_40 = tl.sum(r41Orig_l_i_39, axis=0)
                    r41Orig_l_i_41 = r41Orig_l_i_35 + r41Orig_l_i_40
                    r41Orig_m_i, r41Orig_l_i_25 = r41Orig_new_m_i, r41Orig_l_i_41
                r41Orig_l_i_result0, r41Orig_l_i_result1 = r41Orig_m_i, r41Orig_l_i_25
                r41Orig_lse = tl.log(r41Orig_l_i_result1)
                r41Orig_lse_18 = r41Orig_lse + r41Orig_l_i_result0
                r41Orig_idx = tl.load(r41Orig_input_ids_ptr_17)
                r41Orig_x = r41Orig_logits_ptr_12 + r41Orig_idx
                r41Orig_x_19 = (logits_ptr + r41Orig_x)
                r41Orig_x_20 = tl.load(r41Orig_x_19)
                r41Orig_x_21 = r41Orig_x_20.to(tl.float32)
                r41Orig_advantage = tl.load(r41Orig_advantages_ptr_9)
                r41Orig_ref_logp = tl.load(r41Orig_ref_logp_ptr_7)
                r41Orig_logp = r41Orig_x_21 - r41Orig_lse_18
                r41Orig_diff = r41Orig_ref_logp - r41Orig_logp
                r41Orig_kl = tl.exp(r41Orig_diff)
                r41Orig_kl_22 = r41Orig_kl - r41Orig_diff
                r41Orig_kl_23 = r41Orig_kl_22 - cst_0
                r41Orig_loss = r41Orig_kl_23 * beta
                r41Orig_loss_24 = r41Orig_loss - r41Orig_advantage
                tl.store(r41Orig_loss_ptr_4, r41Orig_loss_24)
                tl.store(r41Orig_lse_ptr_8, r41Orig_lse_18)
                r41Orig_2 = (r41Orig_loss_ptr_4 + M)
                tl.store(r41Orig_2, r41Orig_kl_23)
            else:
                tl.store(r41Orig_loss_ptr_4, cst_1)
                r41Orig_2__r1 = (r41Orig_loss_ptr_4 + M)
                tl.store(r41Orig_2__r1, cst_1)
    return
