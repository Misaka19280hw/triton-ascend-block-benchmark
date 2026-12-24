"""Reconstructed from merged.ttir for gc028.

Specialized to spec.json and physical grid (896, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 5a4fb8a96c60fd1f7314b476a48bc68ab3b7a0a26d8348e56fa797f82c1e2c62
"""
import triton
import triton.language as tl

@triton.jit
def _ttir_all(a, b):
    return a & b


@triton.jit
def grpo_bwd_kernel(
    dloss_ptr,
    dlogits_ptr,
    logits_ptr,
    ref_logp_ptr,
    input_ids_ptr,
    advantages_ptr,
    completion_mask_ptr,
    lse_ptr,
    beta,
    B,
    N,
    L,
    start_idx,
    BLOCK_SIZE: tl.constexpr,
):
    cst = tl.full((32,), 0.000000e+00, tl.bfloat16)
    cst_0 = tl.full((32,), float("-inf"), tl.bfloat16)
    c32_i64 = tl.full((), 32, tl.int64)
    c0_i64 = tl.full((), 0, tl.int64)
    cst_1 = tl.full((32,), 0.000000e+00, tl.float32)
    cst_2 = tl.full((32,), 1.000000e+00, tl.float32)
    cst_3 = tl.full((), 1.000000e+00, tl.float32)
    cst_4 = tl.full((), -1.000000e+00, tl.float32)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 16, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 16)
    lp1 = tl.broadcast_to(lpBase, (16,))
    row_idx = lp1 + lpOffsets
    lp2 = tl.broadcast_to(L, (16,))
    off_b = row_idx // lp2
    N_5 = N.to(tl.int64)
    dlogits_ptr_6 = row_idx + off_b
    dlogits_ptr_7 = dlogits_ptr_6.to(tl.int64)
    lp3 = tl.broadcast_to(N_5, (16,))
    dlogits_ptr_8 = lp3 * dlogits_ptr_7
    lp4 = tl.broadcast_to(dlogits_ptr, (16,))
    dlogits_ptr_9 = (lp4 + dlogits_ptr_8)
    base_cols = tl.arange(0, 32)
    lp5 = tl.broadcast_to(completion_mask_ptr, (16,))
    completion_mask_ptr_10 = (lp5 + row_idx)
    not_skip = tl.load(completion_mask_ptr_10)
    lp6 = tl.broadcast_to(c0_i32, (16,))
    not_skip_11 = not_skip != lp6
    v0 = not_skip_11.to(tl.int32)
    lp7 = tl.broadcast_to(c1_i32, (16,))
    v1 = v0 == lp7
    lp8 = tl.reduce(v1, 0, _ttir_all)
    if lp8:
        lp9 = tl.broadcast_to(lse_ptr, (16,))
        lse_ptr_12 = (lp9 + row_idx)
        lp10 = tl.broadcast_to(dloss_ptr, (16,))
        dloss_ptr_13 = (lp10 + row_idx)
        lp11 = tl.broadcast_to(advantages_ptr, (16,))
        advantages_ptr_14 = (lp11 + off_b)
        lp12 = tl.broadcast_to(ref_logp_ptr, (16,))
        ref_logp_ptr_15 = (lp12 + row_idx)
        lp13 = tl.broadcast_to(logits_ptr, (16,))
        logits_ptr_16 = (lp13 + dlogits_ptr_8)
        lp14 = tl.broadcast_to(c1_i32, (16,))
        input_ids_ptr_17 = off_b + lp14
        lp15 = tl.broadcast_to(start_idx, (16,))
        input_ids_ptr_18 = input_ids_ptr_17 * lp15
        input_ids_ptr_19 = row_idx + input_ids_ptr_18
        lp16 = tl.broadcast_to(input_ids_ptr, (16,))
        input_ids_ptr_20 = (lp16 + input_ids_ptr_19)
        dloss = tl.load(dloss_ptr_13)
        lse = tl.load(lse_ptr_12)
        idx = tl.load(input_ids_ptr_20)
        x = dlogits_ptr_8 + idx
        lp17 = tl.broadcast_to(logits_ptr, (16,))
        x_21 = (lp17 + x)
        x_22 = tl.load(x_21)
        x_23 = x_22.to(tl.float32)
        advantage = tl.load(advantages_ptr_14)
        ref_logp = tl.load(ref_logp_ptr_15)
        tl.debug_barrier()
        logp = x_23 - lse
        dlogp = ref_logp - logp
        dlogp_24 = tl.exp(dlogp)
        lp18 = tl.broadcast_to(cst_4, (16,))
        dlogp_25 = dlogp_24 * lp18
        lp19 = tl.broadcast_to(cst_3, (16,))
        dlogp_26 = dlogp_25 + lp19
        lp20 = tl.broadcast_to(beta, (16,))
        dlogp_27 = lp20 * dlogp_26
        dlogp_28 = dlogp_27 - advantage
        dlogp_29 = dlogp_28 * dloss
        cols = base_cols.to(tl.int64)
        mask = tl.broadcast_to(N_5, (32,))
        lp21 = tl.expand_dims(logits_ptr_16, 1)
        logits = tl.broadcast_to(lp21, (16, 32))
        lp22 = tl.expand_dims(lse, 1)
        probs = tl.broadcast_to(lp22, (16, 32))
        lp23 = tl.expand_dims(idx, 1)
        dlogits = tl.broadcast_to(lp23, (16, 32))
        lp24 = tl.expand_dims(dlogp_29, 1)
        dlogits_30 = tl.broadcast_to(lp24, (16, 32))
        lp25 = tl.expand_dims(dlogits_ptr_9, 1)
        v2 = tl.broadcast_to(lp25, (16, 32))
        for start_n in tl.range(c0_i64, N_5, c32_i64):
            cols_31 = tl.broadcast_to(start_n, (32,))
            cols_32 = cols_31 + cols
            mask_33 = cols_32 < mask
            lp27 = tl.expand_dims(cols_32, 0)
            lp26 = tl.broadcast_to(lp27, (16, 32))
            logits_34 = (logits + lp26)
            lp29 = tl.expand_dims(mask_33, 0)
            lp28 = tl.broadcast_to(lp29, (16, 32))
            lp31 = tl.expand_dims(cst_0, 0)
            lp30 = tl.broadcast_to(lp31, (16, 32))
            logits_35 = tl.load(logits_34, mask=lp28, other=lp30)
            logits_36 = logits_35.to(tl.float32)
            probs_37 = logits_36 - probs
            probs_38 = tl.exp(probs_37)
            lp33 = tl.expand_dims(cols_32, 0)
            lp32 = tl.broadcast_to(lp33, (16, 32))
            dlogits_39 = lp32 == dlogits
            lp35 = tl.expand_dims(cst_2, 0)
            lp34 = tl.broadcast_to(lp35, (16, 32))
            dlogits_40 = lp34 - probs_38
            lp37 = tl.expand_dims(cst_1, 0)
            lp36 = tl.broadcast_to(lp37, (16, 32))
            dlogits_41 = lp36 - probs_38
            dlogits_42 = tl.where(dlogits_39, dlogits_40, dlogits_41)
            dlogits_43 = dlogits_42 * dlogits_30
            lp39 = tl.expand_dims(cols_32, 0)
            lp38 = tl.broadcast_to(lp39, (16, 32))
            v3 = (v2 + lp38)
            v4 = dlogits_43.to(tl.bfloat16)
            lp41 = tl.expand_dims(mask_33, 0)
            lp40 = tl.broadcast_to(lp41, (16, 32))
            tl.store(v3, v4, mask=lp40)
    else:
        grZero = tl.full((), 0, tl.int32)
        grOne = tl.full((), 1, tl.int32)
        for grLane in tl.range(grZero, lpFactor, grOne):
            grOrig_row_idx = lpBase + grLane
            grOrig_off_b = grOrig_row_idx // L
            grOrig_N_5 = N.to(tl.int64)
            grOrig_dlogits_ptr_6 = grOrig_row_idx + grOrig_off_b
            grOrig_dlogits_ptr_7 = grOrig_dlogits_ptr_6.to(tl.int64)
            grOrig_dlogits_ptr_8 = grOrig_N_5 * grOrig_dlogits_ptr_7
            grOrig_dlogits_ptr_9 = (dlogits_ptr + grOrig_dlogits_ptr_8)
            grOrig_base_cols = tl.arange(0, 32)
            grOrig_completion_mask_ptr_10 = (completion_mask_ptr + grOrig_row_idx)
            grOrig_not_skip = tl.load(grOrig_completion_mask_ptr_10)
            grOrig_not_skip_11 = grOrig_not_skip != c0_i32
            grOrig_0 = grOrig_not_skip_11.to(tl.int32)
            grOrig_1 = grOrig_0 == c1_i32
            if grOrig_1:
                grOrig_lse_ptr_12 = (lse_ptr + grOrig_row_idx)
                grOrig_dloss_ptr_13 = (dloss_ptr + grOrig_row_idx)
                grOrig_advantages_ptr_14 = (advantages_ptr + grOrig_off_b)
                grOrig_ref_logp_ptr_15 = (ref_logp_ptr + grOrig_row_idx)
                grOrig_logits_ptr_16 = (logits_ptr + grOrig_dlogits_ptr_8)
                grOrig_input_ids_ptr_17 = grOrig_off_b + c1_i32
                grOrig_input_ids_ptr_18 = grOrig_input_ids_ptr_17 * start_idx
                grOrig_input_ids_ptr_19 = grOrig_row_idx + grOrig_input_ids_ptr_18
                grOrig_input_ids_ptr_20 = (input_ids_ptr + grOrig_input_ids_ptr_19)
                grOrig_dloss = tl.load(grOrig_dloss_ptr_13)
                grOrig_lse = tl.load(grOrig_lse_ptr_12)
                grOrig_idx = tl.load(grOrig_input_ids_ptr_20)
                grOrig_x = grOrig_dlogits_ptr_8 + grOrig_idx
                grOrig_x_21 = (logits_ptr + grOrig_x)
                grOrig_x_22 = tl.load(grOrig_x_21)
                grOrig_x_23 = grOrig_x_22.to(tl.float32)
                grOrig_advantage = tl.load(grOrig_advantages_ptr_14)
                grOrig_ref_logp = tl.load(grOrig_ref_logp_ptr_15)
                tl.debug_barrier()
                grOrig_logp = grOrig_x_23 - grOrig_lse
                grOrig_dlogp = grOrig_ref_logp - grOrig_logp
                grOrig_dlogp_24 = tl.exp(grOrig_dlogp)
                grOrig_dlogp_25 = grOrig_dlogp_24 * cst_4
                grOrig_dlogp_26 = grOrig_dlogp_25 + cst_3
                grOrig_dlogp_27 = beta * grOrig_dlogp_26
                grOrig_dlogp_28 = grOrig_dlogp_27 - grOrig_advantage
                grOrig_dlogp_29 = grOrig_dlogp_28 * grOrig_dloss
                grOrig_cols = grOrig_base_cols.to(tl.int64)
                grOrig_mask = tl.broadcast_to(grOrig_N_5, (32,))
                grOrig_logits = tl.broadcast_to(grOrig_logits_ptr_16, (32,))
                grOrig_probs = tl.broadcast_to(grOrig_lse, (32,))
                grOrig_dlogits = tl.broadcast_to(grOrig_idx, (32,))
                grOrig_dlogits_30 = tl.broadcast_to(grOrig_dlogp_29, (32,))
                grOrig_2 = tl.broadcast_to(grOrig_dlogits_ptr_9, (32,))
                for grOrig_start_n in tl.range(c0_i64, grOrig_N_5, c32_i64):
                    grOrig_cols_31 = tl.broadcast_to(grOrig_start_n, (32,))
                    grOrig_cols_32 = grOrig_cols_31 + grOrig_cols
                    grOrig_mask_33 = grOrig_cols_32 < grOrig_mask
                    grOrig_logits_34 = (grOrig_logits + grOrig_cols_32)
                    grOrig_logits_35 = tl.load(grOrig_logits_34, mask=grOrig_mask_33, other=cst_0)
                    grOrig_logits_36 = grOrig_logits_35.to(tl.float32)
                    grOrig_probs_37 = grOrig_logits_36 - grOrig_probs
                    grOrig_probs_38 = tl.exp(grOrig_probs_37)
                    grOrig_dlogits_39 = grOrig_cols_32 == grOrig_dlogits
                    grOrig_dlogits_40 = cst_2 - grOrig_probs_38
                    grOrig_dlogits_41 = cst_1 - grOrig_probs_38
                    grOrig_dlogits_42 = tl.where(grOrig_dlogits_39, grOrig_dlogits_40, grOrig_dlogits_41)
                    grOrig_dlogits_43 = grOrig_dlogits_42 * grOrig_dlogits_30
                    grOrig_3 = (grOrig_2 + grOrig_cols_32)
                    grOrig_4 = grOrig_dlogits_43.to(tl.bfloat16)
                    tl.store(grOrig_3, grOrig_4, mask=grOrig_mask_33)
            else:
                grOrig_cols__r1 = grOrig_base_cols.to(tl.int64)
                grOrig_mask__r1 = tl.broadcast_to(grOrig_N_5, (32,))
                grOrig_2__r1 = tl.broadcast_to(grOrig_dlogits_ptr_9, (32,))
                for grOrig_start_n__r1 in tl.range(c0_i64, grOrig_N_5, c32_i64):
                    grOrig_cols_12 = tl.broadcast_to(grOrig_start_n__r1, (32,))
                    grOrig_cols_13 = grOrig_cols_12 + grOrig_cols__r1
                    grOrig_mask_14 = grOrig_cols_13 < grOrig_mask__r1
                    grOrig_3__r1 = (grOrig_2__r1 + grOrig_cols_13)
                    tl.store(grOrig_3__r1, cst, mask=grOrig_mask_14)
    return
