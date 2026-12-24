"""Reconstructed from merged.ttir for lk011.

Specialized to spec.json and physical grid (32, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 3aa57b637f53acc9340930ad7ccba4fb99c09aed19aac1679c3b6cb47d4017bb
"""
import triton
import triton.language as tl


@triton.jit
def _triton_llama4_rope_npu(
    q_ptr,
    k_ptr,
    freqs_complex_ptr,
    q_row_stride,
    k_row_stride,
    q_head_stride,
    k_head_stride,
    freqs_row_stride,
    sl,
    bs: tl.constexpr,
    n_qh: tl.constexpr,
    n_kh: tl.constexpr,
    hd: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    imag_sign: tl.constexpr,
):
    c2_i64 = tl.full((), 2, tl.int64)
    cst = tl.full((4, 32), 0.000000e+00, tl.float32)
    cst_0 = tl.full((4, 64), 0.000000e+00, tl.float32)
    cst_1 = tl.full((4,), 4, tl.int32)
    cst_2 = tl.full((8, 32), 0.000000e+00, tl.float32)
    cst_3 = tl.full((8, 64), 0.000000e+00, tl.float32)
    cst_4 = tl.full((8,), 8, tl.int32)
    cst_5 = tl.full((64,), 0.000000e+00, tl.float32)
    cst_6 = tl.full((64,), 64, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 8, tl.int32)
    lpBase = lpPid * lpFactor
    batch_idx = sl.to(tl.int64)
    j0 = tl.full((), 0, tl.int32)
    id0 = lpBase + j0
    wide0 = id0.to(tl.int64)
    batch0 = wide0 // batch_idx
    valid0 = batch0 < c2_i64
    j1 = tl.full((), 1, tl.int32)
    id1 = lpBase + j1
    wide1 = id1.to(tl.int64)
    batch1 = wide1 // batch_idx
    valid1 = batch1 < c2_i64
    all1 = valid0 & valid1
    j2 = tl.full((), 2, tl.int32)
    id2 = lpBase + j2
    wide2 = id2.to(tl.int64)
    batch2 = wide2 // batch_idx
    valid2 = batch2 < c2_i64
    all2 = all1 & valid2
    j3 = tl.full((), 3, tl.int32)
    id3 = lpBase + j3
    wide3 = id3.to(tl.int64)
    batch3 = wide3 // batch_idx
    valid3 = batch3 < c2_i64
    all3 = all2 & valid3
    j4 = tl.full((), 4, tl.int32)
    id4 = lpBase + j4
    wide4 = id4.to(tl.int64)
    batch4 = wide4 // batch_idx
    valid4 = batch4 < c2_i64
    all4 = all3 & valid4
    j5 = tl.full((), 5, tl.int32)
    id5 = lpBase + j5
    wide5 = id5.to(tl.int64)
    batch5 = wide5 // batch_idx
    valid5 = batch5 < c2_i64
    all5 = all4 & valid5
    j6 = tl.full((), 6, tl.int32)
    id6 = lpBase + j6
    wide6 = id6.to(tl.int64)
    batch6 = wide6 // batch_idx
    valid6 = batch6 < c2_i64
    all6 = all5 & valid6
    j7 = tl.full((), 7, tl.int32)
    id7 = lpBase + j7
    wide7 = id7.to(tl.int64)
    batch7 = wide7 // batch_idx
    valid7 = batch7 < c2_i64
    all7 = all6 & valid7
    if all7:
        lpOffsets = tl.arange(0, 8)
        lp1 = tl.broadcast_to(lpBase, (8,))
        pid = lp1 + lpOffsets
        pid_7 = pid.to(tl.int64)
        lp3 = tl.broadcast_to(batch_idx, (8,))
        seq_idx = pid_7 % lp3
        q_base = q_row_stride.to(tl.int64)
        lp6 = tl.broadcast_to(q_base, (8,))
        q_base_9 = pid_7 * lp6
        lp7 = tl.broadcast_to(q_ptr, (8,))
        q_base_10 = (lp7 + q_base_9)
        k_base = k_row_stride.to(tl.int64)
        lp8 = tl.broadcast_to(k_base, (8,))
        k_base_11 = pid_7 * lp8
        lp9 = tl.broadcast_to(k_ptr, (8,))
        k_base_12 = (lp9 + k_base_11)
        freq_base = freqs_row_stride.to(tl.int64)
        lp10 = tl.broadcast_to(freq_base, (8,))
        freq_base_13 = seq_idx * lp10
        hd_idx = tl.arange(0, 64)
        hd_mask = hd_idx < cst_6
        lp11 = tl.broadcast_to(freqs_complex_ptr, (8,))
        freqs_complex = (lp11 + freq_base_13)
        lp12 = tl.expand_dims(freqs_complex, 1)
        freqs_complex_14 = tl.broadcast_to(lp12, (8, 64))
        lp14 = tl.expand_dims(hd_idx, 0)
        lp13 = tl.broadcast_to(lp14, (8, 64))
        freqs_complex_15 = (freqs_complex_14 + lp13)
        lp16 = tl.expand_dims(hd_mask, 0)
        lp15 = tl.broadcast_to(lp16, (8, 64))
        lp18 = tl.expand_dims(cst_5, 0)
        lp17 = tl.broadcast_to(lp18, (8, 64))
        freqs_complex_16 = tl.load(freqs_complex_15, mask=lp15, other=lp17)
        freqs_complex_17 = tl.reshape(freqs_complex_16, (8, 32, 2), can_reorder=True)
        outLHS, outRHS = tl.split(freqs_complex_17)
        qh_idx = tl.arange(0, 8)
        qh_mask = qh_idx < cst_4
        block_mask = tl.expand_dims(qh_mask, 1)
        block_mask_18 = tl.expand_dims(hd_mask, 0)
        block_mask_19 = tl.broadcast_to(block_mask, (8, 64))
        block_mask_20 = tl.broadcast_to(block_mask_18, (8, 64))
        block_mask_21 = block_mask_19 & block_mask_20
        head_ptr = tl.expand_dims(qh_idx, 1)
        head_ptr_22 = tl.broadcast_to(q_head_stride, (8, 1))
        head_ptr_23 = head_ptr * head_ptr_22
        lp19 = tl.expand_dims(q_base_10, 1)
        lp20 = tl.expand_dims(lp19, 2)
        head_ptr_24 = tl.broadcast_to(lp20, (8, 8, 1))
        lp22 = tl.expand_dims(head_ptr_23, 0)
        lp21 = tl.broadcast_to(lp22, (8, 8, 1))
        head_ptr_25 = (head_ptr_24 + lp21)
        q_pair = tl.expand_dims(hd_idx, 0)
        q_pair_26 = tl.broadcast_to(head_ptr_25, (8, 8, 64))
        q_pair_27 = tl.broadcast_to(q_pair, (8, 64))
        lp24 = tl.expand_dims(q_pair_27, 0)
        lp23 = tl.broadcast_to(lp24, (8, 8, 64))
        q_pair_28 = (q_pair_26 + lp23)
        lp26 = tl.expand_dims(block_mask_21, 0)
        lp25 = tl.broadcast_to(lp26, (8, 8, 64))
        lp28 = tl.expand_dims(cst_3, 0)
        lp27 = tl.broadcast_to(lp28, (8, 8, 64))
        q_pair_29 = tl.load(q_pair_28, mask=lp25, other=lp27)
        q_pair_30 = tl.reshape(q_pair_29, (8, 8, 32, 2), can_reorder=True)
        outLHS_31, outRHS_32 = tl.split(q_pair_30)
        new_real = tl.expand_dims(outRHS, 1)
        new_real_33 = tl.broadcast_to(new_real, (8, 8, 32))
        new_real_34 = outRHS_32 * new_real_33
        lp30 = tl.expand_dims(cst_2, 0)
        lp29 = tl.broadcast_to(lp30, (8, 8, 32))
        new_real_35 = lp29 - new_real_34
        new_real_36 = tl.expand_dims(outLHS, 1)
        new_real_37 = tl.broadcast_to(new_real_36, (8, 8, 32))
        new_real_38 = tl.fma(outLHS_31, new_real_37, new_real_35)
        new_imag = outRHS_32 * new_real_37
        new_imag_39 = tl.fma(outLHS_31, new_real_33, new_imag)
        c = tl.join(new_real_38, new_imag_39)
        new_q_pair = tl.reshape(c, (8, 8, 64))
        lp32 = tl.expand_dims(block_mask_21, 0)
        lp31 = tl.broadcast_to(lp32, (8, 8, 64))
        tl.store(q_pair_28, new_q_pair, mask=lp31)
        kh_idx = tl.arange(0, 4)
        kh_mask = kh_idx < cst_1
        block_mask_40 = tl.expand_dims(kh_mask, 1)
        block_mask_41 = tl.broadcast_to(block_mask_40, (4, 64))
        block_mask_42 = tl.broadcast_to(block_mask_18, (4, 64))
        block_mask_43 = block_mask_41 & block_mask_42
        head_ptr_44 = tl.expand_dims(kh_idx, 1)
        head_ptr_45 = tl.broadcast_to(k_head_stride, (4, 1))
        head_ptr_46 = head_ptr_44 * head_ptr_45
        lp33 = tl.expand_dims(k_base_12, 1)
        lp34 = tl.expand_dims(lp33, 2)
        head_ptr_47 = tl.broadcast_to(lp34, (8, 4, 1))
        lp36 = tl.expand_dims(head_ptr_46, 0)
        lp35 = tl.broadcast_to(lp36, (8, 4, 1))
        head_ptr_48 = (head_ptr_47 + lp35)
        k_pair = tl.broadcast_to(head_ptr_48, (8, 4, 64))
        k_pair_49 = tl.broadcast_to(q_pair, (4, 64))
        lp38 = tl.expand_dims(k_pair_49, 0)
        lp37 = tl.broadcast_to(lp38, (8, 4, 64))
        k_pair_50 = (k_pair + lp37)
        lp40 = tl.expand_dims(block_mask_43, 0)
        lp39 = tl.broadcast_to(lp40, (8, 4, 64))
        lp42 = tl.expand_dims(cst_0, 0)
        lp41 = tl.broadcast_to(lp42, (8, 4, 64))
        k_pair_51 = tl.load(k_pair_50, mask=lp39, other=lp41)
        k_pair_52 = tl.reshape(k_pair_51, (8, 4, 32, 2), can_reorder=True)
        outLHS_53, outRHS_54 = tl.split(k_pair_52)
        new_real_55 = tl.broadcast_to(new_real, (8, 4, 32))
        new_real_56 = outRHS_54 * new_real_55
        lp44 = tl.expand_dims(cst, 0)
        lp43 = tl.broadcast_to(lp44, (8, 4, 32))
        new_real_57 = lp43 - new_real_56
        new_real_58 = tl.broadcast_to(new_real_36, (8, 4, 32))
        new_real_59 = tl.fma(outLHS_53, new_real_58, new_real_57)
        new_imag_60 = outRHS_54 * new_real_58
        new_imag_61 = tl.fma(outLHS_53, new_real_55, new_imag_60)
        c_62 = tl.join(new_real_59, new_imag_61)
        new_k_pair = tl.reshape(c_62, (8, 4, 64))
        lp46 = tl.expand_dims(block_mask_43, 0)
        lp45 = tl.broadcast_to(lp46, (8, 4, 64))
        tl.store(k_pair_50, new_k_pair, mask=lp45)
    else:
        for j in tl.range(j0, lpFactor, j1):
            pid__r1 = lpBase + j
            pid_7__r1 = pid__r1.to(tl.int64)
            batch_idx_8 = pid_7__r1 // batch_idx
            seq_idx__r1 = pid_7__r1 % batch_idx
            valid = batch_idx_8 < c2_i64
            if valid:
                q_base__r1 = q_row_stride.to(tl.int64)
                q_base_9__r1 = pid_7__r1 * q_base__r1
                q_base_10__r1 = (q_ptr + q_base_9__r1)
                k_base__r1 = k_row_stride.to(tl.int64)
                k_base_11__r1 = pid_7__r1 * k_base__r1
                k_base_12__r1 = (k_ptr + k_base_11__r1)
                freq_base__r1 = freqs_row_stride.to(tl.int64)
                freq_base_13__r1 = seq_idx__r1 * freq_base__r1
                hd_idx__r1 = tl.arange(0, 64)
                hd_mask__r1 = hd_idx__r1 < cst_6
                freqs_complex__r1 = (freqs_complex_ptr + freq_base_13__r1)
                freqs_complex_14__r1 = tl.broadcast_to(freqs_complex__r1, (64,))
                freqs_complex_15__r1 = (freqs_complex_14__r1 + hd_idx__r1)
                freqs_complex_16__r1 = tl.load(freqs_complex_15__r1, mask=hd_mask__r1, other=cst_5)
                freqs_complex_17__r1 = tl.reshape(freqs_complex_16__r1, (32, 2), can_reorder=True)
                outLHS__r1, outRHS__r1 = tl.split(freqs_complex_17__r1)
                qh_idx__r1 = tl.arange(0, 8)
                qh_mask__r1 = qh_idx__r1 < cst_4
                block_mask__r1 = tl.expand_dims(qh_mask__r1, 1)
                block_mask_18__r1 = tl.expand_dims(hd_mask__r1, 0)
                block_mask_19__r1 = tl.broadcast_to(block_mask__r1, (8, 64))
                block_mask_20__r1 = tl.broadcast_to(block_mask_18__r1, (8, 64))
                block_mask_21__r1 = block_mask_19__r1 & block_mask_20__r1
                head_ptr__r1 = tl.expand_dims(qh_idx__r1, 1)
                head_ptr_22__r1 = tl.broadcast_to(q_head_stride, (8, 1))
                head_ptr_23__r1 = head_ptr__r1 * head_ptr_22__r1
                head_ptr_24__r1 = tl.broadcast_to(q_base_10__r1, (8, 1))
                head_ptr_25__r1 = (head_ptr_24__r1 + head_ptr_23__r1)
                q_pair__r1 = tl.expand_dims(hd_idx__r1, 0)
                q_pair_26__r1 = tl.broadcast_to(head_ptr_25__r1, (8, 64))
                q_pair_27__r1 = tl.broadcast_to(q_pair__r1, (8, 64))
                q_pair_28__r1 = (q_pair_26__r1 + q_pair_27__r1)
                q_pair_29__r1 = tl.load(q_pair_28__r1, mask=block_mask_21__r1, other=cst_3)
                q_pair_30__r1 = tl.reshape(q_pair_29__r1, (8, 32, 2), can_reorder=True)
                outLHS_31__r1, outRHS_32__r1 = tl.split(q_pair_30__r1)
                new_real__r1 = tl.expand_dims(outRHS__r1, 0)
                new_real_33__r1 = tl.broadcast_to(new_real__r1, (8, 32))
                new_real_34__r1 = outRHS_32__r1 * new_real_33__r1
                new_real_35__r1 = cst_2 - new_real_34__r1
                new_real_36__r1 = tl.expand_dims(outLHS__r1, 0)
                new_real_37__r1 = tl.broadcast_to(new_real_36__r1, (8, 32))
                new_real_38__r1 = tl.fma(outLHS_31__r1, new_real_37__r1, new_real_35__r1)
                new_imag__r1 = outRHS_32__r1 * new_real_37__r1
                new_imag_39__r1 = tl.fma(outLHS_31__r1, new_real_33__r1, new_imag__r1)
                c__r1 = tl.join(new_real_38__r1, new_imag_39__r1)
                new_q_pair__r1 = tl.reshape(c__r1, (8, 64))
                tl.store(q_pair_28__r1, new_q_pair__r1, mask=block_mask_21__r1)
                kh_idx__r1 = tl.arange(0, 4)
                kh_mask__r1 = kh_idx__r1 < cst_1
                block_mask_40__r1 = tl.expand_dims(kh_mask__r1, 1)
                block_mask_41__r1 = tl.broadcast_to(block_mask_40__r1, (4, 64))
                block_mask_42__r1 = tl.broadcast_to(block_mask_18__r1, (4, 64))
                block_mask_43__r1 = block_mask_41__r1 & block_mask_42__r1
                head_ptr_44__r1 = tl.expand_dims(kh_idx__r1, 1)
                head_ptr_45__r1 = tl.broadcast_to(k_head_stride, (4, 1))
                head_ptr_46__r1 = head_ptr_44__r1 * head_ptr_45__r1
                head_ptr_47__r1 = tl.broadcast_to(k_base_12__r1, (4, 1))
                head_ptr_48__r1 = (head_ptr_47__r1 + head_ptr_46__r1)
                k_pair__r1 = tl.broadcast_to(head_ptr_48__r1, (4, 64))
                k_pair_49__r1 = tl.broadcast_to(q_pair__r1, (4, 64))
                k_pair_50__r1 = (k_pair__r1 + k_pair_49__r1)
                k_pair_51__r1 = tl.load(k_pair_50__r1, mask=block_mask_43__r1, other=cst_0)
                k_pair_52__r1 = tl.reshape(k_pair_51__r1, (4, 32, 2), can_reorder=True)
                outLHS_53__r1, outRHS_54__r1 = tl.split(k_pair_52__r1)
                new_real_55__r1 = tl.broadcast_to(new_real__r1, (4, 32))
                new_real_56__r1 = outRHS_54__r1 * new_real_55__r1
                new_real_57__r1 = cst - new_real_56__r1
                new_real_58__r1 = tl.broadcast_to(new_real_36__r1, (4, 32))
                new_real_59__r1 = tl.fma(outLHS_53__r1, new_real_58__r1, new_real_57__r1)
                new_imag_60__r1 = outRHS_54__r1 * new_real_58__r1
                new_imag_61__r1 = tl.fma(outLHS_53__r1, new_real_55__r1, new_imag_60__r1)
                c_62__r1 = tl.join(new_real_59__r1, new_imag_61__r1)
                new_k_pair__r1 = tl.reshape(c_62__r1, (4, 64))
                tl.store(k_pair_50__r1, new_k_pair__r1, mask=block_mask_43__r1)
    return
