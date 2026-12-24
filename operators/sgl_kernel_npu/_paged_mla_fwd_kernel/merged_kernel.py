"""Reconstructed from merged.ttir for sg002.

Specialized to spec.json and physical grid (28, 2, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 95084b7d1146f70222619559bef803f28ab114c4da661adae1fbfb9225da60c1
"""
import triton
import triton.language as tl


@triton.jit
def _paged_mla_fwd_kernel(
    Q,
    K_NOPE_Buffer,
    K_ROPE_Buffer,
    sm_scale,
    kv_seq_lens,
    Att_Out,
    block_table,
    stride_block_table_batch: tl.constexpr,
    stride_qbs: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_buf_knbs: tl.constexpr,
    stride_buf_knpage: tl.constexpr,
    stride_buf_knh: tl.constexpr,
    stride_buf_krbs: tl.constexpr,
    stride_buf_krpage: tl.constexpr,
    stride_buf_krh: tl.constexpr,
    stride_mid_ob: tl.constexpr,
    stride_mid_oh: tl.constexpr,
    q_heads_per_kv_head: tl.constexpr,
    q_head_num: tl.constexpr,
    BLOCK_DNOPE: tl.constexpr,
    BLOCK_DROPE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    Lkv: tl.constexpr,
    Lrope: tl.constexpr,
):
    history_max = tl.full((64,), float("-inf"), tl.float32)
    cst = tl.full((64,), 0.000000e+00, tl.float32)
    page_num = tl.full((), 127, tl.int32)
    cur_kv_head = tl.full((), 8, tl.int32)
    cst_0 = tl.full((128, 64), 0.000000e+00, tl.bfloat16)
    cst_1 = tl.full((128, 512), 0.000000e+00, tl.bfloat16)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    q_pe = tl.full((64, 64), 0.000000e+00, tl.bfloat16)
    q = tl.full((64, 512), 0.000000e+00, tl.bfloat16)
    offs_mid_o = tl.full((64, 1), 512, tl.int32)
    cst_2 = tl.full((64, 128), float("-inf"), tl.float32)
    cst_3 = tl.full((128, 1), 64, tl.int32)
    c8192_i32 = tl.full((), 8192, tl.int32)
    cst_4 = tl.full((64, 128), 0.000000e+00, tl.float32)
    cst_5 = tl.full((128, 1), 512, tl.int32)
    c65536_i32 = tl.full((), 65536, tl.int32)
    mask_qrope = tl.full((64,), 576, tl.int32)
    offset_qrope = tl.full((64,), 512, tl.int32)
    mask_qk_rope = tl.full((64,), 64, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    cst_6 = tl.full((64, 512), 0.000000e+00, tl.float32)
    cst_7 = tl.full((64, 1), 576, tl.int32)
    c73728_i32 = tl.full((), 73728, tl.int32)
    mask_qk_nope = tl.full((512,), 512, tl.int32)
    c512_i32 = tl.full((), 512, tl.int32)
    mask_h = tl.full((64,), 128, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    c16_i32 = tl.full((), 16, tl.int32)
    cur_batch = tl.program_id(0)
    mergedy = tl.program_id(1)
    factory = tl.full((), 4, tl.int32)
    cur_head_group_id = mergedy * factory
    cur_kv_head_8 = cur_head_group_id // cur_kv_head
    offset_h = cur_head_group_id * c16_i32
    offset_h_9 = tl.arange(0, 64)
    offset_h_10 = tl.broadcast_to(offset_h, (64,))
    offset_h_11 = offset_h_10 + offset_h_9
    mask_h_12 = offset_h_11 < mask_h
    offset_qk_nope = tl.arange(0, 512)
    mask_qk_nope_13 = offset_qk_nope < mask_qk_nope
    offset_q = cur_batch * c73728_i32
    offset_q_14 = tl.expand_dims(offset_h_11, 1)
    offset_q_15 = offset_q_14 * cst_7
    offset_q_16 = tl.broadcast_to(offset_q, (64, 1))
    offset_q_17 = offset_q_16 + offset_q_15
    offset_q_18 = tl.expand_dims(offset_qk_nope, 0)
    offset_q_19 = tl.broadcast_to(offset_q_17, (64, 512))
    offset_q_20 = tl.broadcast_to(offset_q_18, (64, 512))
    offset_q_21 = offset_q_19 + offset_q_20
    q_22 = tl.expand_dims(mask_h_12, 1)
    q_23 = tl.expand_dims(mask_qk_nope_13, 0)
    q_24 = tl.broadcast_to(q_22, (64, 512))
    q_25 = tl.broadcast_to(q_23, (64, 512))
    q_26 = q_24 & q_25
    q_27 = tl.broadcast_to(Q, (64, 512))
    q_28 = (q_27 + offset_q_21)
    q_29 = tl.load(q_28, mask=q_26, other=q)
    offset_qk_rope = tl.arange(0, 64)
    mask_qk_rope_30 = offset_qk_rope < mask_qk_rope
    offset_qrope_31 = offset_qk_rope + offset_qrope
    mask_qrope_32 = offset_qrope_31 < mask_qrope
    offset_qpe = tl.expand_dims(offset_qrope_31, 0)
    offset_qpe_33 = tl.broadcast_to(offset_q_17, (64, 64))
    offset_qpe_34 = tl.broadcast_to(offset_qpe, (64, 64))
    offset_qpe_35 = offset_qpe_33 + offset_qpe_34
    q_pe_36 = tl.expand_dims(mask_qrope_32, 0)
    q_pe_37 = tl.broadcast_to(q_22, (64, 64))
    q_pe_38 = tl.broadcast_to(q_pe_36, (64, 64))
    q_pe_39 = q_pe_37 & q_pe_38
    q_pe_40 = tl.broadcast_to(Q, (64, 64))
    q_pe_41 = (q_pe_40 + offset_qpe_35)
    q_pe_42 = tl.load(q_pe_41, mask=q_pe_39, other=q_pe)
    cur_seq_len = (kv_seq_lens + cur_batch)
    cur_seq_len_43 = tl.load(cur_seq_len)
    page_num_44 = cur_seq_len_43 + page_num
    page_num_45 = page_num_44 // c128_i32
    offset_page = tl.arange(0, 128)
    page_loc = (block_table + cur_batch)
    offset_k = tl.expand_dims(offset_page, 1)
    offset_k_46 = offset_k * cst_5
    offset_k_47 = cur_kv_head_8 * c512_i32
    offset_k_48 = tl.broadcast_to(offset_k_47, (128, 1))
    offset_k_49 = tl.broadcast_to(offset_q_18, (128, 512))
    mask_page = tl.broadcast_to(cur_seq_len_43, (128,))
    k = tl.broadcast_to(q_23, (128, 512))
    k_50 = tl.broadcast_to(K_NOPE_Buffer, (128, 512))
    offset_krope = offset_k * cst_3
    offset_krope_51 = cur_kv_head_8 * c64_i32
    offset_krope_52 = tl.broadcast_to(offset_krope_51, (128, 1))
    offset_krope_53 = tl.expand_dims(offset_qk_rope, 0)
    offset_krope_54 = tl.broadcast_to(offset_krope_53, (128, 64))
    k_pe = tl.expand_dims(mask_qk_rope_30, 0)
    k_pe_55 = tl.broadcast_to(k_pe, (128, 64))
    k_pe_56 = tl.broadcast_to(K_ROPE_Buffer, (128, 64))
    qk = tl.broadcast_to(sm_scale, (64, 128))
    qk_57 = tl.broadcast_to(q_22, (64, 128))
    history_max_64, l, acc_65 = history_max, cst, cst_6
    for page_id in tl.range(c0_i32, page_num_45, c1_i32):
        page_loc_66 = (page_loc + page_id)
        page_loc_67 = tl.load(page_loc_66)
        offset_k_68 = page_loc_67 * c65536_i32
        offset_k_69 = tl.broadcast_to(offset_k_68, (128, 1))
        offset_k_70 = offset_k_69 + offset_k_46
        offset_k_71 = offset_k_70 + offset_k_48
        offset_k_72 = tl.broadcast_to(offset_k_71, (128, 512))
        offset_k_73 = offset_k_72 + offset_k_49
        mask_page_74 = page_id * c128_i32
        mask_page_75 = tl.broadcast_to(mask_page_74, (128,))
        mask_page_76 = mask_page_75 + offset_page
        mask_page_77 = mask_page_76 < mask_page
        k_78 = tl.expand_dims(mask_page_77, 1)
        k_79 = tl.broadcast_to(k_78, (128, 512))
        k_80 = k_79 & k
        k_81 = (k_50 + offset_k_73)
        k_82 = tl.load(k_81, mask=k_80, other=cst_1)
        k_83 = tl.permute(k_82, (1, 0))
        qk_84 = tl.dot(q_29, k_83, acc=cst_4, input_precision="ieee", out_dtype=tl.float32)
        offset_krope_85 = page_loc_67 * c8192_i32
        offset_krope_86 = tl.broadcast_to(offset_krope_85, (128, 1))
        offset_krope_87 = offset_krope_86 + offset_krope
        offset_krope_88 = offset_krope_87 + offset_krope_52
        offset_krope_89 = tl.broadcast_to(offset_krope_88, (128, 64))
        offset_krope_90 = offset_krope_89 + offset_krope_54
        k_pe_91 = tl.broadcast_to(k_78, (128, 64))
        k_pe_92 = k_pe_91 & k_pe_55
        k_pe_93 = (k_pe_56 + offset_krope_90)
        k_pe_94 = tl.load(k_pe_93, mask=k_pe_92, other=cst_0)
        k_pe_95 = tl.permute(k_pe_94, (1, 0))
        qk_96 = tl.dot(q_pe_42, k_pe_95, acc=qk_84, input_precision="ieee", out_dtype=tl.float32)
        qk_97 = qk_96 * qk
        qk_98 = tl.expand_dims(mask_page_77, 0)
        qk_99 = tl.broadcast_to(qk_98, (64, 128))
        qk_100 = qk_57 & qk_99
        qk_101 = tl.where(qk_100, qk_97, cst_2)
        new_e_max = tl.max(qk_101, axis=1)
        new_e_max_102 = tl.maximum(new_e_max, history_max_64)
        re_scale = history_max_64 - new_e_max_102
        re_scale_103 = tl.exp(re_scale)
        p_exp = tl.expand_dims(new_e_max_102, 1)
        p_exp_104 = tl.broadcast_to(p_exp, (64, 128))
        p_exp_105 = qk_101 - p_exp_104
        p_exp_106 = tl.exp(p_exp_105)
        l_107 = l * re_scale_103
        l_108 = tl.sum(p_exp_106, axis=1)
        l_109 = l_107 + l_108
        acc_110 = tl.expand_dims(re_scale_103, 1)
        acc_111 = tl.broadcast_to(acc_110, (64, 512))
        acc_112 = acc_65 * acc_111
        acc_113 = p_exp_106.to(tl.bfloat16)
        acc_114 = tl.dot(acc_113, k_82, acc=acc_112, input_precision="ieee", out_dtype=tl.float32)
        history_max_64, l, acc_65 = new_e_max_102, l_109, acc_114
    acc_result0, acc_result1, acc_result2 = history_max_64, l, acc_65
    offs_mid_o_58 = cur_batch * c65536_i32
    offs_mid_o_59 = offset_q_14 * offs_mid_o
    offs_mid_o_60 = tl.broadcast_to(offs_mid_o_58, (64, 1))
    offs_mid_o_61 = offs_mid_o_60 + offs_mid_o_59
    offs_mid_o_62 = tl.broadcast_to(offs_mid_o_61, (64, 512))
    offs_mid_o_63 = offs_mid_o_62 + offset_q_20
    v0 = tl.broadcast_to(Att_Out, (64, 512))
    v1 = (v0 + offs_mid_o_63)
    v2 = tl.expand_dims(acc_result1, 1)
    v3 = tl.broadcast_to(v2, (64, 512))
    v4 = acc_result2 / v3
    v5 = v4.to(tl.bfloat16)
    tl.store(v1, v5, mask=q_26)
    return
