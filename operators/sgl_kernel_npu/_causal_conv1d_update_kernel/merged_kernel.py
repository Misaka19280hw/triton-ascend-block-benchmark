"""Reconstructed from merged.ttir for sg025.

Specialized to spec.json and physical grid (16, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 276b72213ac07d2648fcb73d110bfd565dce5ec5287e6ffc5183a531d4dbaff6
"""
import triton
import triton.language as tl


@triton.jit()
def _causal_conv1d_update_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    conv_state_ptr,
    cache_seqlens_ptr,
    conv_state_indices_ptr,
    num_accepted_tokens_ptr,
    intermediate_conv_window_ptr,
    o_ptr,
    batch: int,
    dim: tl.constexpr,
    seqlen: tl.constexpr,
    state_len: tl.constexpr,
    num_cache_lines: tl.constexpr,
    stride_x_seq: tl.constexpr,
    stride_x_dim: tl.constexpr,
    stride_x_token: tl.constexpr,
    stride_w_dim: tl.constexpr,
    stride_w_width: tl.constexpr,
    stride_conv_state_seq: tl.constexpr,
    stride_conv_state_dim: tl.constexpr,
    stride_conv_state_tok: tl.constexpr,
    stride_state_indices: tl.constexpr,
    stride_inter_seq: tl.constexpr,
    stride_inter_step: tl.constexpr,
    stride_inter_dim: tl.constexpr,
    stride_inter_win: tl.constexpr,
    stride_o_seq: tl.constexpr,
    stride_o_dim: tl.constexpr,
    stride_o_token: tl.constexpr,
    pad_slot_id: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    IS_CONTINUOUS_BATCHING: tl.constexpr,
    IS_SPEC_DECODING: tl.constexpr,
    NP2_STATELEN: tl.constexpr,
    USE_PAD_SLOT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SAVE_INTERMEDIATE: tl.constexpr,
):
    cst = tl.full((8, 1024), 0.000000e+00, tl.bfloat16)
    c32_i64 = tl.full((), 32, tl.int64)
    cst_0 = tl.full((1024,), 0.000000e+00, tl.bfloat16)
    c_neg1_i64 = tl.full((), -1, tl.int64)
    cst_1 = tl.full((1024,), 1.000000e+00, tl.float32)
    cst_2 = tl.full((1024,), 3, tl.int32)
    c3_i32 = tl.full((), 3, tl.int32)
    cst_3 = tl.full((1024,), 2, tl.int32)
    cst_4 = tl.full((8,), 0, tl.int32)
    cst_5 = tl.full((8,), 2, tl.int32)
    cst_6 = tl.full((1024,), 4, tl.int32)
    c4096_i32 = tl.full((), 4096, tl.int32)
    c2_i32 = tl.full((), 2, tl.int32)
    cst_7 = tl.full((8,), 6, tl.int32)
    cst_8 = tl.full((8,), 4, tl.int32)
    cst_9 = tl.full((8,), 1024, tl.int32)
    cst_10 = tl.full((8,), 1, tl.int32)
    cst_11 = tl.full((1024,), 2048, tl.int32)
    cst_12 = tl.full((1024,), 0.000000e+00, tl.float32)
    cst_13 = tl.full((1024,), 1024, tl.int32)
    c1024_i32 = tl.full((), 1024, tl.int32)
    cst_14 = tl.full((1024,), 1, tl.int32)
    c6144_i64 = tl.full((), 6144, tl.int64)
    c1_i32 = tl.full((), 1, tl.int32)
    c128_i32 = tl.full((), 1024, tl.int32)
    idx_seq = tl.program_id(0)
    v0 = idx_seq >= batch
    if v0:
        return
    else:
        idx_feats = tl.program_id(1)
        idx_feats_15 = idx_feats * c128_i32
        idx_feats_16 = tl.arange(0, 1024)
        idx_feats_17 = tl.broadcast_to(idx_feats_15, (1024,))
        idx_feats_18 = idx_feats_17 + idx_feats_16
        conv_state_batch_coord = (conv_state_indices_ptr + idx_seq)
        conv_state_batch_coord_19 = tl.load(conv_state_batch_coord)
        conv_state_batch_coord_20 = conv_state_batch_coord_19.to(tl.int64)
        v1 = conv_state_batch_coord_20 == c_neg1_i64
        if v1:
            return
        else:
            conv_state_token_offset = (num_accepted_tokens_ptr + idx_seq)
            conv_state_token_offset_21 = tl.load(conv_state_token_offset)
            conv_state_token_offset_22 = conv_state_token_offset_21 - c1_i32
            conv_states_base = conv_state_batch_coord_20 * c6144_i64
            conv_states_base_23 = (conv_state_ptr + conv_states_base)
            conv_states_base_24 = tl.broadcast_to(conv_states_base_23, (1024,))
            conv_states_base_25 = (conv_states_base_24 + idx_feats_18)
            mask_w = idx_feats_18 < cst_13
            prior_tokens = conv_state_token_offset_22 * c1024_i32
            prior_tokens_26 = tl.broadcast_to(prior_tokens, (1024,))
            prior_tokens_27 = (conv_states_base_25 + prior_tokens_26)
            col0 = tl.load(prior_tokens_27, mask=mask_w, other=cst_0)
            conv_states_ptrs = (prior_tokens_27 + cst_13)
            col1 = tl.load(conv_states_ptrs, mask=mask_w, other=cst_0)
            conv_states_ptrs_28 = (prior_tokens_27 + cst_11)
            col2 = tl.load(conv_states_ptrs_28, mask=mask_w, other=cst_0)
            idx_tokens = tl.arange(0, 8)
            conv_state_ptrs_source = (conv_states_base_23 + prior_tokens)
            conv_state_ptrs_source_29 = tl.expand_dims(idx_feats_18, 0)
            conv_state_ptrs_source_30 = tl.broadcast_to(conv_state_ptrs_source, (1, 1024))
            conv_state_ptrs_source_31 = (conv_state_ptrs_source_30 + conv_state_ptrs_source_29)
            conv_state_ptrs_source_32 = idx_tokens + cst_10
            conv_state_ptrs_source_33 = conv_state_ptrs_source_32 * cst_9
            conv_state_ptrs_source_34 = tl.expand_dims(conv_state_ptrs_source_33, 1)
            conv_state_ptrs_source_35 = tl.broadcast_to(conv_state_ptrs_source_31, (8, 1024))
            conv_state_ptrs_source_36 = tl.broadcast_to(conv_state_ptrs_source_34, (8, 1024))
            conv_state_ptrs_source_37 = (conv_state_ptrs_source_35 + conv_state_ptrs_source_36)
            mask = conv_state_batch_coord_20 < c32_i64
            mask_38 = idx_tokens + cst_8
            mask_39 = mask_38 < cst_7
            mask_40 = tl.expand_dims(mask_39, 1)
            mask_41 = tl.broadcast_to(mask, (8, 1))
            mask_42 = mask_41 & mask_40
            mask_43 = tl.expand_dims(mask_w, 0)
            mask_44 = tl.broadcast_to(mask_42, (8, 1024))
            mask_45 = tl.broadcast_to(mask_43, (8, 1024))
            mask_46 = mask_44 & mask_45
            conv_state = tl.load(conv_state_ptrs_source_37, mask=mask_46, other=cst)
            x_base = idx_seq * c4096_i32
            x_base_47 = (x_ptr + x_base)
            x_base_48 = idx_feats_18 * cst_6
            x_base_49 = tl.broadcast_to(x_base_47, (1024,))
            x_base_50 = (x_base_49 + x_base_48)
            x_ptrs = tl.expand_dims(x_base_50, 0)
            x_ptrs_51 = idx_tokens - cst_5
            x_ptrs_52 = tl.expand_dims(x_ptrs_51, 1)
            x_ptrs_53 = tl.broadcast_to(x_ptrs, (8, 1024))
            x_ptrs_54 = tl.broadcast_to(x_ptrs_52, (8, 1024))
            x_ptrs_55 = (x_ptrs_53 + x_ptrs_54)
            mask_x = x_ptrs_51 >= cst_4
            mask_x_56 = tl.expand_dims(mask_x, 1)
            mask_x_57 = x_ptrs_51 < cst_8
            mask_x_58 = tl.expand_dims(mask_x_57, 1)
            mask_x_59 = mask_x_56 & mask_x_58
            mask_x_60 = tl.broadcast_to(mask_x_59, (8, 1024))
            mask_x_61 = mask_x_60 & mask_45
            loaded_x = tl.load(x_ptrs_55, mask=mask_x_61, other=cst)
            tl.debug_barrier()
            new_conv_state = tl.where(mask_46, conv_state, loaded_x)
            conv_state_ptrs_target = idx_tokens * cst_9
            conv_state_ptrs_target_62 = tl.expand_dims(conv_state_ptrs_target, 1)
            conv_state_ptrs_target_63 = tl.expand_dims(conv_states_base_25, 0)
            conv_state_ptrs_target_64 = tl.broadcast_to(conv_state_ptrs_target_63, (8, 1024))
            conv_state_ptrs_target_65 = tl.broadcast_to(conv_state_ptrs_target_62, (8, 1024))
            conv_state_ptrs_target_66 = (conv_state_ptrs_target_64 + conv_state_ptrs_target_65)
            mask_67 = idx_tokens < cst_7
            mask_68 = tl.expand_dims(mask_67, 1)
            mask_69 = tl.broadcast_to(mask_68, (8, 1024))
            mask_70 = mask_69 & mask_45
            tl.store(conv_state_ptrs_target_66, new_conv_state, mask=mask_70)
            bias = tl.broadcast_to(bias_ptr, (1024,))
            bias_71 = (bias + idx_feats_18)
            acc_preload = tl.load(bias_71, mask=mask_w, other=cst_0)
            acc_preload_72 = acc_preload.to(tl.float32)
            w_base = tl.broadcast_to(w_ptr, (1024,))
            w_base_73 = (w_base + x_base_48)
            w_col0 = tl.load(w_base_73, mask=mask_w, other=cst_0)
            w_ptrs = (w_base_73 + cst_14)
            w_col1 = tl.load(w_ptrs, mask=mask_w, other=cst_0)
            w_ptrs_74 = (w_base_73 + cst_3)
            w_col2 = tl.load(w_ptrs_74, mask=mask_w, other=cst_0)
            w_ptrs_75 = (w_base_73 + cst_2)
            w_col3 = tl.load(w_ptrs_75, mask=mask_w, other=cst_0)
            acc = col0 * w_col0
            acc_76 = acc.to(tl.float32)
            acc_77 = acc_preload_72 + acc_76
            acc_78 = col1 * w_col1
            acc_79 = acc_78.to(tl.float32)
            acc_80 = acc_77 + acc_79
            acc_81 = col2 * w_col2
            acc_82 = acc_81.to(tl.float32)
            acc_83 = acc_80 + acc_82
            matrix_x = tl.load(x_base_50, mask=mask_w, other=cst_0)
            acc_84 = matrix_x * w_col3
            acc_85 = acc_84.to(tl.float32)
            acc_86 = acc_83 + acc_85
            acc_87 = cst_12 - acc_86
            acc_88 = tl.exp(acc_87)
            acc_89 = acc_88 + cst_1
            acc_90 = acc_86 / acc_89
            o_ptrs = (o_ptr + x_base)
            o_ptrs_91 = tl.broadcast_to(o_ptrs, (1024,))
            o_ptrs_92 = (o_ptrs_91 + x_base_48)
            v2 = acc_90.to(tl.bfloat16)
            tl.store(o_ptrs_92, v2, mask=mask_w)
            acc_93 = col1 * w_col0
            acc_94 = acc_93.to(tl.float32)
            acc_95 = acc_preload_72 + acc_94
            acc_96 = col2 * w_col1
            acc_97 = acc_96.to(tl.float32)
            acc_98 = acc_95 + acc_97
            acc_99 = matrix_x * w_col2
            acc_100 = acc_99.to(tl.float32)
            acc_101 = acc_98 + acc_100
            x_ptrs_1d = (x_base_50 + cst_14)
            matrix_x_102 = tl.load(x_ptrs_1d, mask=mask_w, other=cst_0)
            acc_103 = matrix_x_102 * w_col3
            acc_104 = acc_103.to(tl.float32)
            acc_105 = acc_101 + acc_104
            acc_106 = cst_12 - acc_105
            acc_107 = tl.exp(acc_106)
            acc_108 = acc_107 + cst_1
            acc_109 = acc_105 / acc_108
            o_ptrs_110 = (o_ptrs + c1_i32)
            o_ptrs_111 = tl.broadcast_to(o_ptrs_110, (1024,))
            o_ptrs_112 = (o_ptrs_111 + x_base_48)
            v3 = acc_109.to(tl.bfloat16)
            tl.store(o_ptrs_112, v3, mask=mask_w)
            acc_113 = col2 * w_col0
            acc_114 = acc_113.to(tl.float32)
            acc_115 = acc_preload_72 + acc_114
            acc_116 = matrix_x * w_col1
            acc_117 = acc_116.to(tl.float32)
            acc_118 = acc_115 + acc_117
            acc_119 = matrix_x_102 * w_col2
            acc_120 = acc_119.to(tl.float32)
            acc_121 = acc_118 + acc_120
            x_ptrs_1d_122 = (x_base_50 + cst_3)
            matrix_x_123 = tl.load(x_ptrs_1d_122, mask=mask_w, other=cst_0)
            acc_124 = matrix_x_123 * w_col3
            acc_125 = acc_124.to(tl.float32)
            acc_126 = acc_121 + acc_125
            acc_127 = cst_12 - acc_126
            acc_128 = tl.exp(acc_127)
            acc_129 = acc_128 + cst_1
            acc_130 = acc_126 / acc_129
            o_ptrs_131 = (o_ptrs + c2_i32)
            o_ptrs_132 = tl.broadcast_to(o_ptrs_131, (1024,))
            o_ptrs_133 = (o_ptrs_132 + x_base_48)
            v4 = acc_130.to(tl.bfloat16)
            tl.store(o_ptrs_133, v4, mask=mask_w)
            acc_134 = matrix_x * w_col0
            acc_135 = acc_134.to(tl.float32)
            acc_136 = acc_preload_72 + acc_135
            acc_137 = matrix_x_102 * w_col1
            acc_138 = acc_137.to(tl.float32)
            acc_139 = acc_136 + acc_138
            acc_140 = matrix_x_123 * w_col2
            acc_141 = acc_140.to(tl.float32)
            acc_142 = acc_139 + acc_141
            x_ptrs_1d_143 = (x_base_50 + cst_2)
            matrix_x_144 = tl.load(x_ptrs_1d_143, mask=mask_w, other=cst_0)
            acc_145 = matrix_x_144 * w_col3
            acc_146 = acc_145.to(tl.float32)
            acc_147 = acc_142 + acc_146
            acc_148 = cst_12 - acc_147
            acc_149 = tl.exp(acc_148)
            acc_150 = acc_149 + cst_1
            acc_151 = acc_147 / acc_150
            o_ptrs_152 = (o_ptrs + c3_i32)
            o_ptrs_153 = tl.broadcast_to(o_ptrs_152, (1024,))
            o_ptrs_154 = (o_ptrs_153 + x_base_48)
            v5 = acc_151.to(tl.bfloat16)
            tl.store(o_ptrs_154, v5, mask=mask_w)
            return
