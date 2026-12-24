"""Reconstructed from merged.ttir for fl124.

Specialized to spec.json and physical grid (64, 4, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 10ea8542a586286f3c3251b483f16488b9becce07eb8ad9734fe2d94c048963b
"""
import triton
import triton.language as tl


@triton.jit
def parallel_nsa_kernel_topk(
    q,
    k,
    lse,
    scale,
    block_indices,
    cu_seqlens,
    token_indices,
    chunk_offsets,
    T,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    S: tl.constexpr,
    BC: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    cst = tl.full((32,), True, tl.int1)
    cst_0 = tl.full((1, 2, 1), 1, tl.int32)
    c31_i32 = tl.full((), 31, tl.int32)
    p_q = tl.full((), 1024, tl.int32)
    p_b = tl.full((), 8, tl.int64)
    c8_i32 = tl.full((), 8, tl.int32)
    m_top = tl.full((4,), 0, tl.int32)
    cst_1 = tl.full((32,), 1, tl.int32)
    cst_2 = tl.full((32,), -1, tl.int32)
    cst_3 = tl.full((128, 32), 1.000000e+00, tl.float32)
    cst_4 = tl.full((32,), 0, tl.int32)
    cst_5 = tl.full((128, 32), float("-inf"), tl.float32)
    cst_6 = tl.full((128, 32), 0.000000e+00, tl.float32)
    m_i = tl.full((32,), 16, tl.int32)
    b_i = tl.full((8, 32), -1.000000e+00, tl.float32)
    c32_i32 = tl.full((), 32, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c64_i64 = tl.full((), 64, tl.int64)
    p_q_7 = tl.full((), 16, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c16_i32 = tl.full((), 16, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 8, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = v1 * T
    boc = T + c31_i32
    boc_8 = boc // c32_i32
    boc_9 = v1 * boc_8
    p_q_10 = v2 + v0
    p_q_11 = p_q_10 * p_q
    p_q_12 = (q + p_q_11)
    qbound = tl.full((), 128, tl.int64)
    p_q_13 = tl.make_block_ptr(base=p_q_12, shape=(qbound, c64_i64), strides=(c64_i64, c1_i64), offsets=(c0_i32, c0_i32), block_shape=(128, 64), order=(1, 0))
    b_q = tl.load(p_q_13, boundary_check=(0, 1), padding_option='zero')
    b_q_14 = b_q.to(tl.float32)
    b_q_15 = tl.broadcast_to(scale, (128, 64))
    b_q_16 = b_q_14 * b_q_15
    b_q_17 = b_q_16.to(tl.float16)
    b_lse = p_q_10 * c16_i32
    b_lse_18 = (lse + b_lse)
    b_lse_19 = tl.arange(0, 128)
    b_lse_20 = tl.broadcast_to(b_lse_18, (128,))
    b_lse_21 = (b_lse_20 + b_lse_19)
    b_lse_22 = tl.load(b_lse_21)
    m_i_23 = tl.arange(0, 32)
    m_i_24 = m_i_23 < m_i
    IC = v0 // c32_i32
    v3 = v0 + c32_i32
    v4 = v3 // c32_i32
    p_k = boc_9 * c64_i32
    p_k_25 = (k + p_k)
    p_k_26 = boc_8.to(tl.int64)
    b_s = tl.broadcast_to(IC, (32,))
    b_p = IC - c1_i32
    b_p_27 = tl.broadcast_to(b_p, (32,))
    b_p_28 = tl.expand_dims(b_lse_22, 1)
    b_p_29 = tl.broadcast_to(b_p_28, (128, 32))
    flip = tl.arange(0, 2)
    flip_30 = tl.expand_dims(flip, 0)
    flip_31 = tl.expand_dims(flip_30, 2)
    flip_32 = tl.broadcast_to(flip_31, (8, 2, 2))
    flip_33 = tl.reshape(flip_32, (32,))
    left = cst_0 - flip_31
    left_34 = left.to(tl.float32)
    left_35 = tl.broadcast_to(left_34, (16, 2, 1))
    right = flip_31.to(tl.float32)
    right_36 = tl.broadcast_to(right, (16, 2, 1))
    left_idx = tl.broadcast_to(left, (16, 2, 1))
    right_idx = tl.broadcast_to(flip_31, (16, 2, 1))
    flip_37 = tl.broadcast_to(flip_31, (4, 2, 4))
    flip_38 = tl.reshape(flip_37, (32,))
    left_39 = tl.broadcast_to(left_34, (8, 2, 2))
    right_40 = tl.broadcast_to(right, (8, 2, 2))
    left_idx_41 = tl.broadcast_to(left, (8, 2, 2))
    flip_42 = tl.broadcast_to(flip_31, (2, 2, 8))
    flip_43 = tl.reshape(flip_42, (32,))
    left_44 = tl.broadcast_to(left_34, (4, 2, 4))
    right_45 = tl.broadcast_to(right, (4, 2, 4))
    left_idx_46 = tl.broadcast_to(left, (4, 2, 4))
    flip_47 = tl.broadcast_to(flip_31, (1, 2, 16))
    flip_48 = tl.reshape(flip_47, (32,))
    left_49 = tl.broadcast_to(left_34, (2, 2, 8))
    right_50 = tl.broadcast_to(right, (2, 2, 8))
    left_idx_51 = tl.broadcast_to(left, (2, 2, 8))
    base68_lead = tl.expand_dims(cst, 0)
    base68_batch = tl.broadcast_to(base68_lead, (8, 32))
    base75_lead = tl.expand_dims(cst_1, 0)
    base75_batch = tl.broadcast_to(base75_lead, (8, 32))
    base78_lead = tl.expand_dims(cst_4, 0)
    base78_batch = tl.broadcast_to(base78_lead, (8, 32))
    base115_lead = tl.expand_dims(m_i_24, 0)
    base115_batch = tl.broadcast_to(base115_lead, (8, 32))
    base130_lead = tl.expand_dims(flip_32, 0)
    base130_batch = tl.broadcast_to(base130_lead, (8, 8, 2, 2))
    base131_lead = tl.expand_dims(flip_33, 0)
    base131_batch = tl.broadcast_to(base131_lead, (8, 32))
    base132_lead = tl.expand_dims(left, 0)
    base132_batch = tl.broadcast_to(base132_lead, (8, 1, 2, 1))
    base133_lead = tl.expand_dims(left_34, 0)
    base133_batch = tl.broadcast_to(base133_lead, (8, 1, 2, 1))
    base134_lead = tl.expand_dims(left_35, 0)
    base134_batch = tl.broadcast_to(base134_lead, (8, 16, 2, 1))
    base135_lead = tl.expand_dims(right, 0)
    base135_batch = tl.broadcast_to(base135_lead, (8, 1, 2, 1))
    base136_lead = tl.expand_dims(right_36, 0)
    base136_batch = tl.broadcast_to(base136_lead, (8, 16, 2, 1))
    base137_lead = tl.expand_dims(left_idx, 0)
    base137_batch = tl.broadcast_to(base137_lead, (8, 16, 2, 1))
    base138_lead = tl.expand_dims(right_idx, 0)
    base138_batch = tl.broadcast_to(base138_lead, (8, 16, 2, 1))
    base139_lead = tl.expand_dims(flip_37, 0)
    base139_batch = tl.broadcast_to(base139_lead, (8, 4, 2, 4))
    base140_lead = tl.expand_dims(flip_38, 0)
    base140_batch = tl.broadcast_to(base140_lead, (8, 32))
    base141_lead = tl.expand_dims(left_39, 0)
    base141_batch = tl.broadcast_to(base141_lead, (8, 8, 2, 2))
    base142_lead = tl.expand_dims(right_40, 0)
    base142_batch = tl.broadcast_to(base142_lead, (8, 8, 2, 2))
    base143_lead = tl.expand_dims(left_idx_41, 0)
    base143_batch = tl.broadcast_to(base143_lead, (8, 8, 2, 2))
    base144_lead = tl.expand_dims(flip_42, 0)
    base144_batch = tl.broadcast_to(base144_lead, (8, 2, 2, 8))
    base145_lead = tl.expand_dims(flip_43, 0)
    base145_batch = tl.broadcast_to(base145_lead, (8, 32))
    base146_lead = tl.expand_dims(left_44, 0)
    base146_batch = tl.broadcast_to(base146_lead, (8, 4, 2, 4))
    base147_lead = tl.expand_dims(right_45, 0)
    base147_batch = tl.broadcast_to(base147_lead, (8, 4, 2, 4))
    base148_lead = tl.expand_dims(left_idx_46, 0)
    base148_batch = tl.broadcast_to(base148_lead, (8, 4, 2, 4))
    base149_lead = tl.expand_dims(flip_47, 0)
    base149_batch = tl.broadcast_to(base149_lead, (8, 1, 2, 16))
    base150_lead = tl.expand_dims(flip_48, 0)
    base150_batch = tl.broadcast_to(base150_lead, (8, 32))
    base151_lead = tl.expand_dims(left_49, 0)
    base151_batch = tl.broadcast_to(base151_lead, (8, 2, 2, 8))
    base152_lead = tl.expand_dims(right_50, 0)
    base152_batch = tl.broadcast_to(base152_lead, (8, 2, 2, 8))
    base153_lead = tl.expand_dims(left_idx_51, 0)
    base153_batch = tl.broadcast_to(base153_lead, (8, 2, 2, 8))
    b_i_62, o_i_63 = b_i, base78_batch
    for i_c in tl.range(c0_i32, v4, c32_i32):
        o_c = tl.broadcast_to(i_c, (32,))
        o_c_64 = o_c + m_i_23
        p_k_65 = tl.make_block_ptr(base=p_k_25, shape=(c64_i64, p_k_26), strides=(c1_i64, c64_i64), offsets=(c0_i32, i_c), block_shape=(64, 32), order=(0, 1))
        b_k = tl.load(p_k_65, boundary_check=(0, 1), padding_option='zero')
        b_s_66 = tl.dot(b_q_17, b_k, acc=cst_6, input_precision="ieee", out_dtype=tl.float32)
        b_s_67 = o_c_64 < b_s
        b_s_68 = tl.expand_dims(b_s_67, 0)
        b_s_69 = tl.broadcast_to(b_s_68, (128, 32))
        b_s_70 = tl.where(b_s_69, b_s_66, cst_5)
        b_p_71 = o_c_64 == cst_4
        b_p_72 = o_c_64 == b_p_27
        b_p_73 = o_c_64 == b_s
        b_p_74 = b_p_72 | b_p_73
        b_p_75 = b_p_71 | b_p_74
        b_p_76 = b_s_70 - b_p_29
        b_p_77 = tl.exp(b_p_76)
        b_p_78 = tl.expand_dims(b_p_75, 0)
        b_p_79 = tl.broadcast_to(b_p_78, (128, 32))
        b_p_80 = tl.where(b_p_79, cst_3, b_p_77)
        rows = tl.reshape(b_p_80, (8, 16, 32))
        v5 = tl.sum(rows, axis=1)
        v6 = o_c_64 <= b_s
        v7 = tl.where(v6, o_c_64, cst_2)
        index_lead = tl.expand_dims(v7, 0)
        index_batch = tl.broadcast_to(index_lead, (8, 32))
        y = tl.reshape(v5, (8, 16, 2, 1))
        left_81 = y * base134_batch
        left_82 = tl.sum(left_81, axis=2)
        left_83 = tl.expand_dims(left_82, 2)
        left_84 = tl.broadcast_to(left_83, (8, 16, 2, 1))
        right_85 = y * base136_batch
        right_86 = tl.sum(right_85, axis=2)
        right_87 = tl.expand_dims(right_86, 2)
        right_88 = tl.broadcast_to(right_87, (8, 16, 2, 1))
        left_89 = tl.reshape(left_84, (8, 32))
        right_90 = tl.reshape(right_88, (8, 32))
        y_idx = tl.reshape(index_batch, (8, 16, 2, 1))
        left_idx_91 = y_idx * base137_batch
        left_idx_92 = tl.sum(left_idx_91, axis=2)
        left_idx_93 = tl.expand_dims(left_idx_92, 2)
        left_idx_94 = tl.broadcast_to(left_idx_93, (8, 16, 2, 1))
        right_idx_95 = y_idx * base138_batch
        right_idx_96 = tl.sum(right_idx_95, axis=2)
        right_idx_97 = tl.expand_dims(right_idx_96, 2)
        right_idx_98 = tl.broadcast_to(right_idx_97, (8, 16, 2, 1))
        left_idx_99 = tl.reshape(left_idx_94, (8, 32))
        right_idx_100 = tl.reshape(right_idx_98, (8, 32))
        ileft = tl.cast(left_89, tl.int32, bitcast=True)
        iright = tl.cast(right_90, tl.int32, bitcast=True)
        ix = tl.cast(v5, tl.int32, bitcast=True)
        cond = left_89 > right_90
        cond_101 = cond.to(tl.int32)
        cond_102 = cond_101 != base131_batch
        ret = ileft ^ iright
        ret_103 = tl.where(cond_102, ret, base78_batch)
        ret_104 = ix ^ ret_103
        new_ids = left_idx_99 ^ right_idx_100
        new_ids_105 = tl.where(cond_102, new_ids, base78_batch)
        new_ids_106 = index_batch ^ new_ids_105
        v8 = tl.cast(ret_104, tl.float32, bitcast=True)
        y_107 = tl.reshape(v8, (8, 8, 2, 2))
        left_108 = y_107 * base141_batch
        left_109 = tl.sum(left_108, axis=2)
        left_110 = tl.expand_dims(left_109, 2)
        left_111 = tl.broadcast_to(left_110, (8, 8, 2, 2))
        right_112 = y_107 * base142_batch
        right_113 = tl.sum(right_112, axis=2)
        right_114 = tl.expand_dims(right_113, 2)
        right_115 = tl.broadcast_to(right_114, (8, 8, 2, 2))
        left_116 = tl.reshape(left_111, (8, 32))
        right_117 = tl.reshape(right_115, (8, 32))
        y_idx_118 = tl.reshape(new_ids_106, (8, 8, 2, 2))
        left_idx_119 = y_idx_118 * base143_batch
        left_idx_120 = tl.sum(left_idx_119, axis=2)
        left_idx_121 = tl.expand_dims(left_idx_120, 2)
        left_idx_122 = tl.broadcast_to(left_idx_121, (8, 8, 2, 2))
        right_idx_123 = y_idx_118 * base130_batch
        right_idx_124 = tl.sum(right_idx_123, axis=2)
        right_idx_125 = tl.expand_dims(right_idx_124, 2)
        right_idx_126 = tl.broadcast_to(right_idx_125, (8, 8, 2, 2))
        left_idx_127 = tl.reshape(left_idx_122, (8, 32))
        right_idx_128 = tl.reshape(right_idx_126, (8, 32))
        ileft_129 = tl.cast(left_116, tl.int32, bitcast=True)
        iright_130 = tl.cast(right_117, tl.int32, bitcast=True)
        ix_131 = tl.cast(v8, tl.int32, bitcast=True)
        cond_132 = left_116 > right_117
        cond_133 = cond_132.to(tl.int32)
        cond_134 = cond_133 != base140_batch
        ret_135 = ileft_129 ^ iright_130
        ret_136 = tl.where(cond_134, ret_135, base78_batch)
        ret_137 = ix_131 ^ ret_136
        new_ids_138 = left_idx_127 ^ right_idx_128
        new_ids_139 = tl.where(cond_134, new_ids_138, base78_batch)
        new_ids_140 = new_ids_106 ^ new_ids_139
        v9 = tl.cast(ret_137, tl.float32, bitcast=True)
        y_141 = tl.reshape(v9, (8, 16, 2, 1))
        left_142 = y_141 * base134_batch
        left_143 = tl.sum(left_142, axis=2)
        left_144 = tl.expand_dims(left_143, 2)
        left_145 = tl.broadcast_to(left_144, (8, 16, 2, 1))
        right_146 = y_141 * base136_batch
        right_147 = tl.sum(right_146, axis=2)
        right_148 = tl.expand_dims(right_147, 2)
        right_149 = tl.broadcast_to(right_148, (8, 16, 2, 1))
        left_150 = tl.reshape(left_145, (8, 32))
        right_151 = tl.reshape(right_149, (8, 32))
        y_idx_152 = tl.reshape(new_ids_140, (8, 16, 2, 1))
        left_idx_153 = y_idx_152 * base137_batch
        left_idx_154 = tl.sum(left_idx_153, axis=2)
        left_idx_155 = tl.expand_dims(left_idx_154, 2)
        left_idx_156 = tl.broadcast_to(left_idx_155, (8, 16, 2, 1))
        right_idx_157 = y_idx_152 * base138_batch
        right_idx_158 = tl.sum(right_idx_157, axis=2)
        right_idx_159 = tl.expand_dims(right_idx_158, 2)
        right_idx_160 = tl.broadcast_to(right_idx_159, (8, 16, 2, 1))
        left_idx_161 = tl.reshape(left_idx_156, (8, 32))
        right_idx_162 = tl.reshape(right_idx_160, (8, 32))
        ileft_163 = tl.cast(left_150, tl.int32, bitcast=True)
        iright_164 = tl.cast(right_151, tl.int32, bitcast=True)
        ix_165 = tl.cast(v9, tl.int32, bitcast=True)
        cond_166 = left_150 > right_151
        cond_167 = cond_166.to(tl.int32)
        cond_168 = cond_167 != base140_batch
        ret_169 = ileft_163 ^ iright_164
        ret_170 = tl.where(cond_168, ret_169, base78_batch)
        ret_171 = ix_165 ^ ret_170
        new_ids_172 = left_idx_161 ^ right_idx_162
        new_ids_173 = tl.where(cond_168, new_ids_172, base78_batch)
        new_ids_174 = new_ids_140 ^ new_ids_173
        v10 = tl.cast(ret_171, tl.float32, bitcast=True)
        y_175 = tl.reshape(v10, (8, 4, 2, 4))
        left_176 = y_175 * base146_batch
        left_177 = tl.sum(left_176, axis=2)
        left_178 = tl.expand_dims(left_177, 2)
        left_179 = tl.broadcast_to(left_178, (8, 4, 2, 4))
        right_180 = y_175 * base147_batch
        right_181 = tl.sum(right_180, axis=2)
        right_182 = tl.expand_dims(right_181, 2)
        right_183 = tl.broadcast_to(right_182, (8, 4, 2, 4))
        left_184 = tl.reshape(left_179, (8, 32))
        right_185 = tl.reshape(right_183, (8, 32))
        y_idx_186 = tl.reshape(new_ids_174, (8, 4, 2, 4))
        left_idx_187 = y_idx_186 * base148_batch
        left_idx_188 = tl.sum(left_idx_187, axis=2)
        left_idx_189 = tl.expand_dims(left_idx_188, 2)
        left_idx_190 = tl.broadcast_to(left_idx_189, (8, 4, 2, 4))
        right_idx_191 = y_idx_186 * base139_batch
        right_idx_192 = tl.sum(right_idx_191, axis=2)
        right_idx_193 = tl.expand_dims(right_idx_192, 2)
        right_idx_194 = tl.broadcast_to(right_idx_193, (8, 4, 2, 4))
        left_idx_195 = tl.reshape(left_idx_190, (8, 32))
        right_idx_196 = tl.reshape(right_idx_194, (8, 32))
        ileft_197 = tl.cast(left_184, tl.int32, bitcast=True)
        iright_198 = tl.cast(right_185, tl.int32, bitcast=True)
        ix_199 = tl.cast(v10, tl.int32, bitcast=True)
        cond_200 = left_184 > right_185
        cond_201 = cond_200.to(tl.int32)
        cond_202 = cond_201 != base145_batch
        ret_203 = ileft_197 ^ iright_198
        ret_204 = tl.where(cond_202, ret_203, base78_batch)
        ret_205 = ix_199 ^ ret_204
        new_ids_206 = left_idx_195 ^ right_idx_196
        new_ids_207 = tl.where(cond_202, new_ids_206, base78_batch)
        new_ids_208 = new_ids_174 ^ new_ids_207
        v11 = tl.cast(ret_205, tl.float32, bitcast=True)
        y_209 = tl.reshape(v11, (8, 8, 2, 2))
        left_210 = y_209 * base141_batch
        left_211 = tl.sum(left_210, axis=2)
        left_212 = tl.expand_dims(left_211, 2)
        left_213 = tl.broadcast_to(left_212, (8, 8, 2, 2))
        right_214 = y_209 * base142_batch
        right_215 = tl.sum(right_214, axis=2)
        right_216 = tl.expand_dims(right_215, 2)
        right_217 = tl.broadcast_to(right_216, (8, 8, 2, 2))
        left_218 = tl.reshape(left_213, (8, 32))
        right_219 = tl.reshape(right_217, (8, 32))
        y_idx_220 = tl.reshape(new_ids_208, (8, 8, 2, 2))
        left_idx_221 = y_idx_220 * base143_batch
        left_idx_222 = tl.sum(left_idx_221, axis=2)
        left_idx_223 = tl.expand_dims(left_idx_222, 2)
        left_idx_224 = tl.broadcast_to(left_idx_223, (8, 8, 2, 2))
        right_idx_225 = y_idx_220 * base130_batch
        right_idx_226 = tl.sum(right_idx_225, axis=2)
        right_idx_227 = tl.expand_dims(right_idx_226, 2)
        right_idx_228 = tl.broadcast_to(right_idx_227, (8, 8, 2, 2))
        left_idx_229 = tl.reshape(left_idx_224, (8, 32))
        right_idx_230 = tl.reshape(right_idx_228, (8, 32))
        ileft_231 = tl.cast(left_218, tl.int32, bitcast=True)
        iright_232 = tl.cast(right_219, tl.int32, bitcast=True)
        ix_233 = tl.cast(v11, tl.int32, bitcast=True)
        cond_234 = left_218 > right_219
        cond_235 = cond_234.to(tl.int32)
        cond_236 = cond_235 != base145_batch
        ret_237 = ileft_231 ^ iright_232
        ret_238 = tl.where(cond_236, ret_237, base78_batch)
        ret_239 = ix_233 ^ ret_238
        new_ids_240 = left_idx_229 ^ right_idx_230
        new_ids_241 = tl.where(cond_236, new_ids_240, base78_batch)
        new_ids_242 = new_ids_208 ^ new_ids_241
        v12 = tl.cast(ret_239, tl.float32, bitcast=True)
        y_243 = tl.reshape(v12, (8, 16, 2, 1))
        left_244 = y_243 * base134_batch
        left_245 = tl.sum(left_244, axis=2)
        left_246 = tl.expand_dims(left_245, 2)
        left_247 = tl.broadcast_to(left_246, (8, 16, 2, 1))
        right_248 = y_243 * base136_batch
        right_249 = tl.sum(right_248, axis=2)
        right_250 = tl.expand_dims(right_249, 2)
        right_251 = tl.broadcast_to(right_250, (8, 16, 2, 1))
        left_252 = tl.reshape(left_247, (8, 32))
        right_253 = tl.reshape(right_251, (8, 32))
        y_idx_254 = tl.reshape(new_ids_242, (8, 16, 2, 1))
        left_idx_255 = y_idx_254 * base137_batch
        left_idx_256 = tl.sum(left_idx_255, axis=2)
        left_idx_257 = tl.expand_dims(left_idx_256, 2)
        left_idx_258 = tl.broadcast_to(left_idx_257, (8, 16, 2, 1))
        right_idx_259 = y_idx_254 * base138_batch
        right_idx_260 = tl.sum(right_idx_259, axis=2)
        right_idx_261 = tl.expand_dims(right_idx_260, 2)
        right_idx_262 = tl.broadcast_to(right_idx_261, (8, 16, 2, 1))
        left_idx_263 = tl.reshape(left_idx_258, (8, 32))
        right_idx_264 = tl.reshape(right_idx_262, (8, 32))
        ileft_265 = tl.cast(left_252, tl.int32, bitcast=True)
        iright_266 = tl.cast(right_253, tl.int32, bitcast=True)
        ix_267 = tl.cast(v12, tl.int32, bitcast=True)
        cond_268 = left_252 > right_253
        cond_269 = cond_268.to(tl.int32)
        cond_270 = cond_269 != base145_batch
        ret_271 = ileft_265 ^ iright_266
        ret_272 = tl.where(cond_270, ret_271, base78_batch)
        ret_273 = ix_267 ^ ret_272
        new_ids_274 = left_idx_263 ^ right_idx_264
        new_ids_275 = tl.where(cond_270, new_ids_274, base78_batch)
        new_ids_276 = new_ids_242 ^ new_ids_275
        v13 = tl.cast(ret_273, tl.float32, bitcast=True)
        y_277 = tl.reshape(v13, (8, 2, 2, 8))
        left_278 = y_277 * base151_batch
        left_279 = tl.sum(left_278, axis=2)
        left_280 = tl.expand_dims(left_279, 2)
        left_281 = tl.broadcast_to(left_280, (8, 2, 2, 8))
        right_282 = y_277 * base152_batch
        right_283 = tl.sum(right_282, axis=2)
        right_284 = tl.expand_dims(right_283, 2)
        right_285 = tl.broadcast_to(right_284, (8, 2, 2, 8))
        left_286 = tl.reshape(left_281, (8, 32))
        right_287 = tl.reshape(right_285, (8, 32))
        y_idx_288 = tl.reshape(new_ids_276, (8, 2, 2, 8))
        left_idx_289 = y_idx_288 * base153_batch
        left_idx_290 = tl.sum(left_idx_289, axis=2)
        left_idx_291 = tl.expand_dims(left_idx_290, 2)
        left_idx_292 = tl.broadcast_to(left_idx_291, (8, 2, 2, 8))
        right_idx_293 = y_idx_288 * base144_batch
        right_idx_294 = tl.sum(right_idx_293, axis=2)
        right_idx_295 = tl.expand_dims(right_idx_294, 2)
        right_idx_296 = tl.broadcast_to(right_idx_295, (8, 2, 2, 8))
        left_idx_297 = tl.reshape(left_idx_292, (8, 32))
        right_idx_298 = tl.reshape(right_idx_296, (8, 32))
        ileft_299 = tl.cast(left_286, tl.int32, bitcast=True)
        iright_300 = tl.cast(right_287, tl.int32, bitcast=True)
        ix_301 = tl.cast(v13, tl.int32, bitcast=True)
        cond_302 = left_286 > right_287
        cond_303 = cond_302.to(tl.int32)
        cond_304 = cond_303 != base150_batch
        ret_305 = ileft_299 ^ iright_300
        ret_306 = tl.where(cond_304, ret_305, base78_batch)
        ret_307 = ix_301 ^ ret_306
        new_ids_308 = left_idx_297 ^ right_idx_298
        new_ids_309 = tl.where(cond_304, new_ids_308, base78_batch)
        new_ids_310 = new_ids_276 ^ new_ids_309
        v14 = tl.cast(ret_307, tl.float32, bitcast=True)
        y_311 = tl.reshape(v14, (8, 4, 2, 4))
        left_312 = y_311 * base146_batch
        left_313 = tl.sum(left_312, axis=2)
        left_314 = tl.expand_dims(left_313, 2)
        left_315 = tl.broadcast_to(left_314, (8, 4, 2, 4))
        right_316 = y_311 * base147_batch
        right_317 = tl.sum(right_316, axis=2)
        right_318 = tl.expand_dims(right_317, 2)
        right_319 = tl.broadcast_to(right_318, (8, 4, 2, 4))
        left_320 = tl.reshape(left_315, (8, 32))
        right_321 = tl.reshape(right_319, (8, 32))
        y_idx_322 = tl.reshape(new_ids_310, (8, 4, 2, 4))
        left_idx_323 = y_idx_322 * base148_batch
        left_idx_324 = tl.sum(left_idx_323, axis=2)
        left_idx_325 = tl.expand_dims(left_idx_324, 2)
        left_idx_326 = tl.broadcast_to(left_idx_325, (8, 4, 2, 4))
        right_idx_327 = y_idx_322 * base139_batch
        right_idx_328 = tl.sum(right_idx_327, axis=2)
        right_idx_329 = tl.expand_dims(right_idx_328, 2)
        right_idx_330 = tl.broadcast_to(right_idx_329, (8, 4, 2, 4))
        left_idx_331 = tl.reshape(left_idx_326, (8, 32))
        right_idx_332 = tl.reshape(right_idx_330, (8, 32))
        ileft_333 = tl.cast(left_320, tl.int32, bitcast=True)
        iright_334 = tl.cast(right_321, tl.int32, bitcast=True)
        ix_335 = tl.cast(v14, tl.int32, bitcast=True)
        cond_336 = left_320 > right_321
        cond_337 = cond_336.to(tl.int32)
        cond_338 = cond_337 != base150_batch
        ret_339 = ileft_333 ^ iright_334
        ret_340 = tl.where(cond_338, ret_339, base78_batch)
        ret_341 = ix_335 ^ ret_340
        new_ids_342 = left_idx_331 ^ right_idx_332
        new_ids_343 = tl.where(cond_338, new_ids_342, base78_batch)
        new_ids_344 = new_ids_310 ^ new_ids_343
        v15 = tl.cast(ret_341, tl.float32, bitcast=True)
        y_345 = tl.reshape(v15, (8, 8, 2, 2))
        left_346 = y_345 * base141_batch
        left_347 = tl.sum(left_346, axis=2)
        left_348 = tl.expand_dims(left_347, 2)
        left_349 = tl.broadcast_to(left_348, (8, 8, 2, 2))
        right_350 = y_345 * base142_batch
        right_351 = tl.sum(right_350, axis=2)
        right_352 = tl.expand_dims(right_351, 2)
        right_353 = tl.broadcast_to(right_352, (8, 8, 2, 2))
        left_354 = tl.reshape(left_349, (8, 32))
        right_355 = tl.reshape(right_353, (8, 32))
        y_idx_356 = tl.reshape(new_ids_344, (8, 8, 2, 2))
        left_idx_357 = y_idx_356 * base143_batch
        left_idx_358 = tl.sum(left_idx_357, axis=2)
        left_idx_359 = tl.expand_dims(left_idx_358, 2)
        left_idx_360 = tl.broadcast_to(left_idx_359, (8, 8, 2, 2))
        right_idx_361 = y_idx_356 * base130_batch
        right_idx_362 = tl.sum(right_idx_361, axis=2)
        right_idx_363 = tl.expand_dims(right_idx_362, 2)
        right_idx_364 = tl.broadcast_to(right_idx_363, (8, 8, 2, 2))
        left_idx_365 = tl.reshape(left_idx_360, (8, 32))
        right_idx_366 = tl.reshape(right_idx_364, (8, 32))
        ileft_367 = tl.cast(left_354, tl.int32, bitcast=True)
        iright_368 = tl.cast(right_355, tl.int32, bitcast=True)
        ix_369 = tl.cast(v15, tl.int32, bitcast=True)
        cond_370 = left_354 > right_355
        cond_371 = cond_370.to(tl.int32)
        cond_372 = cond_371 != base150_batch
        ret_373 = ileft_367 ^ iright_368
        ret_374 = tl.where(cond_372, ret_373, base78_batch)
        ret_375 = ix_369 ^ ret_374
        new_ids_376 = left_idx_365 ^ right_idx_366
        new_ids_377 = tl.where(cond_372, new_ids_376, base78_batch)
        new_ids_378 = new_ids_344 ^ new_ids_377
        v16 = tl.cast(ret_375, tl.float32, bitcast=True)
        y_379 = tl.reshape(v16, (8, 16, 2, 1))
        left_380 = y_379 * base134_batch
        left_381 = tl.sum(left_380, axis=2)
        left_382 = tl.expand_dims(left_381, 2)
        left_383 = tl.broadcast_to(left_382, (8, 16, 2, 1))
        right_384 = y_379 * base136_batch
        right_385 = tl.sum(right_384, axis=2)
        right_386 = tl.expand_dims(right_385, 2)
        right_387 = tl.broadcast_to(right_386, (8, 16, 2, 1))
        left_388 = tl.reshape(left_383, (8, 32))
        right_389 = tl.reshape(right_387, (8, 32))
        y_idx_390 = tl.reshape(new_ids_378, (8, 16, 2, 1))
        left_idx_391 = y_idx_390 * base137_batch
        left_idx_392 = tl.sum(left_idx_391, axis=2)
        left_idx_393 = tl.expand_dims(left_idx_392, 2)
        left_idx_394 = tl.broadcast_to(left_idx_393, (8, 16, 2, 1))
        right_idx_395 = y_idx_390 * base138_batch
        right_idx_396 = tl.sum(right_idx_395, axis=2)
        right_idx_397 = tl.expand_dims(right_idx_396, 2)
        right_idx_398 = tl.broadcast_to(right_idx_397, (8, 16, 2, 1))
        left_idx_399 = tl.reshape(left_idx_394, (8, 32))
        right_idx_400 = tl.reshape(right_idx_398, (8, 32))
        ileft_401 = tl.cast(left_388, tl.int32, bitcast=True)
        iright_402 = tl.cast(right_389, tl.int32, bitcast=True)
        ix_403 = tl.cast(v16, tl.int32, bitcast=True)
        cond_404 = left_388 > right_389
        cond_405 = cond_404.to(tl.int32)
        cond_406 = cond_405 != base150_batch
        ret_407 = ileft_401 ^ iright_402
        ret_408 = tl.where(cond_406, ret_407, base78_batch)
        ret_409 = ix_403 ^ ret_408
        new_ids_410 = left_idx_399 ^ right_idx_400
        new_ids_411 = tl.where(cond_406, new_ids_410, base78_batch)
        new_ids_412 = new_ids_378 ^ new_ids_411
        v17 = tl.cast(ret_409, tl.float32, bitcast=True)
        v18 = i_c != c0_i32
        if v18:
            y_413 = tl.reshape(v17, (8, 1, 2, 16))
            left_414 = tl.broadcast_to(base133_batch, (8, 1, 2, 16))
            left_415 = y_413 * left_414
            left_416 = tl.sum(left_415, axis=2)
            left_417 = tl.expand_dims(left_416, 2)
            left_418 = tl.broadcast_to(left_417, (8, 1, 2, 16))
            right_419 = tl.broadcast_to(base135_batch, (8, 1, 2, 16))
            right_420 = y_413 * right_419
            right_421 = tl.sum(right_420, axis=2)
            right_422 = tl.expand_dims(right_421, 2)
            right_423 = tl.broadcast_to(right_422, (8, 1, 2, 16))
            left_424 = tl.reshape(left_418, (8, 32))
            right_425 = tl.reshape(right_423, (8, 32))
            y_idx_426 = tl.reshape(new_ids_412, (8, 1, 2, 16))
            left_idx_427 = tl.broadcast_to(base132_batch, (8, 1, 2, 16))
            left_idx_428 = y_idx_426 * left_idx_427
            left_idx_429 = tl.sum(left_idx_428, axis=2)
            left_idx_430 = tl.expand_dims(left_idx_429, 2)
            left_idx_431 = tl.broadcast_to(left_idx_430, (8, 1, 2, 16))
            right_idx_432 = y_idx_426 * base149_batch
            right_idx_433 = tl.sum(right_idx_432, axis=2)
            right_idx_434 = tl.expand_dims(right_idx_433, 2)
            right_idx_435 = tl.broadcast_to(right_idx_434, (8, 1, 2, 16))
            left_idx_436 = tl.reshape(left_idx_431, (8, 32))
            right_idx_437 = tl.reshape(right_idx_435, (8, 32))
            ileft_438 = tl.cast(left_424, tl.int32, bitcast=True)
            iright_439 = tl.cast(right_425, tl.int32, bitcast=True)
            ix_440 = tl.cast(v17, tl.int32, bitcast=True)
            cond_441 = left_424 > right_425
            ret_442 = ileft_438 ^ iright_439
            ret_443 = tl.where(cond_441, ret_442, base78_batch)
            ret_444 = ix_440 ^ ret_443
            new_ids_445 = left_idx_436 ^ right_idx_437
            new_ids_446 = tl.where(cond_441, new_ids_445, base78_batch)
            new_ids_447 = new_ids_412 ^ new_ids_446
            v20 = tl.cast(ret_444, tl.float32, bitcast=True)
            y_448 = tl.reshape(v20, (8, 2, 2, 8))
            left_449 = y_448 * base151_batch
            left_450 = tl.sum(left_449, axis=2)
            left_451 = tl.expand_dims(left_450, 2)
            left_452 = tl.broadcast_to(left_451, (8, 2, 2, 8))
            right_453 = y_448 * base152_batch
            right_454 = tl.sum(right_453, axis=2)
            right_455 = tl.expand_dims(right_454, 2)
            right_456 = tl.broadcast_to(right_455, (8, 2, 2, 8))
            left_457 = tl.reshape(left_452, (8, 32))
            right_458 = tl.reshape(right_456, (8, 32))
            y_idx_459 = tl.reshape(new_ids_447, (8, 2, 2, 8))
            left_idx_460 = y_idx_459 * base153_batch
            left_idx_461 = tl.sum(left_idx_460, axis=2)
            left_idx_462 = tl.expand_dims(left_idx_461, 2)
            left_idx_463 = tl.broadcast_to(left_idx_462, (8, 2, 2, 8))
            right_idx_464 = y_idx_459 * base144_batch
            right_idx_465 = tl.sum(right_idx_464, axis=2)
            right_idx_466 = tl.expand_dims(right_idx_465, 2)
            right_idx_467 = tl.broadcast_to(right_idx_466, (8, 2, 2, 8))
            left_idx_468 = tl.reshape(left_idx_463, (8, 32))
            right_idx_469 = tl.reshape(right_idx_467, (8, 32))
            ileft_470 = tl.cast(left_457, tl.int32, bitcast=True)
            iright_471 = tl.cast(right_458, tl.int32, bitcast=True)
            ix_472 = tl.cast(v20, tl.int32, bitcast=True)
            cond_473 = left_457 > right_458
            ret_474 = ileft_470 ^ iright_471
            ret_475 = tl.where(cond_473, ret_474, base78_batch)
            ret_476 = ix_472 ^ ret_475
            new_ids_477 = left_idx_468 ^ right_idx_469
            new_ids_478 = tl.where(cond_473, new_ids_477, base78_batch)
            new_ids_479 = new_ids_447 ^ new_ids_478
            v21 = tl.cast(ret_476, tl.float32, bitcast=True)
            y_480 = tl.reshape(v21, (8, 4, 2, 4))
            left_481 = y_480 * base146_batch
            left_482 = tl.sum(left_481, axis=2)
            left_483 = tl.expand_dims(left_482, 2)
            left_484 = tl.broadcast_to(left_483, (8, 4, 2, 4))
            right_485 = y_480 * base147_batch
            right_486 = tl.sum(right_485, axis=2)
            right_487 = tl.expand_dims(right_486, 2)
            right_488 = tl.broadcast_to(right_487, (8, 4, 2, 4))
            left_489 = tl.reshape(left_484, (8, 32))
            right_490 = tl.reshape(right_488, (8, 32))
            y_idx_491 = tl.reshape(new_ids_479, (8, 4, 2, 4))
            left_idx_492 = y_idx_491 * base148_batch
            left_idx_493 = tl.sum(left_idx_492, axis=2)
            left_idx_494 = tl.expand_dims(left_idx_493, 2)
            left_idx_495 = tl.broadcast_to(left_idx_494, (8, 4, 2, 4))
            right_idx_496 = y_idx_491 * base139_batch
            right_idx_497 = tl.sum(right_idx_496, axis=2)
            right_idx_498 = tl.expand_dims(right_idx_497, 2)
            right_idx_499 = tl.broadcast_to(right_idx_498, (8, 4, 2, 4))
            left_idx_500 = tl.reshape(left_idx_495, (8, 32))
            right_idx_501 = tl.reshape(right_idx_499, (8, 32))
            ileft_502 = tl.cast(left_489, tl.int32, bitcast=True)
            iright_503 = tl.cast(right_490, tl.int32, bitcast=True)
            ix_504 = tl.cast(v21, tl.int32, bitcast=True)
            cond_505 = left_489 > right_490
            ret_506 = ileft_502 ^ iright_503
            ret_507 = tl.where(cond_505, ret_506, base78_batch)
            ret_508 = ix_504 ^ ret_507
            new_ids_509 = left_idx_500 ^ right_idx_501
            new_ids_510 = tl.where(cond_505, new_ids_509, base78_batch)
            new_ids_511 = new_ids_479 ^ new_ids_510
            v22 = tl.cast(ret_508, tl.float32, bitcast=True)
            y_512 = tl.reshape(v22, (8, 8, 2, 2))
            left_513 = y_512 * base141_batch
            left_514 = tl.sum(left_513, axis=2)
            left_515 = tl.expand_dims(left_514, 2)
            left_516 = tl.broadcast_to(left_515, (8, 8, 2, 2))
            right_517 = y_512 * base142_batch
            right_518 = tl.sum(right_517, axis=2)
            right_519 = tl.expand_dims(right_518, 2)
            right_520 = tl.broadcast_to(right_519, (8, 8, 2, 2))
            left_521 = tl.reshape(left_516, (8, 32))
            right_522 = tl.reshape(right_520, (8, 32))
            y_idx_523 = tl.reshape(new_ids_511, (8, 8, 2, 2))
            left_idx_524 = y_idx_523 * base143_batch
            left_idx_525 = tl.sum(left_idx_524, axis=2)
            left_idx_526 = tl.expand_dims(left_idx_525, 2)
            left_idx_527 = tl.broadcast_to(left_idx_526, (8, 8, 2, 2))
            right_idx_528 = y_idx_523 * base130_batch
            right_idx_529 = tl.sum(right_idx_528, axis=2)
            right_idx_530 = tl.expand_dims(right_idx_529, 2)
            right_idx_531 = tl.broadcast_to(right_idx_530, (8, 8, 2, 2))
            left_idx_532 = tl.reshape(left_idx_527, (8, 32))
            right_idx_533 = tl.reshape(right_idx_531, (8, 32))
            ileft_534 = tl.cast(left_521, tl.int32, bitcast=True)
            iright_535 = tl.cast(right_522, tl.int32, bitcast=True)
            ix_536 = tl.cast(v22, tl.int32, bitcast=True)
            cond_537 = left_521 > right_522
            ret_538 = ileft_534 ^ iright_535
            ret_539 = tl.where(cond_537, ret_538, base78_batch)
            ret_540 = ix_536 ^ ret_539
            new_ids_541 = left_idx_532 ^ right_idx_533
            new_ids_542 = tl.where(cond_537, new_ids_541, base78_batch)
            new_ids_543 = new_ids_511 ^ new_ids_542
            v23 = tl.cast(ret_540, tl.float32, bitcast=True)
            y_544 = tl.reshape(v23, (8, 16, 2, 1))
            left_545 = y_544 * base134_batch
            left_546 = tl.sum(left_545, axis=2)
            left_547 = tl.expand_dims(left_546, 2)
            left_548 = tl.broadcast_to(left_547, (8, 16, 2, 1))
            right_549 = y_544 * base136_batch
            right_550 = tl.sum(right_549, axis=2)
            right_551 = tl.expand_dims(right_550, 2)
            right_552 = tl.broadcast_to(right_551, (8, 16, 2, 1))
            left_553 = tl.reshape(left_548, (8, 32))
            right_554 = tl.reshape(right_552, (8, 32))
            y_idx_555 = tl.reshape(new_ids_543, (8, 16, 2, 1))
            left_idx_556 = y_idx_555 * base137_batch
            left_idx_557 = tl.sum(left_idx_556, axis=2)
            left_idx_558 = tl.expand_dims(left_idx_557, 2)
            left_idx_559 = tl.broadcast_to(left_idx_558, (8, 16, 2, 1))
            right_idx_560 = y_idx_555 * base138_batch
            right_idx_561 = tl.sum(right_idx_560, axis=2)
            right_idx_562 = tl.expand_dims(right_idx_561, 2)
            right_idx_563 = tl.broadcast_to(right_idx_562, (8, 16, 2, 1))
            left_idx_564 = tl.reshape(left_idx_559, (8, 32))
            right_idx_565 = tl.reshape(right_idx_563, (8, 32))
            ileft_566 = tl.cast(left_553, tl.int32, bitcast=True)
            iright_567 = tl.cast(right_554, tl.int32, bitcast=True)
            ix_568 = tl.cast(v23, tl.int32, bitcast=True)
            cond_569 = left_553 > right_554
            ret_570 = ileft_566 ^ iright_567
            ret_571 = tl.where(cond_569, ret_570, base78_batch)
            ret_572 = ix_568 ^ ret_571
            new_ids_573 = left_idx_564 ^ right_idx_565
            new_ids_574 = tl.where(cond_569, new_ids_573, base78_batch)
            new_ids_575 = new_ids_543 ^ new_ids_574
            v24 = tl.cast(ret_572, tl.float32, bitcast=True)
            b_i_new = base115_batch.to(tl.float32)
            b_i_new_576 = b_i_62 * b_i_new
            b_i_new_577 = base115_batch.to(tl.int32)
            b_i_new_578 = base75_batch - b_i_new_577
            b_i_new_579 = b_i_new_578.to(tl.float32)
            b_i_new_580 = v24 * b_i_new_579
            b_i_new_581 = b_i_new_576 + b_i_new_580
            o_i_new = o_i_63 * b_i_new_577
            o_i_new_582 = new_ids_575 * b_i_new_578
            o_i_new_583 = o_i_new + o_i_new_582
            y_584 = tl.reshape(b_i_new_581, (8, 1, 2, 16))
            left_585 = y_584 * left_414
            left_586 = tl.sum(left_585, axis=2)
            left_587 = tl.expand_dims(left_586, 2)
            left_588 = tl.broadcast_to(left_587, (8, 1, 2, 16))
            right_589 = y_584 * right_419
            right_590 = tl.sum(right_589, axis=2)
            right_591 = tl.expand_dims(right_590, 2)
            right_592 = tl.broadcast_to(right_591, (8, 1, 2, 16))
            left_593 = tl.reshape(left_588, (8, 32))
            right_594 = tl.reshape(right_592, (8, 32))
            y_idx_595 = tl.reshape(o_i_new_583, (8, 1, 2, 16))
            left_idx_596 = y_idx_595 * left_idx_427
            left_idx_597 = tl.sum(left_idx_596, axis=2)
            left_idx_598 = tl.expand_dims(left_idx_597, 2)
            left_idx_599 = tl.broadcast_to(left_idx_598, (8, 1, 2, 16))
            right_idx_600 = y_idx_595 * base149_batch
            right_idx_601 = tl.sum(right_idx_600, axis=2)
            right_idx_602 = tl.expand_dims(right_idx_601, 2)
            right_idx_603 = tl.broadcast_to(right_idx_602, (8, 1, 2, 16))
            left_idx_604 = tl.reshape(left_idx_599, (8, 32))
            right_idx_605 = tl.reshape(right_idx_603, (8, 32))
            ileft_606 = tl.cast(left_593, tl.int32, bitcast=True)
            iright_607 = tl.cast(right_594, tl.int32, bitcast=True)
            ix_608 = tl.cast(b_i_new_581, tl.int32, bitcast=True)
            cond_609 = left_593 > right_594
            cond_610 = cond_609 != base68_batch
            ret_611 = ileft_606 ^ iright_607
            ret_612 = tl.where(cond_610, ret_611, base78_batch)
            ret_613 = ix_608 ^ ret_612
            new_ids_614 = left_idx_604 ^ right_idx_605
            new_ids_615 = tl.where(cond_610, new_ids_614, base78_batch)
            new_ids_616 = o_i_new_583 ^ new_ids_615
            o_i_617 = tl.cast(ret_613, tl.float32, bitcast=True)
            y_618 = tl.reshape(o_i_617, (8, 2, 2, 8))
            left_619 = y_618 * base151_batch
            left_620 = tl.sum(left_619, axis=2)
            left_621 = tl.expand_dims(left_620, 2)
            left_622 = tl.broadcast_to(left_621, (8, 2, 2, 8))
            right_623 = y_618 * base152_batch
            right_624 = tl.sum(right_623, axis=2)
            right_625 = tl.expand_dims(right_624, 2)
            right_626 = tl.broadcast_to(right_625, (8, 2, 2, 8))
            left_627 = tl.reshape(left_622, (8, 32))
            right_628 = tl.reshape(right_626, (8, 32))
            y_idx_629 = tl.reshape(new_ids_616, (8, 2, 2, 8))
            left_idx_630 = y_idx_629 * base153_batch
            left_idx_631 = tl.sum(left_idx_630, axis=2)
            left_idx_632 = tl.expand_dims(left_idx_631, 2)
            left_idx_633 = tl.broadcast_to(left_idx_632, (8, 2, 2, 8))
            right_idx_634 = y_idx_629 * base144_batch
            right_idx_635 = tl.sum(right_idx_634, axis=2)
            right_idx_636 = tl.expand_dims(right_idx_635, 2)
            right_idx_637 = tl.broadcast_to(right_idx_636, (8, 2, 2, 8))
            left_idx_638 = tl.reshape(left_idx_633, (8, 32))
            right_idx_639 = tl.reshape(right_idx_637, (8, 32))
            ileft_640 = tl.cast(left_627, tl.int32, bitcast=True)
            iright_641 = tl.cast(right_628, tl.int32, bitcast=True)
            ix_642 = tl.cast(o_i_617, tl.int32, bitcast=True)
            cond_643 = left_627 > right_628
            cond_644 = cond_643 != base68_batch
            ret_645 = ileft_640 ^ iright_641
            ret_646 = tl.where(cond_644, ret_645, base78_batch)
            ret_647 = ix_642 ^ ret_646
            new_ids_648 = left_idx_638 ^ right_idx_639
            new_ids_649 = tl.where(cond_644, new_ids_648, base78_batch)
            new_ids_650 = new_ids_616 ^ new_ids_649
            o_i_651 = tl.cast(ret_647, tl.float32, bitcast=True)
            y_652 = tl.reshape(o_i_651, (8, 4, 2, 4))
            left_653 = y_652 * base146_batch
            left_654 = tl.sum(left_653, axis=2)
            left_655 = tl.expand_dims(left_654, 2)
            left_656 = tl.broadcast_to(left_655, (8, 4, 2, 4))
            right_657 = y_652 * base147_batch
            right_658 = tl.sum(right_657, axis=2)
            right_659 = tl.expand_dims(right_658, 2)
            right_660 = tl.broadcast_to(right_659, (8, 4, 2, 4))
            left_661 = tl.reshape(left_656, (8, 32))
            right_662 = tl.reshape(right_660, (8, 32))
            y_idx_663 = tl.reshape(new_ids_650, (8, 4, 2, 4))
            left_idx_664 = y_idx_663 * base148_batch
            left_idx_665 = tl.sum(left_idx_664, axis=2)
            left_idx_666 = tl.expand_dims(left_idx_665, 2)
            left_idx_667 = tl.broadcast_to(left_idx_666, (8, 4, 2, 4))
            right_idx_668 = y_idx_663 * base139_batch
            right_idx_669 = tl.sum(right_idx_668, axis=2)
            right_idx_670 = tl.expand_dims(right_idx_669, 2)
            right_idx_671 = tl.broadcast_to(right_idx_670, (8, 4, 2, 4))
            left_idx_672 = tl.reshape(left_idx_667, (8, 32))
            right_idx_673 = tl.reshape(right_idx_671, (8, 32))
            ileft_674 = tl.cast(left_661, tl.int32, bitcast=True)
            iright_675 = tl.cast(right_662, tl.int32, bitcast=True)
            ix_676 = tl.cast(o_i_651, tl.int32, bitcast=True)
            cond_677 = left_661 > right_662
            cond_678 = cond_677 != base68_batch
            ret_679 = ileft_674 ^ iright_675
            ret_680 = tl.where(cond_678, ret_679, base78_batch)
            ret_681 = ix_676 ^ ret_680
            new_ids_682 = left_idx_672 ^ right_idx_673
            new_ids_683 = tl.where(cond_678, new_ids_682, base78_batch)
            new_ids_684 = new_ids_650 ^ new_ids_683
            o_i_685 = tl.cast(ret_681, tl.float32, bitcast=True)
            y_686 = tl.reshape(o_i_685, (8, 8, 2, 2))
            left_687 = y_686 * base141_batch
            left_688 = tl.sum(left_687, axis=2)
            left_689 = tl.expand_dims(left_688, 2)
            left_690 = tl.broadcast_to(left_689, (8, 8, 2, 2))
            right_691 = y_686 * base142_batch
            right_692 = tl.sum(right_691, axis=2)
            right_693 = tl.expand_dims(right_692, 2)
            right_694 = tl.broadcast_to(right_693, (8, 8, 2, 2))
            left_695 = tl.reshape(left_690, (8, 32))
            right_696 = tl.reshape(right_694, (8, 32))
            y_idx_697 = tl.reshape(new_ids_684, (8, 8, 2, 2))
            left_idx_698 = y_idx_697 * base143_batch
            left_idx_699 = tl.sum(left_idx_698, axis=2)
            left_idx_700 = tl.expand_dims(left_idx_699, 2)
            left_idx_701 = tl.broadcast_to(left_idx_700, (8, 8, 2, 2))
            right_idx_702 = y_idx_697 * base130_batch
            right_idx_703 = tl.sum(right_idx_702, axis=2)
            right_idx_704 = tl.expand_dims(right_idx_703, 2)
            right_idx_705 = tl.broadcast_to(right_idx_704, (8, 8, 2, 2))
            left_idx_706 = tl.reshape(left_idx_701, (8, 32))
            right_idx_707 = tl.reshape(right_idx_705, (8, 32))
            ileft_708 = tl.cast(left_695, tl.int32, bitcast=True)
            iright_709 = tl.cast(right_696, tl.int32, bitcast=True)
            ix_710 = tl.cast(o_i_685, tl.int32, bitcast=True)
            cond_711 = left_695 > right_696
            cond_712 = cond_711 != base68_batch
            ret_713 = ileft_708 ^ iright_709
            ret_714 = tl.where(cond_712, ret_713, base78_batch)
            ret_715 = ix_710 ^ ret_714
            new_ids_716 = left_idx_706 ^ right_idx_707
            new_ids_717 = tl.where(cond_712, new_ids_716, base78_batch)
            new_ids_718 = new_ids_684 ^ new_ids_717
            o_i_719 = tl.cast(ret_715, tl.float32, bitcast=True)
            y_720 = tl.reshape(o_i_719, (8, 16, 2, 1))
            left_721 = y_720 * base134_batch
            left_722 = tl.sum(left_721, axis=2)
            left_723 = tl.expand_dims(left_722, 2)
            left_724 = tl.broadcast_to(left_723, (8, 16, 2, 1))
            right_725 = y_720 * base136_batch
            right_726 = tl.sum(right_725, axis=2)
            right_727 = tl.expand_dims(right_726, 2)
            right_728 = tl.broadcast_to(right_727, (8, 16, 2, 1))
            left_729 = tl.reshape(left_724, (8, 32))
            right_730 = tl.reshape(right_728, (8, 32))
            y_idx_731 = tl.reshape(new_ids_718, (8, 16, 2, 1))
            left_idx_732 = y_idx_731 * base137_batch
            left_idx_733 = tl.sum(left_idx_732, axis=2)
            left_idx_734 = tl.expand_dims(left_idx_733, 2)
            left_idx_735 = tl.broadcast_to(left_idx_734, (8, 16, 2, 1))
            right_idx_736 = y_idx_731 * base138_batch
            right_idx_737 = tl.sum(right_idx_736, axis=2)
            right_idx_738 = tl.expand_dims(right_idx_737, 2)
            right_idx_739 = tl.broadcast_to(right_idx_738, (8, 16, 2, 1))
            left_idx_740 = tl.reshape(left_idx_735, (8, 32))
            right_idx_741 = tl.reshape(right_idx_739, (8, 32))
            ileft_742 = tl.cast(left_729, tl.int32, bitcast=True)
            iright_743 = tl.cast(right_730, tl.int32, bitcast=True)
            ix_744 = tl.cast(o_i_719, tl.int32, bitcast=True)
            cond_745 = left_729 > right_730
            cond_746 = cond_745 != base68_batch
            ret_747 = ileft_742 ^ iright_743
            ret_748 = tl.where(cond_746, ret_747, base78_batch)
            ret_749 = ix_744 ^ ret_748
            new_ids_750 = left_idx_740 ^ right_idx_741
            new_ids_751 = tl.where(cond_746, new_ids_750, base78_batch)
            new_ids_752 = new_ids_718 ^ new_ids_751
            o_i_753 = tl.cast(ret_749, tl.float32, bitcast=True)
            v19_result0, v19_result1 = o_i_753, new_ids_752
        else:
            y_413__r1 = tl.reshape(v17, (8, 1, 2, 16))
            left_414__r1 = tl.broadcast_to(base133_batch, (8, 1, 2, 16))
            left_415__r1 = y_413__r1 * left_414__r1
            left_416__r1 = tl.sum(left_415__r1, axis=2)
            left_417__r1 = tl.expand_dims(left_416__r1, 2)
            left_418__r1 = tl.broadcast_to(left_417__r1, (8, 1, 2, 16))
            right_419__r1 = tl.broadcast_to(base135_batch, (8, 1, 2, 16))
            right_420__r1 = y_413__r1 * right_419__r1
            right_421__r1 = tl.sum(right_420__r1, axis=2)
            right_422__r1 = tl.expand_dims(right_421__r1, 2)
            right_423__r1 = tl.broadcast_to(right_422__r1, (8, 1, 2, 16))
            left_424__r1 = tl.reshape(left_418__r1, (8, 32))
            right_425__r1 = tl.reshape(right_423__r1, (8, 32))
            y_idx_426__r1 = tl.reshape(new_ids_412, (8, 1, 2, 16))
            left_idx_427__r1 = tl.broadcast_to(base132_batch, (8, 1, 2, 16))
            left_idx_428__r1 = y_idx_426__r1 * left_idx_427__r1
            left_idx_429__r1 = tl.sum(left_idx_428__r1, axis=2)
            left_idx_430__r1 = tl.expand_dims(left_idx_429__r1, 2)
            left_idx_431__r1 = tl.broadcast_to(left_idx_430__r1, (8, 1, 2, 16))
            right_idx_432__r1 = y_idx_426__r1 * base149_batch
            right_idx_433__r1 = tl.sum(right_idx_432__r1, axis=2)
            right_idx_434__r1 = tl.expand_dims(right_idx_433__r1, 2)
            right_idx_435__r1 = tl.broadcast_to(right_idx_434__r1, (8, 1, 2, 16))
            left_idx_436__r1 = tl.reshape(left_idx_431__r1, (8, 32))
            right_idx_437__r1 = tl.reshape(right_idx_435__r1, (8, 32))
            ileft_438__r1 = tl.cast(left_424__r1, tl.int32, bitcast=True)
            iright_439__r1 = tl.cast(right_425__r1, tl.int32, bitcast=True)
            ix_440__r1 = tl.cast(v17, tl.int32, bitcast=True)
            cond_441__r1 = left_424__r1 > right_425__r1
            cond_442 = cond_441__r1 != base68_batch
            ret_443__r1 = ileft_438__r1 ^ iright_439__r1
            ret_444__r1 = tl.where(cond_442, ret_443__r1, base78_batch)
            ret_445 = ix_440__r1 ^ ret_444__r1
            new_ids_446__r1 = left_idx_436__r1 ^ right_idx_437__r1
            new_ids_447__r1 = tl.where(cond_442, new_ids_446__r1, base78_batch)
            new_ids_448 = new_ids_412 ^ new_ids_447__r1
            o_i_449 = tl.cast(ret_445, tl.float32, bitcast=True)
            y_450 = tl.reshape(o_i_449, (8, 2, 2, 8))
            left_451__r1 = y_450 * base151_batch
            left_452__r1 = tl.sum(left_451__r1, axis=2)
            left_453 = tl.expand_dims(left_452__r1, 2)
            left_454 = tl.broadcast_to(left_453, (8, 2, 2, 8))
            right_455__r1 = y_450 * base152_batch
            right_456__r1 = tl.sum(right_455__r1, axis=2)
            right_457 = tl.expand_dims(right_456__r1, 2)
            right_458__r1 = tl.broadcast_to(right_457, (8, 2, 2, 8))
            left_459 = tl.reshape(left_454, (8, 32))
            right_460 = tl.reshape(right_458__r1, (8, 32))
            y_idx_461 = tl.reshape(new_ids_448, (8, 2, 2, 8))
            left_idx_462__r1 = y_idx_461 * base153_batch
            left_idx_463__r1 = tl.sum(left_idx_462__r1, axis=2)
            left_idx_464 = tl.expand_dims(left_idx_463__r1, 2)
            left_idx_465 = tl.broadcast_to(left_idx_464, (8, 2, 2, 8))
            right_idx_466__r1 = y_idx_461 * base144_batch
            right_idx_467__r1 = tl.sum(right_idx_466__r1, axis=2)
            right_idx_468 = tl.expand_dims(right_idx_467__r1, 2)
            right_idx_469__r1 = tl.broadcast_to(right_idx_468, (8, 2, 2, 8))
            left_idx_470 = tl.reshape(left_idx_465, (8, 32))
            right_idx_471 = tl.reshape(right_idx_469__r1, (8, 32))
            ileft_472 = tl.cast(left_459, tl.int32, bitcast=True)
            iright_473 = tl.cast(right_460, tl.int32, bitcast=True)
            ix_474 = tl.cast(o_i_449, tl.int32, bitcast=True)
            cond_475 = left_459 > right_460
            cond_476 = cond_475 != base68_batch
            ret_477 = ileft_472 ^ iright_473
            ret_478 = tl.where(cond_476, ret_477, base78_batch)
            ret_479 = ix_474 ^ ret_478
            new_ids_480 = left_idx_470 ^ right_idx_471
            new_ids_481 = tl.where(cond_476, new_ids_480, base78_batch)
            new_ids_482 = new_ids_448 ^ new_ids_481
            o_i_483 = tl.cast(ret_479, tl.float32, bitcast=True)
            y_484 = tl.reshape(o_i_483, (8, 4, 2, 4))
            left_485 = y_484 * base146_batch
            left_486 = tl.sum(left_485, axis=2)
            left_487 = tl.expand_dims(left_486, 2)
            left_488 = tl.broadcast_to(left_487, (8, 4, 2, 4))
            right_489 = y_484 * base147_batch
            right_490__r1 = tl.sum(right_489, axis=2)
            right_491 = tl.expand_dims(right_490__r1, 2)
            right_492 = tl.broadcast_to(right_491, (8, 4, 2, 4))
            left_493 = tl.reshape(left_488, (8, 32))
            right_494 = tl.reshape(right_492, (8, 32))
            y_idx_495 = tl.reshape(new_ids_482, (8, 4, 2, 4))
            left_idx_496 = y_idx_495 * base148_batch
            left_idx_497 = tl.sum(left_idx_496, axis=2)
            left_idx_498 = tl.expand_dims(left_idx_497, 2)
            left_idx_499 = tl.broadcast_to(left_idx_498, (8, 4, 2, 4))
            right_idx_500 = y_idx_495 * base139_batch
            right_idx_501__r1 = tl.sum(right_idx_500, axis=2)
            right_idx_502 = tl.expand_dims(right_idx_501__r1, 2)
            right_idx_503 = tl.broadcast_to(right_idx_502, (8, 4, 2, 4))
            left_idx_504 = tl.reshape(left_idx_499, (8, 32))
            right_idx_505 = tl.reshape(right_idx_503, (8, 32))
            ileft_506 = tl.cast(left_493, tl.int32, bitcast=True)
            iright_507 = tl.cast(right_494, tl.int32, bitcast=True)
            ix_508 = tl.cast(o_i_483, tl.int32, bitcast=True)
            cond_509 = left_493 > right_494
            cond_510 = cond_509 != base68_batch
            ret_511 = ileft_506 ^ iright_507
            ret_512 = tl.where(cond_510, ret_511, base78_batch)
            ret_513 = ix_508 ^ ret_512
            new_ids_514 = left_idx_504 ^ right_idx_505
            new_ids_515 = tl.where(cond_510, new_ids_514, base78_batch)
            new_ids_516 = new_ids_482 ^ new_ids_515
            o_i_517 = tl.cast(ret_513, tl.float32, bitcast=True)
            y_518 = tl.reshape(o_i_517, (8, 8, 2, 2))
            left_519 = y_518 * base141_batch
            left_520 = tl.sum(left_519, axis=2)
            left_521__r1 = tl.expand_dims(left_520, 2)
            left_522 = tl.broadcast_to(left_521__r1, (8, 8, 2, 2))
            right_523 = y_518 * base142_batch
            right_524 = tl.sum(right_523, axis=2)
            right_525 = tl.expand_dims(right_524, 2)
            right_526 = tl.broadcast_to(right_525, (8, 8, 2, 2))
            left_527 = tl.reshape(left_522, (8, 32))
            right_528 = tl.reshape(right_526, (8, 32))
            y_idx_529 = tl.reshape(new_ids_516, (8, 8, 2, 2))
            left_idx_530 = y_idx_529 * base143_batch
            left_idx_531 = tl.sum(left_idx_530, axis=2)
            left_idx_532__r1 = tl.expand_dims(left_idx_531, 2)
            left_idx_533 = tl.broadcast_to(left_idx_532__r1, (8, 8, 2, 2))
            right_idx_534 = y_idx_529 * base130_batch
            right_idx_535 = tl.sum(right_idx_534, axis=2)
            right_idx_536 = tl.expand_dims(right_idx_535, 2)
            right_idx_537 = tl.broadcast_to(right_idx_536, (8, 8, 2, 2))
            left_idx_538 = tl.reshape(left_idx_533, (8, 32))
            right_idx_539 = tl.reshape(right_idx_537, (8, 32))
            ileft_540 = tl.cast(left_527, tl.int32, bitcast=True)
            iright_541 = tl.cast(right_528, tl.int32, bitcast=True)
            ix_542 = tl.cast(o_i_517, tl.int32, bitcast=True)
            cond_543 = left_527 > right_528
            cond_544 = cond_543 != base68_batch
            ret_545 = ileft_540 ^ iright_541
            ret_546 = tl.where(cond_544, ret_545, base78_batch)
            ret_547 = ix_542 ^ ret_546
            new_ids_548 = left_idx_538 ^ right_idx_539
            new_ids_549 = tl.where(cond_544, new_ids_548, base78_batch)
            new_ids_550 = new_ids_516 ^ new_ids_549
            o_i_551 = tl.cast(ret_547, tl.float32, bitcast=True)
            y_552 = tl.reshape(o_i_551, (8, 16, 2, 1))
            left_553__r1 = y_552 * base134_batch
            left_554 = tl.sum(left_553__r1, axis=2)
            left_555 = tl.expand_dims(left_554, 2)
            left_556 = tl.broadcast_to(left_555, (8, 16, 2, 1))
            right_557 = y_552 * base136_batch
            right_558 = tl.sum(right_557, axis=2)
            right_559 = tl.expand_dims(right_558, 2)
            right_560 = tl.broadcast_to(right_559, (8, 16, 2, 1))
            left_561 = tl.reshape(left_556, (8, 32))
            right_562 = tl.reshape(right_560, (8, 32))
            y_idx_563 = tl.reshape(new_ids_550, (8, 16, 2, 1))
            left_idx_564__r1 = y_idx_563 * base137_batch
            left_idx_565 = tl.sum(left_idx_564__r1, axis=2)
            left_idx_566 = tl.expand_dims(left_idx_565, 2)
            left_idx_567 = tl.broadcast_to(left_idx_566, (8, 16, 2, 1))
            right_idx_568 = y_idx_563 * base138_batch
            right_idx_569 = tl.sum(right_idx_568, axis=2)
            right_idx_570 = tl.expand_dims(right_idx_569, 2)
            right_idx_571 = tl.broadcast_to(right_idx_570, (8, 16, 2, 1))
            left_idx_572 = tl.reshape(left_idx_567, (8, 32))
            right_idx_573 = tl.reshape(right_idx_571, (8, 32))
            ileft_574 = tl.cast(left_561, tl.int32, bitcast=True)
            iright_575 = tl.cast(right_562, tl.int32, bitcast=True)
            ix_576 = tl.cast(o_i_551, tl.int32, bitcast=True)
            cond_577 = left_561 > right_562
            cond_578 = cond_577 != base68_batch
            ret_579 = ileft_574 ^ iright_575
            ret_580 = tl.where(cond_578, ret_579, base78_batch)
            ret_581 = ix_576 ^ ret_580
            new_ids_582 = left_idx_572 ^ right_idx_573
            new_ids_583 = tl.where(cond_578, new_ids_582, base78_batch)
            new_ids_584 = new_ids_550 ^ new_ids_583
            o_i_585 = tl.cast(ret_581, tl.float32, bitcast=True)
            v19_result0, v19_result1 = o_i_585, new_ids_584
        b_i_62, o_i_63 = v19_result0, v19_result1
    o_i_result0, o_i_result1 = b_i_62, o_i_63
    m_top_52 = tl.arange(0, 4)
    m_top_53 = m_top_52 == m_top
    top_lead = tl.expand_dims(m_top_53, 0)
    top_batch = tl.broadcast_to(top_lead, (8, 4))
    b_top = tl.expand_dims(top_batch, 2)
    b_top_54 = tl.reshape(o_i_result1, (8, 4, 8))
    b_top_55 = b_top.to(tl.int32)
    b_top_56 = tl.broadcast_to(b_top_55, (8, 4, 8))
    b_top_57 = b_top_56 * b_top_54
    b_top_58 = tl.sum(b_top_57, axis=1)
    p_b_59 = p_q_10 * c8_i32
    p_b_60 = (block_indices + p_b_59)
    result_width = tl.full((), 64, tl.int64)
    flat = tl.reshape(b_top_58, (64,))
    p_b_61 = tl.make_block_ptr(base=p_b_60, shape=(result_width,), strides=(c1_i64,), offsets=(c0_i32,), block_shape=(64,), order=(0,))
    tl.store(p_b_61, flat)
    return
