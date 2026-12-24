"""Reconstructed from merged.ttir for gc092.

Specialized to spec.json and physical grid (128, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 a4dea0838868530f987c603077e11cb87fad3b45cbf7ba280484b712275f02a1
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T', 'N'])
def chunk_kda_fwd_kernel_intra_token_parallel(
    q,
    k,
    g,
    beta,
    Aqk,
    Akk,
    scale,
    cu_seqlens,
    N,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BH: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    cst = tl.full((64, 64), 0.000000e+00, tl.float16)
    c1024_i32 = tl.full((), 1024, tl.int32)
    c4096_i32 = tl.full((), 4096, tl.int32)
    cst_0 = tl.full((64,), 16, tl.int32)
    cst_1 = tl.full((), 1.000000e+00, tl.float32)
    cst_2 = tl.full((64, 64), 0.000000e+00, tl.float32)
    cst_3 = tl.full((), 0.000000e+00, tl.float32)
    c1_i64 = tl.full((), 1, tl.int64)
    c64_i64 = tl.full((), 64, tl.int64)
    c0_i32 = tl.full((), 0, tl.int32)
    cst_4 = tl.full((64, 1), 64, tl.int32)
    cst_5 = tl.full((64,), 64, tl.int32)
    cst_6 = tl.full((64,), 64, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    c16_i32 = tl.full((), 16, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    v0 = tl.program_id(0)
    physical = tl.program_id(1)
    extent = tl.full((), 8, tl.int32)
    v1 = physical * extent
    bos = v0 // T
    bos_7 = bos * T
    i_t = v0 % T
    v2 = i_t >= T
    if v2:
        return
    else:
        i_c = i_t // c64_i32
        i_s = i_t % c64_i32
        i_s_8 = i_s // c16_i32
        i_tc = i_c * c64_i32
        i_ts = i_s_8 * c16_i32
        i_ts_9 = i_tc + i_ts
        q_10 = bos_7 * c4096_i32
        q_11 = (q + q_10)
        k_12 = (k + q_10)
        g_13 = (g + q_10)
        Aqk_14 = (Aqk + q_10)
        Akk_15 = bos_7 * c1024_i32
        Akk_16 = (Akk + Akk_15)
        beta_17 = bos_7 * c64_i32
        beta_18 = (beta + beta_17)
        o_hv = v1 * c8_i32
        o_hv_19 = tl.arange(0, 64)
        o_hv_20 = tl.broadcast_to(o_hv, (64,))
        o_hv_21 = o_hv_20 + o_hv_19
        o_k = tl.arange(0, 64)
        m_hv = o_hv_21 < cst_6
        m_k = o_k < cst_5
        m_hk = tl.expand_dims(m_hv, 1)
        m_hk_22 = tl.expand_dims(m_k, 0)
        m_hk_23 = tl.broadcast_to(m_hk, (64, 64))
        m_hk_24 = tl.broadcast_to(m_hk_22, (64, 64))
        m_hk_25 = m_hk_23 & m_hk_24
        p_qk = tl.expand_dims(o_hv_21, 1)
        p_qk_26 = p_qk * cst_4
        p_qk_27 = tl.expand_dims(o_k, 0)
        p_qk_28 = tl.broadcast_to(p_qk_26, (64, 64))
        p_qk_29 = tl.broadcast_to(p_qk_27, (64, 64))
        p_qk_30 = p_qk_28 + p_qk_29
        b_q = i_t * c4096_i32
        b_q_31 = (q_11 + b_q)
        b_q_32 = tl.broadcast_to(b_q_31, (64, 64))
        b_q_33 = (b_q_32 + p_qk_30)
        b_q_34 = tl.load(b_q_33, mask=m_hk_25, other=cst)
        b_q_35 = b_q_34.to(tl.float32)
        b_k = (k_12 + b_q)
        b_k_36 = tl.broadcast_to(b_k, (64, 64))
        b_k_37 = (b_k_36 + p_qk_30)
        b_k_38 = tl.load(b_k_37, mask=m_hk_25, other=cst)
        b_k_39 = b_k_38.to(tl.float32)
        p_g = (g_13 + b_q)
        p_g_40 = tl.make_block_ptr(base=p_g, shape=(c64_i64, c64_i64), strides=(c64_i64, c1_i64), offsets=(o_hv, c0_i32), block_shape=(64, 64), order=(1, 0))
        p_beta = i_t * c64_i32
        p_beta_41 = (beta_18 + p_beta)
        p_beta_42 = tl.make_block_ptr(base=p_beta_41, shape=(c64_i64,), strides=(c1_i64,), offsets=(o_hv,), block_shape=(64,), order=(0,))
        b_g = tl.load(p_g_40, boundary_check=(0, 1), padding_option='zero')
        b_k_43 = tl.load(p_beta_42, boundary_check=(0,), padding_option='zero')
        b_k_44 = b_k_43.to(tl.float32)
        b_k_45 = tl.expand_dims(b_k_44, 1)
        b_k_46 = tl.broadcast_to(b_k_45, (64, 64))
        b_k_47 = b_k_39 * b_k_46
        v3 = i_t + c1_i32
        v4 = i_ts_9 + c16_i32
        v5 = tl.minimum(T, v4)
        v6 = tl.minimum(v3, v5)
        b_Aqk = tl.broadcast_to(scale, (64,))
        v7 = (Aqk_14 + b_q)
        v8 = o_hv_21 * cst_6
        v9 = tl.broadcast_to(v7, (64,))
        v10 = (v9 + v8)
        v11 = i_t * c1024_i32
        v12 = (Akk_16 + v11)
        v13 = o_hv_21 * cst_0
        v14 = tl.broadcast_to(v12, (64,))
        v15 = (v14 + v13)
        v16 = c0_i32 - i_ts_9
        v17 = tl.broadcast_to(v16, (64,))
        for j in tl.range(i_ts_9, v6, c1_i32):
            b_kj = j * c4096_i32
            b_kj_48 = (k_12 + b_kj)
            b_kj_49 = tl.broadcast_to(b_kj_48, (64, 64))
            b_kj_50 = (b_kj_49 + p_qk_30)
            b_kj_51 = tl.load(b_kj_50, mask=m_hk_25, other=cst)
            b_kj_52 = b_kj_51.to(tl.float32)
            p_gj = (g_13 + b_kj)
            p_gj_53 = tl.make_block_ptr(base=p_gj, shape=(c64_i64, c64_i64), strides=(c64_i64, c1_i64), offsets=(o_hv, c0_i32), block_shape=(64, 64), order=(1, 0))
            b_gj = tl.load(p_gj_53, boundary_check=(0, 1), padding_option='zero')
            b_kgj = b_g - b_gj
            b_kgj_54 = tl.exp2(b_kgj)
            b_kgj_55 = b_kj_52 * b_kgj_54
            b_kgj_56 = tl.where(m_hk_24, b_kgj_55, cst_2)
            b_Aqk_57 = b_q_35 * b_kgj_56
            b_Aqk_58 = tl.sum(b_Aqk_57, axis=1)
            b_Aqk_59 = b_Aqk_58 * b_Aqk
            b_Akk = b_k_47 * b_kgj_56
            b_Akk_60 = tl.sum(b_Akk, axis=1)
            b_Akk_61 = j < i_t
            b_Akk_62 = tl.where(b_Akk_61, cst_1, cst_3)
            b_Akk_63 = tl.broadcast_to(b_Akk_62, (64,))
            b_Akk_64 = b_Akk_60 * b_Akk_63
            v18 = j % c64_i32
            v19 = tl.broadcast_to(v18, (64,))
            v20 = (v10 + v19)
            v21 = b_Aqk_59.to(tl.float16)
            tl.store(v20, v21, mask=m_hv)
            v22 = tl.broadcast_to(j, (64,))
            v23 = (v15 + v22)
            v24 = (v23 + v17)
            tl.store(v24, b_Akk_64, mask=m_hv)
        return
