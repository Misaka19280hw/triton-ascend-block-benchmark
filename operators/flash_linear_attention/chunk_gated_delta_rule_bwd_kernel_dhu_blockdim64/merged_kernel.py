"""Reconstructed from merged.ttir for fl020.

Specialized to spec.json and physical grid (2, 28, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 6ecc9be8fd6a120fdf7b9ee5a352f7e9dc32a5ba7f9ba94437c6ee0a4dca3af9
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64(
    q,
    k,
    w,
    g,
    gk,
    dht,
    dh0,
    do,
    dh,
    dv,
    dv2,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    NT = tl.full((), 63, tl.int32)
    c65536_i64 = tl.full((), 65536, tl.int64)
    c_neg1_i32 = tl.full((), -1, tl.int32)
    dh_0 = tl.full((), 16384, tl.int64)
    cst = tl.full((64,), 0.000000e+00, tl.float32)
    cst_1 = tl.full((64, 128), 0.000000e+00, tl.float32)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c0_i32 = tl.full((), 0, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c32_i32 = tl.full((), 32, tl.int32)
    c4_i64 = tl.full((), 4, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    c64_i64 = tl.full((), 64, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 4, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = v1 // c4_i32
    v3 = v1 % c4_i32
    v4 = v2 * T
    NT_2 = T + NT
    NT_3 = NT_2 // c64_i32
    boh = v2 * NT_3
    q_4 = v4 * c4_i32
    q_5 = q_4 + v3
    q_6 = q_5.to(tl.int64)
    q_7 = q_6 * c64_i64
    q_8 = (q + q_7)
    k_9 = (k + q_7)
    w_10 = (w + q_7)
    do_11 = q_6 * c256_i64
    do_12 = (do + do_11)
    dv_13 = (dv + do_11)
    dv2_14 = (dv2 + do_11)
    dh_15 = boh * c4_i32
    dh_16 = dh_15 + v3
    dh_17 = dh_16.to(tl.int64)
    dh_18 = dh_17 * dh_0
    v5 = NT_3 - c1_i32
    p_dh1 = v0 * c32_i32
    p_g = (g + q_4)
    p_g_19 = (p_g + v3)
    p_g_20 = T.to(tl.int64)
    m_t = tl.arange(0, 64)
    m_t_21 = tl.broadcast_to(T, (64,))
    b_dh1 = tl.broadcast_to(scale, (64, 128))
    b_dh1_23 = cst_1
    for arg10 in tl.range(c_neg1_i32, v5, c1_i32):
        i_t_int64 = v5 - arg10
        i_t = i_t_int64 + c_neg1_i32
        i_t_int64_24 = i_t.to(tl.int64)
        p_dh1_25 = i_t_int64_24 * c65536_i64
        p_dh1_26 = dh_18 + p_dh1_25
        p_dh1_27 = (dh + p_dh1_26)
        p_dh1_28 = tl.make_block_ptr(base=p_dh1_27, shape=(c64_i64, c256_i64), strides=(c256_i64, c1_i64), offsets=(c0_i32, p_dh1), block_shape=(64, 128), order=(1, 0))
        v6 = b_dh1_23.to(tl.float16)
        tl.store(p_dh1_28, v6, boundary_check=(0, 1))
        last_idx = i_t_int64 * c64_i32
        last_idx_29 = tl.minimum(last_idx, T)
        last_idx_30 = last_idx_29 - c1_i32
        bg_last = v4 + last_idx_30
        bg_last_31 = bg_last * c4_i32
        bg_last_32 = (g + bg_last_31)
        bg_last_33 = (bg_last_32 + v3)
        bg_last_34 = tl.load(bg_last_33)
        p_g_35 = i_t * c64_i32
        p_g_36 = tl.make_block_ptr(base=p_g_19, shape=(p_g_20,), strides=(c4_i64,), offsets=(p_g_35,), block_shape=(64,), order=(0,))
        b_g = tl.load(p_g_36, boundary_check=(0,), padding_option='zero')
        bg_last_exp = tl.exp2(bg_last_34)
        b_g_exp = tl.exp2(b_g)
        p_dv = tl.make_block_ptr(base=dv_13, shape=(p_g_20, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_g_35, p_dh1), block_shape=(64, 128), order=(1, 0))
        p_dv2 = tl.make_block_ptr(base=dv2_14, shape=(p_g_20, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_g_35, p_dh1), block_shape=(64, 128), order=(1, 0))
        p_do = tl.make_block_ptr(base=do_12, shape=(p_g_20, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_g_35, p_dh1), block_shape=(64, 128), order=(1, 0))
        b_do = tl.load(p_do, boundary_check=(0, 1), padding_option='zero')
        p_k = tl.make_block_ptr(base=k_9, shape=(p_g_20, c64_i64), strides=(c256_i64, c1_i64), offsets=(p_g_35, c0_i32), block_shape=(64, 64), order=(1, 0))
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option='zero')
        b_dv = tl.dot(b_k, v6, acc=cst_1, input_precision="ieee", out_dtype=tl.float32)
        m_t_37 = tl.broadcast_to(p_g_35, (64,))
        m_t_38 = m_t_37 + m_t
        m_t_39 = m_t_38 < m_t_21
        b_dv_40 = tl.broadcast_to(bg_last_34, (64,))
        b_dv_41 = b_dv_40 - b_g
        b_dv_42 = tl.exp2(b_dv_41)
        b_dv_43 = tl.where(m_t_39, b_dv_42, cst)
        b_dv_44 = tl.expand_dims(b_dv_43, 1)
        b_dv_45 = tl.broadcast_to(b_dv_44, (64, 128))
        b_dv_46 = b_dv * b_dv_45
        b_dv_47 = tl.load(p_dv, boundary_check=(0, 1), padding_option='zero')
        b_dv_48 = b_dv_47.to(tl.float32)
        b_dv_49 = b_dv_46 + b_dv_48
        v7 = b_dv_49.to(tl.float16)
        tl.store(p_dv2, v7, boundary_check=(0, 1))
        p_w = tl.make_block_ptr(base=w_10, shape=(c64_i64, p_g_20), strides=(c1_i64, c256_i64), offsets=(c0_i32, p_g_35), block_shape=(64, 64), order=(0, 1))
        p_q = tl.make_block_ptr(base=q_8, shape=(c64_i64, p_g_20), strides=(c1_i64, c256_i64), offsets=(c0_i32, p_g_35), block_shape=(64, 64), order=(0, 1))
        b_w = tl.load(p_w, boundary_check=(0, 1), padding_option='zero')
        b_q = tl.load(p_q, boundary_check=(0, 1), padding_option='zero')
        b_dh1_50 = tl.broadcast_to(bg_last_exp, (64, 128))
        b_dh1_51 = b_dh1_23 * b_dh1_50
        b_q_52 = tl.expand_dims(b_g_exp, 0)
        b_q_53 = b_q.to(tl.float32)
        b_q_54 = tl.broadcast_to(b_q_52, (64, 64))
        b_q_55 = b_q_53 * b_q_54
        b_dh1_56 = b_do.to(tl.float32)
        b_dh1_57 = tl.dot(b_q_55, b_dh1_56, acc=cst_1, input_precision="ieee", out_dtype=tl.float32)
        b_dh1_58 = b_dh1_57 * b_dh1
        b_dh1_59 = tl.dot(b_w, v7, acc=cst_1, input_precision="ieee", out_dtype=tl.float32)
        b_dh1_60 = b_dh1_58 - b_dh1_59
        b_dh1_61 = b_dh1_51 + b_dh1_60
        b_dh1_23 = b_dh1_61
    b_dh1_22 = b_dh1_23
    return
