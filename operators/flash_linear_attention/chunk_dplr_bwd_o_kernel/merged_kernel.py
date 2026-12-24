"""Reconstructed from merged.ttir for fl064.

Specialized to spec.json and physical grid (1, 8, 28).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 be89e72a8bd22c01d436f70d6b433f52163f77cdbe5338f691fcf51d627044f7
"""
import triton
import triton.language as tl


@triton.jit
def chunk_dplr_bwd_o_kernel(
    v,
    v_new,
    h,
    do,
    dh,
    dk,
    db,
    w,
    dq,
    dv,
    dw,
    gk,
    dgk_last,
    k,
    b,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    b_dgk_last = tl.full((256,), 0.000000e+00, tl.float32)
    NT = tl.full((), 15, tl.int32)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c512_i64 = tl.full((), 512, tl.int64)
    c0_i32 = tl.full((), 0, tl.int32)
    c32768_i32 = tl.full((), 32768, tl.int32)
    b_gk_last = tl.full((256,), float("-inf"), tl.float32)
    m_k = tl.full((256,), 256, tl.int32)
    cst = tl.full((16, 256), 0.000000e+00, tl.float32)
    c256_i64 = tl.full((), 256, tl.int64)
    c1_i64 = tl.full((), 1, tl.int64)
    c128_i64 = tl.full((), 128, tl.int64)
    c32_i32 = tl.full((), 32, tl.int32)
    c16_i32 = tl.full((), 16, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    stride_qk = tl.full((), 1024, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 8, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    NT_0 = T + NT
    NT_1 = NT_0 // c16_i32
    i_tg = v3 * NT_1
    i_tg_2 = i_tg + v1
    v5 = v3 * T
    v_3 = v5 * c4_i32
    v_4 = v_3 + v4
    v_5 = v_4 * c128_i32
    v_6 = (v + v_5)
    v_new_7 = (v_new + v_5)
    do_8 = (do + v_5)
    h_9 = i_tg_2 * c4_i32
    h_10 = h_9 + v4
    h_11 = h_10 * c32768_i32
    h_12 = (h + h_11)
    dh_13 = (dh + h_11)
    dk_14 = v_4 * c256_i32
    dk_15 = (dk + dk_14)
    k_16 = (k + dk_14)
    db_17 = (db + dk_14)
    b_18 = (b + dk_14)
    dw_19 = (dw + dk_14)
    dv_20 = (dv + v_5)
    dq_21 = (dq + dk_14)
    dgk_last_22 = h_10 * c256_i32
    dgk_last_23 = (dgk_last + dgk_last_22)
    gk_24 = (gk + dk_14)
    p_v = v1 * c16_i32
    p_v_25 = T.to(tl.int64)
    p_h = v0 * c32_i32
    b_dq, b_dk, b_dw, b_db, b_dgk_last_52 = cst, cst, cst, cst, b_dgk_last
    for i_v in tl.range(c0_i32, c4_i32, c1_i32):
        p_v_53 = i_v * c32_i32
        p_v_54 = tl.make_block_ptr(base=v_6, shape=(p_v_25, c128_i64), strides=(c512_i64, c1_i64), offsets=(p_v, p_v_53), block_shape=(16, 32), order=(1, 0))
        p_v_new = tl.make_block_ptr(base=v_new_7, shape=(p_v_25, c128_i64), strides=(c512_i64, c1_i64), offsets=(p_v, p_v_53), block_shape=(16, 32), order=(1, 0))
        p_do = tl.make_block_ptr(base=do_8, shape=(p_v_25, c128_i64), strides=(c512_i64, c1_i64), offsets=(p_v, p_v_53), block_shape=(16, 32), order=(1, 0))
        p_h_55 = tl.make_block_ptr(base=h_12, shape=(c128_i64, c256_i64), strides=(c1_i64, c128_i64), offsets=(p_v_53, p_h), block_shape=(32, 256), order=(0, 1))
        p_dh = tl.make_block_ptr(base=dh_13, shape=(c128_i64, c256_i64), strides=(c1_i64, c128_i64), offsets=(p_v_53, p_h), block_shape=(32, 256), order=(0, 1))
        b_v = tl.load(p_v_54, boundary_check=(0, 1), padding_option='zero')
        b_v_new = tl.load(p_v_new, boundary_check=(0, 1), padding_option='zero')
        b_do = tl.load(p_do, boundary_check=(0, 1), padding_option='zero')
        b_h = tl.load(p_h_55, boundary_check=(0, 1), padding_option='zero')
        b_dh = tl.load(p_dh, boundary_check=(0, 1), padding_option='zero')
        b_dgk_last_56 = b_h * b_dh
        b_dgk_last_57 = b_dgk_last_56.to(tl.float32)
        b_dgk_last_58 = tl.sum(b_dgk_last_57, axis=0)
        b_dgk_last_59 = b_dgk_last_52 + b_dgk_last_58
        b_dq_60 = tl.dot(b_do, b_h, acc=b_dq, input_precision="ieee", out_dtype=tl.float32)
        b_dk_61 = tl.dot(b_v, b_dh, acc=b_dk, input_precision="ieee", out_dtype=tl.float32)
        b_db_62 = tl.dot(b_v_new, b_dh, acc=b_db, input_precision="ieee", out_dtype=tl.float32)
        p_dv = tl.make_block_ptr(base=dv_20, shape=(p_v_25, c128_i64), strides=(c512_i64, c1_i64), offsets=(p_v, p_v_53), block_shape=(16, 32), order=(1, 0))
        b_dv = tl.load(p_dv, boundary_check=(0, 1), padding_option='zero')
        b_dw_63 = tl.dot(b_dv, b_h, acc=b_dw, input_precision="ieee", out_dtype=tl.float32)
        b_dq, b_dk, b_dw, b_db, b_dgk_last_52 = b_dq_60, b_dk_61, b_dw_63, b_db_62, b_dgk_last_59
    b_dgk_last_26_result0, b_dgk_last_26_result1, b_dgk_last_26_result2, b_dgk_last_26_result3, b_dgk_last_26_result4 = b_dq, b_dk, b_dw, b_db, b_dgk_last_52
    m_k_27 = v0 * c32_i32
    m_k_28 = tl.arange(0, 256)
    m_k_29 = tl.broadcast_to(m_k_27, (256,))
    m_k_30 = m_k_29 + m_k_28
    m_k_31 = m_k_30 < m_k
    last_idx = v1 * c16_i32
    last_idx_32 = last_idx + c16_i32
    last_idx_33 = tl.minimum(last_idx_32, T)
    last_idx_34 = last_idx_33 - c1_i32
    b_gk_last_35 = last_idx_34 * stride_qk
    b_gk_last_36 = (gk_24 + b_gk_last_35)
    b_gk_last_37 = (b_gk_last_36 + m_k_27)
    b_gk_last_38 = tl.broadcast_to(b_gk_last_37, (256,))
    b_gk_last_39 = (b_gk_last_38 + m_k_28)
    b_gk_last_40 = tl.load(b_gk_last_39, mask=m_k_31, other=b_gk_last)
    b_dgk_last_41 = tl.exp2(b_gk_last_40)
    b_dgk_last_42 = b_dgk_last_26_result4 * b_dgk_last_41
    p_k = T.to(tl.int64)
    p_k_43 = tl.make_block_ptr(base=k_16, shape=(p_k, c256_i64), strides=(c1024_i64, c1_i64), offsets=(last_idx, m_k_27), block_shape=(16, 256), order=(1, 0))
    p_b = tl.make_block_ptr(base=b_18, shape=(p_k, c256_i64), strides=(c1024_i64, c1_i64), offsets=(last_idx, m_k_27), block_shape=(16, 256), order=(1, 0))
    b_k = tl.load(p_k_43, boundary_check=(0, 1), padding_option='zero')
    b_b = tl.load(p_b, boundary_check=(0, 1), padding_option='zero')
    b_dgk_last_44 = b_k.to(tl.float32)
    b_dgk_last_45 = b_dgk_last_44 * b_dgk_last_26_result1
    b_dgk_last_46 = tl.sum(b_dgk_last_45, axis=0)
    b_dgk_last_47 = b_dgk_last_42 + b_dgk_last_46
    b_dgk_last_48 = b_b.to(tl.float32)
    b_dgk_last_49 = b_dgk_last_48 * b_dgk_last_26_result3
    b_dgk_last_50 = tl.sum(b_dgk_last_49, axis=0)
    b_dgk_last_51 = b_dgk_last_47 + b_dgk_last_50
    v6 = tl.broadcast_to(dgk_last_23, (256,))
    v7 = (v6 + m_k_28)
    v8 = (v7 + m_k_29)
    tl.store(v8, b_dgk_last_51, mask=m_k_31)
    p_dw = tl.make_block_ptr(base=dw_19, shape=(p_k, c256_i64), strides=(c1024_i64, c1_i64), offsets=(last_idx, m_k_27), block_shape=(16, 256), order=(1, 0))
    p_dk = tl.make_block_ptr(base=dk_15, shape=(p_k, c256_i64), strides=(c1024_i64, c1_i64), offsets=(last_idx, m_k_27), block_shape=(16, 256), order=(1, 0))
    p_db = tl.make_block_ptr(base=db_17, shape=(p_k, c256_i64), strides=(c1024_i64, c1_i64), offsets=(last_idx, m_k_27), block_shape=(16, 256), order=(1, 0))
    p_dq = tl.make_block_ptr(base=dq_21, shape=(p_k, c256_i64), strides=(c1024_i64, c1_i64), offsets=(last_idx, m_k_27), block_shape=(16, 256), order=(1, 0))
    v9 = b_dgk_last_26_result2.to(tl.float16)
    tl.store(p_dw, v9, boundary_check=(0, 1))
    v10 = b_dgk_last_26_result1.to(tl.float16)
    tl.store(p_dk, v10, boundary_check=(0, 1))
    v11 = b_dgk_last_26_result3.to(tl.float16)
    tl.store(p_db, v11, boundary_check=(0, 1))
    v12 = b_dgk_last_26_result0.to(tl.float16)
    tl.store(p_dq, v12, boundary_check=(0, 1))
    return
