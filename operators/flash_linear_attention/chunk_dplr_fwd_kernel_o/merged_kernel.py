"""Reconstructed from merged.ttir for fl066.

Specialized to spec.json and physical grid (1, 8, 28).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 948d2f36a267f018c91d0d9b4b1cdd2d8fe5926ea2e34819ac478d25eecb4335
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_dplr_fwd_kernel_o(
    qg,
    v,
    v_new,
    A_qk,
    A_qb,
    h,
    o,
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
    c8_i32 = tl.full((), 8, tl.int32)
    NT = tl.full((), 15, tl.int32)
    c65536_i32 = tl.full((), 65536, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    cst = tl.full((16, 16), 0.000000e+00, tl.float16)
    c64_i64 = tl.full((), 64, tl.int64)
    c16_i64 = tl.full((), 16, tl.int64)
    cst_0 = tl.full((16, 256), 0.000000e+00, tl.float32)
    c1_i64 = tl.full((), 1, tl.int64)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    c32_i32 = tl.full((), 32, tl.int32)
    c16_i32 = tl.full((), 16, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 8, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    NT_1 = T + NT
    NT_2 = NT_1 // c16_i32
    i_tg = v3 * NT_2
    i_tg_3 = i_tg + v1
    v5 = v3 * T
    p_qg = v5 * c4_i32
    p_qg_4 = p_qg + v4
    p_qg_5 = p_qg_4 * c256_i32
    p_qg_6 = (qg + p_qg_5)
    p_qg_7 = v1 * c16_i32
    p_qg_8 = T.to(tl.int64)
    p_h = i_tg_3 * c4_i32
    p_h_9 = p_h + v4
    p_h_10 = p_h_9 * c65536_i32
    p_h_11 = (h + p_h_10)
    p_h_12 = v0 * c32_i32
    b_o_34 = cst_0
    for i_k in tl.range(c0_i32, c8_i32, c1_i32):
        p_qg_35 = i_k * c32_i32
        p_qg_36 = tl.make_block_ptr(base=p_qg_6, shape=(p_qg_8, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_qg_7, p_qg_35), block_shape=(16, 32), order=(1, 0))
        p_h_37 = tl.make_block_ptr(base=p_h_11, shape=(c256_i64, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_qg_35, p_h_12), block_shape=(32, 256), order=(1, 0))
        b_qg = tl.load(p_qg_36, boundary_check=(0, 1), padding_option='zero')
        b_h = tl.load(p_h_37, boundary_check=(0, 1), padding_option='zero')
        b_o_38 = tl.dot(b_qg, b_h, acc=b_o_34, input_precision="ieee", out_dtype=tl.float32)
        b_o_34 = b_o_38
    b_o = b_o_34
    p_Aqk = v5 * c4_i32
    p_Aqk_13 = p_Aqk + v4
    p_Aqk_14 = p_Aqk_13 * c16_i32
    p_Aqk_15 = (A_qk + p_Aqk_14)
    p_Aqk_16 = v1 * c16_i32
    p_Aqk_17 = T.to(tl.int64)
    p_Aqk_18 = tl.make_block_ptr(base=p_Aqk_15, shape=(p_Aqk_17, c16_i64), strides=(c64_i64, c1_i64), offsets=(p_Aqk_16, c0_i32), block_shape=(16, 16), order=(1, 0))
    p_Aqb = (A_qb + p_Aqk_14)
    p_Aqb_19 = tl.make_block_ptr(base=p_Aqb, shape=(p_Aqk_17, c16_i64), strides=(c64_i64, c1_i64), offsets=(p_Aqk_16, c0_i32), block_shape=(16, 16), order=(1, 0))
    p_v = p_Aqk_13 * c256_i32
    p_v_20 = (v + p_v)
    p_v_21 = v0 * c32_i32
    p_v_22 = tl.make_block_ptr(base=p_v_20, shape=(p_Aqk_17, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_Aqk_16, p_v_21), block_shape=(16, 256), order=(1, 0))
    p_v_new = (v_new + p_v)
    p_v_new_23 = tl.make_block_ptr(base=p_v_new, shape=(p_Aqk_17, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_Aqk_16, p_v_21), block_shape=(16, 256), order=(1, 0))
    p_o = (o + p_v)
    p_o_24 = tl.make_block_ptr(base=p_o, shape=(p_Aqk_17, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_Aqk_16, p_v_21), block_shape=(16, 256), order=(1, 0))
    m_s = tl.arange(0, 16)
    m_s_25 = tl.expand_dims(m_s, 1)
    m_s_26 = tl.expand_dims(m_s, 0)
    m_s_27 = tl.broadcast_to(m_s_25, (16, 16))
    m_s_28 = tl.broadcast_to(m_s_26, (16, 16))
    m_s_29 = m_s_27 >= m_s_28
    b_Aqk = tl.load(p_Aqk_18, boundary_check=(0, 1), padding_option='zero')
    b_Aqb = tl.load(p_Aqb_19, boundary_check=(0, 1), padding_option='zero')
    b_Aqk_30 = tl.where(m_s_29, b_Aqk, cst)
    b_Aqb_31 = tl.where(m_s_29, b_Aqb, cst)
    b_v = tl.load(p_v_22, boundary_check=(0, 1), padding_option='zero')
    b_v_new = tl.load(p_v_new_23, boundary_check=(0, 1), padding_option='zero')
    b_o_32 = tl.dot(b_Aqk_30, b_v, acc=b_o, input_precision="ieee", out_dtype=tl.float32)
    b_o_33 = tl.dot(b_Aqb_31, b_v_new, acc=b_o_32, input_precision="ieee", out_dtype=tl.float32)
    v6 = b_o_33.to(tl.float16)
    tl.store(p_o_24, v6, boundary_check=(0, 1))
    return
