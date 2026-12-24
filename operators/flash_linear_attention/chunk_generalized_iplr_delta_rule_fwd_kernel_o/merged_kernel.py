"""Reconstructed from merged.ttir for fl072.

Specialized to spec.json and physical grid (2, 2, 56).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 f8b863854d498beebcb907b40e209ca5b16ce600599baf2b9e904a021458c5bd
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_generalized_iplr_delta_rule_fwd_kernel_o(
    q,
    k,
    v,
    u,
    b,
    h,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    NT = tl.full((), 63, tl.int32)
    c2048_i64 = tl.full((), 2048, tl.int64)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    h_0 = tl.full((), 131072, tl.int32)
    cst = tl.full((64, 64), 0.000000e+00, tl.float32)
    zWide = tl.full((64, 256), 0.000000e+00, tl.float32)
    c512_i64 = tl.full((), 512, tl.int64)
    c1_i64 = tl.full((), 1, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c512_i32 = tl.full((), 512, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 4, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    NT_1 = T + NT
    NT_2 = NT_1 // c64_i32
    i_tg = v3 * NT_2
    i_tg_3 = i_tg + v1
    v5 = v3 * T
    q_4 = v5 * c4_i32
    q_5 = q_4 + v4
    q_6 = q_5 * c256_i32
    q_7 = (q + q_6)
    k_8 = (k + q_6)
    b_9 = (b + q_6)
    v_10 = q_5 * c512_i32
    v_11 = (v + v_10)
    u_12 = (u + v_10)
    o_13 = (o + v_10)
    h_14 = i_tg_3 * c4_i32
    h_15 = h_14 + v4
    h_16 = h_15 * h_0
    h_17 = (h + h_16)
    p_q = v1 * c64_i32
    p_q_18 = T.to(tl.int64)
    p_h = v0 * c64_i32
    b_o_32, b_Aqk_33, b_Aqb_34 = zWide, cst, cst
    for i_k in tl.range(c0_i32, c4_i32, c1_i32):
        p_q_35 = i_k * c64_i32
        p_q_36 = tl.make_block_ptr(base=q_7, shape=(p_q_18, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_q, p_q_35), block_shape=(64, 64), order=(1, 0))
        p_k = tl.make_block_ptr(base=k_8, shape=(c256_i64, p_q_18), strides=(c1_i64, c1024_i64), offsets=(p_q_35, p_q), block_shape=(64, 64), order=(0, 1))
        p_h_37 = tl.make_block_ptr(base=h_17, shape=(c256_i64, c512_i64), strides=(c512_i64, c1_i64), offsets=(p_q_35, p_h), block_shape=(64, 256), order=(1, 0))
        p_b = tl.make_block_ptr(base=b_9, shape=(c256_i64, p_q_18), strides=(c1_i64, c1024_i64), offsets=(p_q_35, p_q), block_shape=(64, 64), order=(0, 1))
        b_q = tl.load(p_q_36, boundary_check=(0, 1), padding_option='zero')
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option='zero')
        b_b = tl.load(p_b, boundary_check=(0, 1), padding_option='zero')
        b_h = tl.load(p_h_37, boundary_check=(0, 1), padding_option='zero')
        b_o_38 = tl.dot(b_q, b_h, acc=b_o_32, input_precision="ieee", out_dtype=tl.float32)
        b_Aqk_39 = tl.dot(b_q, b_k, acc=b_Aqk_33, input_precision="ieee", out_dtype=tl.float32)
        b_Aqb_40 = tl.dot(b_q, b_b, acc=b_Aqb_34, input_precision="ieee", out_dtype=tl.float32)
        b_o_32, b_Aqk_33, b_Aqb_34 = b_o_38, b_Aqk_39, b_Aqb_40
    b_Aqb_result0, b_Aqb_result1, b_Aqb_result2 = b_o_32, b_Aqk_33, b_Aqb_34
    o_i = tl.arange(0, 64)
    m_A = tl.expand_dims(o_i, 1)
    m_A_19 = tl.expand_dims(o_i, 0)
    m_A_20 = tl.broadcast_to(m_A, (64, 64))
    m_A_21 = tl.broadcast_to(m_A_19, (64, 64))
    m_A_22 = m_A_20 >= m_A_21
    b_Aqk = tl.where(m_A_22, b_Aqb_result1, cst)
    b_Aqb_23 = tl.where(m_A_22, b_Aqb_result2, cst)
    p_v = v1 * c64_i32
    p_v_24 = v0 * c64_i32
    p_v_25 = T.to(tl.int64)
    p_v_26 = tl.make_block_ptr(base=v_11, shape=(p_v_25, c512_i64), strides=(c2048_i64, c1_i64), offsets=(p_v, p_v_24), block_shape=(64, 256), order=(1, 0))
    p_u = tl.make_block_ptr(base=u_12, shape=(p_v_25, c512_i64), strides=(c2048_i64, c1_i64), offsets=(p_v, p_v_24), block_shape=(64, 256), order=(1, 0))
    p_o = tl.make_block_ptr(base=o_13, shape=(p_v_25, c512_i64), strides=(c2048_i64, c1_i64), offsets=(p_v, p_v_24), block_shape=(64, 256), order=(1, 0))
    b_v = tl.load(p_v_26, boundary_check=(0, 1), padding_option='zero')
    b_u = tl.load(p_u, boundary_check=(0, 1), padding_option='zero')
    b_o = b_Aqk.to(tl.float16)
    b_o_27 = tl.dot(b_o, b_v, acc=b_Aqb_result0, input_precision="ieee", out_dtype=tl.float32)
    b_o_28 = b_Aqb_23.to(tl.float16)
    b_o_29 = tl.dot(b_o_28, b_u, acc=b_o_27, input_precision="ieee", out_dtype=tl.float32)
    b_o_30 = tl.broadcast_to(scale, (64, 256))
    b_o_31 = b_o_29 * b_o_30
    v6 = b_o_31.to(tl.float16)
    tl.store(p_o, v6, boundary_check=(0, 1))
    return
