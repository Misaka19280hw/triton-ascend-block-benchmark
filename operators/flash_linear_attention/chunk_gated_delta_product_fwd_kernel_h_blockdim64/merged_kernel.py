"""Reconstructed from merged.ttir for fl042.

Specialized to spec.json and physical grid (1, 28, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 2481d3a378a6088e6e2d4f7978b2d1694dfa7a1ae195188d44b8578bbc9fe29f
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_product_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    T,
    num_householder: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    c63_i32 = tl.full((), 63, tl.int32)
    c1024_i64 = tl.full((), 1024, tl.int64)
    h_0 = tl.full((), 16384, tl.int32)
    cst = tl.full((64,), 0.000000e+00, tl.float32)
    c4_i64 = tl.full((), 4, tl.int64)
    cst_1 = tl.full((64, 256), 0.000000e+00, tl.float32)
    c1_i64 = tl.full((), 1, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    c64_i64 = tl.full((), 64, tl.int64)
    c0_i32 = tl.full((), 0, tl.int32)
    stride_h = tl.full((), 65536, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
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
    NT = T + c63_i32
    NT_2 = NT // c64_i32
    boh = v2 * NT_2
    h_3 = boh * c4_i32
    h_4 = h_3 + v3
    h_5 = h_4 * h_0
    h_6 = (h + h_5)
    v_7 = v4 * c4_i32
    v_8 = v_7 + v3
    v_9 = v_8 * c256_i32
    v_10 = (v + v_9)
    k_11 = v_8 * c64_i32
    k_12 = (k + k_11)
    w_13 = (w + k_11)
    v_new_14 = (v_new + v_9)
    p_h1 = v0 * c64_i32
    p_v = T.to(tl.int64)
    m_t = tl.arange(0, 64)
    m_t_15 = tl.broadcast_to(T, (64,))
    b_g_last = (g + v_7)
    p_g = (b_g_last + v3)
    b_h1_16 = cst_1
    for i_t in tl.range(c0_i32, NT_2, c1_i32):
        p_h1_17 = i_t * stride_h
        p_h1_18 = (h_6 + p_h1_17)
        p_h1_19 = tl.make_block_ptr(base=p_h1_18, shape=(c64_i64, c256_i64), strides=(c256_i64, c1_i64), offsets=(c0_i32, p_h1), block_shape=(64, 256), order=(1, 0))
        v5 = b_h1_16.to(tl.float16)
        tl.store(p_h1_19, v5, boundary_check=(0, 1))
        p_v_20 = i_t * c64_i32
        p_v_21 = tl.make_block_ptr(base=v_10, shape=(p_v, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_v_20, p_h1), block_shape=(64, 256), order=(1, 0))
        p_w = tl.make_block_ptr(base=w_13, shape=(p_v, c64_i64), strides=(c256_i64, c1_i64), offsets=(p_v_20, c0_i32), block_shape=(64, 64), order=(1, 0))
        b_w = tl.load(p_w, boundary_check=(0, 1), padding_option='zero')
        b_v_new = tl.dot(b_w, v5, acc=cst_1, input_precision="ieee", out_dtype=tl.float32)
        b_v_new_22 = cst_1 - b_v_new
        b_v_new_23 = tl.load(p_v_21, boundary_check=(0, 1), padding_option='zero')
        b_v_new_24 = b_v_new_23.to(tl.float32)
        b_v_new_25 = b_v_new_22 + b_v_new_24
        p_v_new = tl.make_block_ptr(base=v_new_14, shape=(p_v, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_v_20, p_h1), block_shape=(64, 256), order=(1, 0))
        v6 = b_v_new_25.to(tl.float16)
        tl.store(p_v_new, v6, boundary_check=(0, 1))
        m_t_26 = tl.broadcast_to(p_v_20, (64,))
        m_t_27 = m_t_26 + m_t
        m_t_28 = m_t_27 < m_t_15
        last_idx = i_t + c1_i32
        last_idx_29 = last_idx * c64_i32
        last_idx_30 = tl.minimum(last_idx_29, T)
        last_idx_31 = last_idx_30 - c1_i32
        b_g_last_32 = last_idx_31 * c4_i32
        b_g_last_33 = (b_g_last + b_g_last_32)
        b_g_last_34 = (b_g_last_33 + v3)
        b_g_last_35 = tl.load(b_g_last_34)
        p_g_36 = tl.make_block_ptr(base=p_g, shape=(p_v,), strides=(c4_i64,), offsets=(p_v_20,), block_shape=(64,), order=(0,))
        b_g = tl.load(p_g_36, boundary_check=(0,), padding_option='zero')
        b_v_new_37 = tl.broadcast_to(b_g_last_35, (64,))
        b_v_new_38 = b_v_new_37 - b_g
        b_v_new_39 = tl.exp2(b_v_new_38)
        b_v_new_40 = tl.where(m_t_28, b_v_new_39, cst)
        b_v_new_41 = tl.expand_dims(b_v_new_40, 1)
        b_v_new_42 = tl.broadcast_to(b_v_new_41, (64, 256))
        b_v_new_43 = b_v_new_25 * b_v_new_42
        b_g_last_44 = tl.exp2(b_g_last_35)
        b_h1_45 = tl.broadcast_to(b_g_last_44, (64, 256))
        b_h1_46 = b_h1_16 * b_h1_45
        b_v_new_47 = b_v_new_43.to(tl.float16)
        p_k = tl.make_block_ptr(base=k_12, shape=(c64_i64, p_v), strides=(c1_i64, c256_i64), offsets=(c0_i32, p_v_20), block_shape=(64, 64), order=(0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option='zero')
        b_h1_48 = tl.dot(b_k, b_v_new_47, acc=b_h1_46, input_precision="ieee", out_dtype=tl.float32)
        b_h1_16 = b_h1_48
    b_h1 = b_h1_16
    return
