"""Reconstructed from merged.ttir for fl019.

Specialized to spec.json and physical grid (1, 28, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 d192240d764b5e8cefef4f1d40ff330611d919014b685804b8b9639cd649a359
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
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
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    NT = tl.full((), 63, tl.int32)
    c65536_i64 = tl.full((), 65536, tl.int64)
    h_0 = tl.full((), 16384, tl.int64)
    cst = tl.full((64,), 0.000000e+00, tl.float32)
    c1024_i64 = tl.full((), 1024, tl.int64)
    cst_1 = tl.full((64, 256), 0.000000e+00, tl.float32)
    c1_i64 = tl.full((), 1, tl.int64)
    c32_i32 = tl.full((), 32, tl.int32)
    c4_i64 = tl.full((), 4, tl.int64)
    c0_i32 = tl.full((), 0, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c256_i64 = tl.full((), 256, tl.int64)
    c64_i64 = tl.full((), 64, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 8, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = v1 // c4_i32
    v3 = v1 % c4_i32
    v4 = v2 * T
    NT_2 = T + NT
    NT_3 = NT_2 // c64_i32
    boh = v2 * NT_3
    h_4 = boh * c4_i32
    h_5 = h_4 + v3
    h_6 = h_5.to(tl.int64)
    h_7 = h_6 * h_0
    v_8 = v4 * c4_i32
    v_9 = v_8 + v3
    v_10 = v_9.to(tl.int64)
    v_11 = v_10 * c256_i64
    v_12 = (v + v_11)
    k_13 = v_10 * c64_i64
    k_14 = (k + k_13)
    w_15 = (w + k_13)
    v_new_16 = (v_new + v_11)
    p_h1 = v0 * c32_i32
    p_w = T.to(tl.int64)
    m_t = tl.arange(0, 64)
    m_t_17 = tl.broadcast_to(T, (64,))
    p_g = (g + v_10)
    b_h1_18 = cst_1
    for i_t in tl.range(c0_i32, NT_3, c1_i32):
        i_t_int64 = i_t.to(tl.int64)
        p_h1_19 = i_t_int64 * c65536_i64
        p_h1_20 = h_7 + p_h1_19
        p_h1_21 = (h + p_h1_20)
        p_h1_22 = tl.make_block_ptr(base=p_h1_21, shape=(c64_i64, c256_i64), strides=(c256_i64, c1_i64), offsets=(c0_i32, p_h1), block_shape=(64, 256), order=(1, 0))
        v5 = b_h1_18.to(tl.float16)
        tl.store(p_h1_22, v5, boundary_check=(0, 1))
        p_w_23 = i_t * c64_i32
        p_w_24 = tl.make_block_ptr(base=w_15, shape=(p_w, c64_i64), strides=(c256_i64, c1_i64), offsets=(p_w_23, c0_i32), block_shape=(64, 64), order=(1, 0))
        b_w = tl.load(p_w_24, boundary_check=(0, 1), padding_option='zero')
        b_v = tl.dot(b_w, v5, acc=cst_1, input_precision="ieee", out_dtype=tl.float32)
        p_v = tl.make_block_ptr(base=v_12, shape=(p_w, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_w_23, p_h1), block_shape=(64, 256), order=(1, 0))
        b_v_25 = tl.load(p_v, boundary_check=(0, 1), padding_option='zero')
        b_v_26 = b_v_25.to(tl.float32)
        b_v_27 = b_v_26 - b_v
        p_v_28 = tl.make_block_ptr(base=v_new_16, shape=(p_w, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_w_23, p_h1), block_shape=(64, 256), order=(1, 0))
        v6 = b_v_27.to(tl.float16)
        tl.store(p_v_28, v6, boundary_check=(0, 1))
        last_idx = i_t + c1_i32
        last_idx_29 = last_idx * c64_i32
        last_idx_30 = tl.minimum(last_idx_29, T)
        last_idx_31 = last_idx_30 - c1_i32
        m_t_32 = tl.broadcast_to(p_w_23, (64,))
        m_t_33 = m_t_32 + m_t
        m_t_34 = m_t_33 < m_t_17
        b_g_last = last_idx_31 * c4_i32
        b_g_last_35 = v_8 + b_g_last
        b_g_last_36 = b_g_last_35 + v3
        b_g_last_37 = b_g_last_36.to(tl.int64)
        b_g_last_38 = (g + b_g_last_37)
        b_g_last_39 = tl.load(b_g_last_38)
        p_g_40 = tl.make_block_ptr(base=p_g, shape=(p_w,), strides=(c4_i64,), offsets=(p_w_23,), block_shape=(64,), order=(0,))
        b_g = tl.load(p_g_40, boundary_check=(0,), padding_option='zero')
        b_v_41 = tl.broadcast_to(b_g_last_39, (64,))
        b_v_42 = b_v_41 - b_g
        b_v_43 = tl.exp2(b_v_42)
        b_v_44 = tl.where(m_t_34, b_v_43, cst)
        b_v_45 = tl.expand_dims(b_v_44, 1)
        b_v_46 = tl.broadcast_to(b_v_45, (64, 256))
        b_v_47 = b_v_27 * b_v_46
        b_g_last_48 = tl.exp2(b_g_last_39)
        b_h1_49 = tl.broadcast_to(b_g_last_48, (64, 256))
        b_h1_50 = b_h1_18 * b_h1_49
        b_v_51 = b_v_47.to(tl.float16)
        p_k = tl.make_block_ptr(base=k_14, shape=(c64_i64, p_w), strides=(c1_i64, c256_i64), offsets=(c0_i32, p_w_23), block_shape=(64, 64), order=(0, 1))
        b_k = tl.load(p_k, boundary_check=(0, 1), padding_option='zero')
        b_h1_52 = tl.dot(b_k, b_v_51, acc=b_h1_50, input_precision="ieee", out_dtype=tl.float32)
        b_h1_18 = b_h1_52
    b_h1 = b_h1_18
    return
