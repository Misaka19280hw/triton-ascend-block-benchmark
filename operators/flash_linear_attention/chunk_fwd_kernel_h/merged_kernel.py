"""Reconstructed from merged.ttir for fl021.

Specialized to spec.json and physical grid (1, 1, 32).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 ee6a6cbced812b4a128e2939cbf46668e884c6410d5fdbc27a08c1ac2bacce81
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_fwd_kernel_h(
    k,
    v,
    h,
    g,
    g_gamma,
    gk,
    gv,
    h0,
    ht,
    cu_seqlens,
    split_offsets,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_GV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
):
    c63_i32 = tl.full((), 63, tl.int32)
    c16384_i64 = tl.full((), 16384, tl.int64)
    c0_i32 = tl.full((), 0, tl.int32)
    cst = tl.full((128, 128), 0.000000e+00, tl.float32)
    cst_0 = tl.full((64,), 0.000000e+00, tl.float32)
    cst_1 = tl.full((64,), 4, tl.int32)
    c512_i64 = tl.full((), 512, tl.int64)
    c1_i64 = tl.full((), 1, tl.int64)
    c128_i64 = tl.full((), 128, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c32_i32 = tl.full((), 32, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 4, tl.int32)
    v0 = mergedx * factorx
    mergedy = tl.program_id(1)
    factory = tl.full((), 4, tl.int32)
    v1 = mergedy * factory
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    v5 = v3 * T
    v6 = T + c63_i32
    v7 = v6 // c64_i32
    boh = v3 * v7
    p_k = v5 * c4_i32
    p_k_2 = p_k + v4
    p_k_3 = p_k_2 * c128_i32
    p_k_4 = (k + p_k_3)
    p_k_5 = v0 * c32_i32
    p_k_6 = T.to(tl.int64)
    p_v = (v + p_k_3)
    p_v_7 = v1 * c32_i32
    b_g_last = (g + p_k)
    p_g = tl.arange(0, 64)
    p_g_8 = tl.broadcast_to(b_g_last, (64,))
    p_g_9 = tl.broadcast_to(v4, (64,))
    b_g = tl.broadcast_to(T, (64,))
    b_h_10 = cst
    for i_t in tl.range(c0_i32, v7, c1_i32):
        p_k_11 = i_t * c64_i32
        p_k_12 = tl.make_block_ptr(base=p_k_4, shape=(c128_i64, p_k_6), strides=(c1_i64, c512_i64), offsets=(p_k_5, p_k_11), block_shape=(128, 64), order=(0, 1))
        p_v_13 = tl.make_block_ptr(base=p_v, shape=(p_k_6, c128_i64), strides=(c512_i64, c1_i64), offsets=(p_k_11, p_v_7), block_shape=(64, 128), order=(1, 0))
        o_h = boh + i_t
        o_h_14 = o_h * c4_i32
        o_h_15 = o_h_14 + v4
        o_h_16 = o_h_15.to(tl.int64)
        o_h_17 = o_h_16 * c16384_i64
        p_h = (h + o_h_17)
        p_h_18 = tl.make_block_ptr(base=p_h, shape=(c128_i64, c128_i64), strides=(c128_i64, c1_i64), offsets=(p_k_5, p_v_7), block_shape=(128, 128), order=(1, 0))
        v8 = b_h_10.to(tl.float16)
        tl.store(p_h_18, v8, boundary_check=(0, 1))
        b_k = tl.load(p_k_12, boundary_check=(0, 1), padding_option='zero')
        b_v = tl.load(p_v_13, boundary_check=(0, 1), padding_option='zero')
        last_idx = i_t + c1_i32
        last_idx_19 = last_idx * c64_i32
        last_idx_20 = tl.minimum(last_idx_19, T)
        last_idx_21 = last_idx_20 - c1_i32
        b_g_last_22 = last_idx_21 * c4_i32
        b_g_last_23 = (b_g_last + b_g_last_22)
        b_g_last_24 = (b_g_last_23 + v4)
        b_g_last_25 = tl.load(b_g_last_24)
        p_g_26 = tl.broadcast_to(p_k_11, (64,))
        p_g_27 = p_g_26 + p_g
        p_g_28 = p_g_27 * cst_1
        p_g_29 = (p_g_8 + p_g_28)
        p_g_30 = (p_g_29 + p_g_9)
        b_g_31 = p_g_27 < b_g
        b_g_32 = tl.load(p_g_30, mask=b_g_31, other=cst_0)
        b_h_33 = tl.exp2(b_g_last_25)
        b_h_34 = tl.broadcast_to(b_h_33, (128, 128))
        b_h_35 = b_h_10 * b_h_34
        b_v_36 = tl.broadcast_to(b_g_last_25, (64,))
        b_v_37 = b_v_36 - b_g_32
        b_v_38 = tl.exp2(b_v_37)
        b_v_39 = tl.expand_dims(b_v_38, 1)
        b_v_40 = b_v.to(tl.float32)
        b_v_41 = tl.broadcast_to(b_v_39, (64, 128))
        b_v_42 = b_v_40 * b_v_41
        b_v_43 = b_v_42.to(tl.float16)
        b_h_44 = tl.dot(b_k, b_v_43, acc=b_h_35, input_precision="ieee", out_dtype=tl.float32)
        b_h_10 = b_h_44
    b_h = b_h_10
    return
