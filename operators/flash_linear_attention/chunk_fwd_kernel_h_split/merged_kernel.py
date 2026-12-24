"""Reconstructed from merged.ttir for fl024.

Specialized to spec.json and physical grid (1, 1, 32).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 fef4f90aa9adfe629dcd534b2b4f0f877bd15ef69844132a2cbe41d058689423
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_fwd_kernel_h_split(
    k,
    v,
    g,
    gk,
    gv,
    hs,
    hr,
    h0,
    ht,
    cu_seqlens,
    split_indices,
    T,
    S: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_GV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    c63_i32 = tl.full((), 63, tl.int32)
    NS = tl.full((), 255, tl.int32)
    c16384_i32 = tl.full((), 16384, tl.int32)
    cst = tl.full((128, 128), 0.000000e+00, tl.float32)
    cst_0 = tl.full((64,), 0.000000e+00, tl.float32)
    cst_1 = tl.full((64,), 4, tl.int32)
    c512_i64 = tl.full((), 512, tl.int64)
    c1_i32 = tl.full((), 1, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c128_i64 = tl.full((), 128, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 2, tl.int32)
    v0 = mergedx * factorx
    mergedy = tl.program_id(1)
    factory = tl.full((), 2, tl.int32)
    v1 = mergedy * factory
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    NS_2 = T + NS
    NS_3 = NS_2 // c256_i32
    v5 = v3 // NS_3
    v6 = v3 % NS_3
    v7 = v5 * T
    v8 = v6 == c0_i32
    if v8:
        p_hr = v2 * c16384_i32
        p_hr_12 = (hr + p_hr)
        p_hr_13 = v0 * c64_i32
        p_hr_14 = v1 * c64_i32
        p_hr_15 = tl.make_block_ptr(base=p_hr_12, shape=(c128_i64, c128_i64), strides=(c128_i64, c1_i64), offsets=(p_hr_13, p_hr_14), block_shape=(128, 128), order=(1, 0))
        tl.store(p_hr_15, cst, boundary_check=(0, 1))
    v9 = v6 * c256_i32
    v10 = v9 + c63_i32
    v11 = v10 // c64_i32
    v12 = v9 + c256_i32
    v13 = tl.minimum(v12, T)
    v14 = v13 + c63_i32
    v15 = v14 // c64_i32
    p_k = v7 * c4_i32
    p_k_4 = p_k + v4
    p_k_5 = p_k_4 * c128_i32
    p_k_6 = (k + p_k_5)
    p_k_7 = v0 * c64_i32
    p_k_8 = T.to(tl.int64)
    p_v = (v + p_k_5)
    p_v_9 = v1 * c64_i32
    b_g_last = (g + p_k)
    p_g = tl.arange(0, 64)
    p_g_10 = tl.broadcast_to(b_g_last, (64,))
    p_g_11 = tl.broadcast_to(v4, (64,))
    b_g = tl.broadcast_to(T, (64,))
    b_h_12 = cst
    for i_t in tl.range(v11, v15, c1_i32):
        p_k_13 = i_t * c64_i32
        p_k_14 = tl.make_block_ptr(base=p_k_6, shape=(c128_i64, p_k_8), strides=(c1_i64, c512_i64), offsets=(p_k_7, p_k_13), block_shape=(128, 64), order=(0, 1))
        p_v_15 = tl.make_block_ptr(base=p_v, shape=(p_k_8, c128_i64), strides=(c512_i64, c1_i64), offsets=(p_k_13, p_v_9), block_shape=(64, 128), order=(1, 0))
        b_k = tl.load(p_k_14, boundary_check=(0, 1), padding_option='zero')
        b_v = tl.load(p_v_15, boundary_check=(0, 1), padding_option='zero')
        last_idx = p_k_13 + c64_i32
        last_idx_16 = tl.minimum(last_idx, T)
        last_idx_17 = last_idx_16 - c1_i32
        b_g_last_18 = last_idx_17 * c4_i32
        b_g_last_19 = (b_g_last + b_g_last_18)
        b_g_last_20 = (b_g_last_19 + v4)
        b_g_last_21 = tl.load(b_g_last_20)
        p_g_22 = tl.broadcast_to(p_k_13, (64,))
        p_g_23 = p_g_22 + p_g
        p_g_24 = p_g_23 * cst_1
        p_g_25 = (p_g_10 + p_g_24)
        p_g_26 = (p_g_25 + p_g_11)
        b_h_27 = tl.exp(b_g_last_21)
        b_h_28 = tl.broadcast_to(b_h_27, (128, 128))
        b_h_29 = b_h_12 * b_h_28
        b_g_30 = p_g_23 < b_g
        b_g_31 = tl.load(p_g_26, mask=b_g_30, other=cst_0)
        b_v_32 = tl.broadcast_to(b_g_last_21, (64,))
        b_v_33 = b_v_32 - b_g_31
        b_v_34 = tl.exp(b_v_33)
        b_v_35 = tl.expand_dims(b_v_34, 1)
        b_v_36 = b_v.to(tl.float32)
        b_v_37 = tl.broadcast_to(b_v_35, (64, 128))
        b_v_38 = b_v_36 * b_v_37
        b_v_39 = b_v_38.to(tl.float16)
        b_h_40 = tl.dot(b_k, b_v_39, acc=b_h_29, input_precision="ieee", out_dtype=tl.float32)
        b_h_12 = b_h_40
    b_h = b_h_12
    v16 = NS_3 > c1_i32
    if v16:
        p_hs = v2 * c16384_i32
        p_hs_12 = (hs + p_hs)
        p_hs_13 = v0 * c64_i32
        p_hs_14 = v1 * c64_i32
        p_hs_15 = tl.make_block_ptr(base=p_hs_12, shape=(c128_i64, c128_i64), strides=(c128_i64, c1_i64), offsets=(p_hs_13, p_hs_14), block_shape=(128, 128), order=(1, 0))
        tl.store(p_hs_15, b_h, boundary_check=(0, 1))
    return
