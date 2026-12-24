"""Reconstructed from merged.ttir for gc067.

Specialized to spec.json and physical grid (1, 1, 32).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 a848299ec2dc339760b90b9b8fb2bb4bc960fe4737a5542cb4ffca0f33ca4bd3
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_bwd_kernel_dh_split(
    q,
    g,
    gk,
    gv,
    do,
    dht,
    dhs,
    dhr,
    dh0,
    cu_seqlens,
    split_indices,
    scale,
    T,
    S: tl.constexpr,
    HQ: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NG: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_GV: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    STORE_INITIAL_STATE_GRADIENT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    c63_i32 = tl.full((), 63, tl.int32)
    NS = tl.full((), 255, tl.int32)
    c16384_i32 = tl.full((), 16384, tl.int32)
    cst = tl.full((128, 128), 0.000000e+00, tl.float32)
    cst_0 = tl.full((64,), 0.000000e+00, tl.float32)
    cst_1 = tl.full((64,), 8, tl.int32)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c256_i32 = tl.full((), 256, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c128_i64 = tl.full((), 128, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 2, tl.int32)
    v0 = mergedx * factorx
    mergedy = tl.program_id(1)
    factory = tl.full((), 2, tl.int32)
    v1 = mergedy * factory
    v2 = tl.program_id(2)
    v3 = v2 // c8_i32
    v4 = v2 % c8_i32
    NS_2 = T + NS
    NS_3 = NS_2 // c256_i32
    v5 = v3 // NS_3
    v6 = v3 % NS_3
    v7 = v5 * T
    v8 = NS_3 - c1_i32
    v9 = v6 == v8
    if v9:
        p_dhr = v2 * c16384_i32
        p_dhr_12 = (dhr + p_dhr)
        p_dhr_13 = v0 * c64_i32
        p_dhr_14 = v1 * c64_i32
        p_dhr_15 = tl.make_block_ptr(base=p_dhr_12, shape=(c128_i64, c128_i64), strides=(c128_i64, c1_i64), offsets=(p_dhr_13, p_dhr_14), block_shape=(128, 128), order=(1, 0))
        tl.store(p_dhr_15, cst, boundary_check=(0, 1))
    v10 = v6 * c256_i32
    v11 = v10 + c256_i32
    v12 = tl.minimum(v11, T)
    v13 = v12 + c63_i32
    v14 = v13 // c64_i32
    v15 = v14 - c1_i32
    v16 = v10 + c63_i32
    v17 = v16 // c64_i32
    v18 = v17 - c1_i32
    p_q = v7 * c8_i32
    p_q_4 = p_q + v4
    p_q_5 = p_q_4 * c128_i32
    p_q_6 = (q + p_q_5)
    p_q_7 = v0 * c64_i32
    p_q_8 = T.to(tl.int64)
    p_do = (do + p_q_5)
    p_do_9 = v1 * c64_i32
    b_q = tl.broadcast_to(scale, (128, 64))
    p_g = tl.arange(0, 64)
    p_g_10 = tl.broadcast_to(g, (64,))
    p_g_11 = tl.broadcast_to(v4, (64,))
    b_g = tl.broadcast_to(T, (64,))
    b_dh_12 = cst
    for arg7 in tl.range(v18, v15, c1_i32):
        p_q_13 = v15 - arg7
        i_t = p_q_13 + v18
        p_q_14 = i_t * c64_i32
        p_q_15 = tl.make_block_ptr(base=p_q_6, shape=(c128_i64, p_q_8), strides=(c1_i64, c1024_i64), offsets=(p_q_7, p_q_14), block_shape=(128, 64), order=(0, 1))
        p_do_16 = tl.make_block_ptr(base=p_do, shape=(p_q_8, c128_i64), strides=(c1024_i64, c1_i64), offsets=(p_q_14, p_do_9), block_shape=(64, 128), order=(1, 0))
        b_q_17 = tl.load(p_q_15, boundary_check=(0, 1), padding_option='zero')
        b_q_18 = b_q_17.to(tl.float32)
        b_q_19 = b_q_18 * b_q
        b_q_20 = b_q_19.to(tl.float16)
        b_do = tl.load(p_do_16, boundary_check=(0, 1), padding_option='zero')
        last_idx = p_q_14 + c64_i32
        last_idx_21 = tl.minimum(last_idx, T)
        last_idx_22 = last_idx_21 - c1_i32
        p_g_23 = v7 + p_q_14
        p_g_24 = tl.broadcast_to(p_g_23, (64,))
        p_g_25 = p_g_24 + p_g
        p_g_26 = p_g_25 * cst_1
        p_g_27 = (p_g_10 + p_g_26)
        p_g_28 = (p_g_27 + p_g_11)
        b_g_last = v7 + last_idx_22
        b_g_last_29 = b_g_last * c8_i32
        b_g_last_30 = (g + b_g_last_29)
        b_g_last_31 = (b_g_last_30 + v4)
        b_g_last_32 = tl.load(b_g_last_31)
        b_g_33 = tl.broadcast_to(p_q_14, (64,))
        b_g_34 = b_g_33 + p_g
        b_g_35 = b_g_34 < b_g
        b_g_36 = tl.load(p_g_28, mask=b_g_35, other=cst_0)
        b_q_37 = tl.exp(b_g_36)
        b_q_38 = tl.expand_dims(b_q_37, 0)
        b_q_39 = b_q_20.to(tl.float32)
        b_q_40 = tl.broadcast_to(b_q_38, (128, 64))
        b_q_41 = b_q_39 * b_q_40
        b_q_42 = b_q_41.to(tl.float16)
        b_dh_43 = tl.exp(b_g_last_32)
        b_dh_44 = tl.broadcast_to(b_dh_43, (128, 128))
        b_dh_45 = b_dh_12 * b_dh_44
        b_dh_46 = tl.dot(b_q_42, b_do, acc=b_dh_45, input_precision="ieee", out_dtype=tl.float32)
        b_dh_12 = b_dh_46
    b_dh = b_dh_12
    v19 = NS_3 > c1_i32
    if v19:
        p_dhs = v2 * c16384_i32
        p_dhs_12 = (dhs + p_dhs)
        p_dhs_13 = v0 * c64_i32
        p_dhs_14 = v1 * c64_i32
        p_dhs_15 = tl.make_block_ptr(base=p_dhs_12, shape=(c128_i64, c128_i64), strides=(c128_i64, c1_i64), offsets=(p_dhs_13, p_dhs_14), block_shape=(128, 128), order=(1, 0))
        tl.store(p_dhs_15, b_dh, boundary_check=(0, 1))
    return
