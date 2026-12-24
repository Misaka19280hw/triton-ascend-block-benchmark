"""Reconstructed from merged.ttir for fl022.

Specialized to spec.json and physical grid (1, 1, 32).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 924b266f069657844b16af4ddd137272cdc5c5ca2db1560a234cba64d9f5ad54
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_bwd_kernel_dh(
    q,
    g,
    g_gamma,
    gk,
    gv,
    do,
    dh,
    dht,
    dh0,
    cu_seqlens,
    split_offsets,
    scale,
    T,
    HQ: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NG: tl.constexpr,
    USE_G: tl.constexpr,
    USE_G_GAMMA: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_GV: tl.constexpr,
    STORE_INITIAL_STATE_GRADIENT: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    STATE_V_FIRST: tl.constexpr,
):
    c63_i32 = tl.full((), 63, tl.int32)
    c16384_i64 = tl.full((), 16384, tl.int64)
    c_neg1_i32 = tl.full((), -1, tl.int32)
    cst = tl.full((128, 128), 0.000000e+00, tl.float32)
    cst_0 = tl.full((64,), 0.000000e+00, tl.float32)
    cst_1 = tl.full((64,), 4, tl.int32)
    c512_i64 = tl.full((), 512, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c32_i32 = tl.full((), 32, tl.int32)
    c128_i64 = tl.full((), 128, tl.int64)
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
    NT = T + c63_i32
    NT_2 = NT // c64_i32
    boh = v3 * NT_2
    v6 = NT_2 - c1_i32
    p_dh = v0 * c32_i32
    p_dh_3 = v1 * c32_i32
    p_q = v5 * c4_i32
    p_q_4 = p_q + v4
    p_q_5 = p_q_4 * c128_i32
    p_q_6 = (q + p_q_5)
    p_q_7 = T.to(tl.int64)
    p_do = (do + p_q_5)
    b_q = tl.broadcast_to(scale, (128, 64))
    p_g = tl.arange(0, 64)
    p_g_8 = tl.broadcast_to(g, (64,))
    p_g_9 = tl.broadcast_to(v4, (64,))
    b_g = tl.broadcast_to(T, (64,))
    b_dh_10 = cst
    for arg6 in tl.range(c_neg1_i32, v6, c1_i32):
        i_s = v6 - arg6
        i_t = i_s + c_neg1_i32
        o_dh = boh + i_t
        o_dh_11 = o_dh * c4_i32
        o_dh_12 = o_dh_11 + v4
        o_dh_13 = o_dh_12.to(tl.int64)
        o_dh_14 = o_dh_13 * c16384_i64
        p_dh_15 = (dh + o_dh_14)
        p_dh_16 = tl.make_block_ptr(base=p_dh_15, shape=(c128_i64, c128_i64), strides=(c128_i64, c1_i64), offsets=(p_dh, p_dh_3), block_shape=(128, 128), order=(1, 0))
        tl.store(p_dh_16, b_dh_10, boundary_check=(0, 1))
        last_idx = i_t * c64_i32
        last_idx_17 = last_idx + c64_i32
        last_idx_18 = tl.minimum(last_idx_17, T)
        last_idx_19 = last_idx_18 - c1_i32
        p_q_20 = tl.make_block_ptr(base=p_q_6, shape=(c128_i64, p_q_7), strides=(c1_i64, c512_i64), offsets=(p_dh, last_idx), block_shape=(128, 64), order=(0, 1))
        p_do_21 = tl.make_block_ptr(base=p_do, shape=(p_q_7, c128_i64), strides=(c512_i64, c1_i64), offsets=(last_idx, p_dh_3), block_shape=(64, 128), order=(1, 0))
        b_q_22 = tl.load(p_q_20, boundary_check=(0, 1), padding_option='zero')
        b_q_23 = b_q_22.to(tl.float32)
        b_q_24 = b_q_23 * b_q
        b_q_25 = b_q_24.to(tl.float16)
        b_do = tl.load(p_do_21, boundary_check=(0, 1), padding_option='zero')
        p_g_26 = v5 + last_idx
        p_g_27 = tl.broadcast_to(p_g_26, (64,))
        p_g_28 = p_g_27 + p_g
        p_g_29 = p_g_28 * cst_1
        p_g_30 = (p_g_8 + p_g_29)
        p_g_31 = (p_g_30 + p_g_9)
        b_g_last = v5 + last_idx_19
        b_g_last_32 = b_g_last * c4_i32
        b_g_last_33 = (g + b_g_last_32)
        b_g_last_34 = (b_g_last_33 + v4)
        b_g_last_35 = tl.load(b_g_last_34)
        b_g_36 = tl.broadcast_to(last_idx, (64,))
        b_g_37 = b_g_36 + p_g
        b_g_38 = b_g_37 < b_g
        b_g_39 = tl.load(p_g_31, mask=b_g_38, other=cst_0)
        b_q_40 = tl.exp2(b_g_39)
        b_q_41 = tl.expand_dims(b_q_40, 0)
        b_q_42 = b_q_25.to(tl.float32)
        b_q_43 = tl.broadcast_to(b_q_41, (128, 64))
        b_q_44 = b_q_42 * b_q_43
        b_q_45 = b_q_44.to(tl.float16)
        b_dh_46 = tl.exp2(b_g_last_35)
        b_dh_47 = tl.broadcast_to(b_dh_46, (128, 128))
        b_dh_48 = b_dh_10 * b_dh_47
        b_dh_49 = tl.dot(b_q_45, b_do, acc=b_dh_48, input_precision="ieee", out_dtype=tl.float32)
        b_dh_10 = b_dh_49
    b_dh = b_dh_10
    return
