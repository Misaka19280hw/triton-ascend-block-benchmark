"""Reconstructed from merged.ttir for fl142.

Specialized to spec.json and physical grid (2, 1, 32).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 b779d5cd5017f7e0bee1ead651db5640ec3bb13095cb3dbc951fc0ff1c610661
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_rwkv6_bwd_kernel_dh(
    q,
    gi,
    ge,
    do,
    dh,
    dht,
    dh0,
    cu_seqlens,
    chunk_offsets,
    scale,
    T,
    HQ: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NG: tl.constexpr,
    STORE_INITIAL_STATE_GRADIENT: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    NT = tl.full((), 63, tl.int32)
    c512_i32 = tl.full((), 512, tl.int32)
    c16384_i32 = tl.full((), 16384, tl.int32)
    c_neg1_i32 = tl.full((), -1, tl.int32)
    cst = tl.full((64, 128), 0.000000e+00, tl.float32)
    cst_0 = tl.full((64,), 0.000000e+00, tl.float32)
    cst_1 = tl.full((64,), 128, tl.int32)
    c512_i64 = tl.full((), 512, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c128_i64 = tl.full((), 128, tl.int64)
    c32_i32 = tl.full((), 32, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 2, tl.int32)
    v0 = mergedx * factorx
    mergedy = tl.program_id(1)
    factory = tl.full((), 4, tl.int32)
    v1 = mergedy * factory
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    v5 = v3 * T
    NT_2 = T + NT
    NT_3 = NT_2 // c64_i32
    boh = v3 * NT_3
    v6 = NT_3 - c1_i32
    p_dh = v0 * c32_i32
    p_dh_4 = v1 * c32_i32
    p_q = v5 * c4_i32
    p_q_5 = p_q + v4
    p_q_6 = p_q_5 * c128_i32
    p_q_7 = (q + p_q_6)
    p_q_8 = T.to(tl.int64)
    p_do = (do + p_q_6)
    p_gk = (ge + p_q_6)
    p_gk_last = v4 * c128_i32
    p_gk_last_9 = tl.arange(0, 64)
    b_q = tl.broadcast_to(scale, (64, 64))
    b_gk_last = tl.broadcast_to(p_dh, (64,))
    b_gk_last_10 = b_gk_last + p_gk_last_9
    b_gk_last_11 = b_gk_last_10 < cst_1
    b_dh_12 = cst
    for arg7 in tl.range(c_neg1_i32, v6, c1_i32):
        v7 = v6 - arg7
        i_t = v7 + c_neg1_i32
        p_dh_13 = boh + i_t
        p_dh_14 = p_dh_13 * c4_i32
        p_dh_15 = p_dh_14 + v4
        p_dh_16 = p_dh_15 * c16384_i32
        p_dh_17 = (dh + p_dh_16)
        p_dh_18 = tl.make_block_ptr(base=p_dh_17, shape=(c128_i64, c128_i64), strides=(c128_i64, c1_i64), offsets=(p_dh, p_dh_4), block_shape=(64, 128), order=(1, 0))
        tl.store(p_dh_18, b_dh_12, boundary_check=(0, 1))
        last_idx = i_t * c64_i32
        last_idx_19 = last_idx + c64_i32
        last_idx_20 = tl.minimum(last_idx_19, T)
        last_idx_21 = last_idx_20 - c1_i32
        p_q_22 = tl.make_block_ptr(base=p_q_7, shape=(c128_i64, p_q_8), strides=(c1_i64, c512_i64), offsets=(p_dh, last_idx), block_shape=(64, 64), order=(0, 1))
        p_do_23 = tl.make_block_ptr(base=p_do, shape=(p_q_8, c128_i64), strides=(c512_i64, c1_i64), offsets=(last_idx, p_dh_4), block_shape=(64, 128), order=(1, 0))
        b_q_24 = tl.load(p_q_22, boundary_check=(0, 1), padding_option='zero')
        b_do = tl.load(p_do_23, boundary_check=(0, 1), padding_option='zero')
        p_gk_25 = tl.make_block_ptr(base=p_gk, shape=(c128_i64, p_q_8), strides=(c1_i64, c512_i64), offsets=(p_dh, last_idx), block_shape=(64, 64), order=(0, 1))
        p_gk_last_26 = v5 + last_idx_21
        p_gk_last_27 = p_gk_last_26 * c512_i32
        p_gk_last_28 = (gi + p_gk_last_27)
        p_gk_last_29 = (p_gk_last_28 + p_gk_last)
        p_gk_last_30 = (p_gk_last_29 + p_dh)
        p_gk_last_31 = tl.broadcast_to(p_gk_last_30, (64,))
        p_gk_last_32 = (p_gk_last_31 + p_gk_last_9)
        b_gk = tl.load(p_gk_25, boundary_check=(0, 1), padding_option='zero')
        b_q_33 = tl.exp2(b_gk)
        b_q_34 = b_q_24.to(tl.float32)
        b_q_35 = b_q_34 * b_q_33
        b_q_36 = b_q_35 * b_q
        b_q_37 = b_q_36.to(tl.float16)
        b_gk_last_38 = tl.load(p_gk_last_32, mask=b_gk_last_11, other=cst_0)
        b_dh_39 = tl.exp2(b_gk_last_38)
        b_dh_40 = tl.expand_dims(b_dh_39, 1)
        b_dh_41 = tl.broadcast_to(b_dh_40, (64, 128))
        b_dh_42 = b_dh_12 * b_dh_41
        b_dh_43 = tl.dot(b_q_37, b_do, acc=b_dh_42, input_precision="ieee", out_dtype=tl.float32)
        b_dh_12 = b_dh_43
    b_dh = b_dh_12
    return
