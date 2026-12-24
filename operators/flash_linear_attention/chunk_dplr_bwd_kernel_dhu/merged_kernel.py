"""Reconstructed from merged.ttir for gc084.

Specialized to spec.json and physical grid (1, 1, 16).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 d8245a264ff1e1372cf1e6e5e896426d994042d8341abf412c51c9ac0075de0c
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_dplr_bwd_kernel_dhu(
    qg,
    bg,
    w,
    gk,
    dht,
    dh0,
    do,
    dh,
    dv,
    dv2,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    NT = tl.full((), 15, tl.int32)
    c_neg1_i32 = tl.full((), -1, tl.int32)
    c4096_i32 = tl.full((), 4096, tl.int32)
    cst = tl.full((32,), 0.000000e+00, tl.float32)
    cst_0 = tl.full((32, 128), 0.000000e+00, tl.float32)
    c256_i64 = tl.full((), 256, tl.int64)
    c64_i64 = tl.full((), 64, tl.int64)
    c1_i32 = tl.full((), 1, tl.int32)
    mask_k = tl.full((32,), 32, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c128_i64 = tl.full((), 128, tl.int64)
    c32_i64 = tl.full((), 32, tl.int64)
    c16_i32 = tl.full((), 16, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    c32_i32 = tl.full((), 32, tl.int32)
    c2_i32 = tl.full((), 2, tl.int32)
    v0 = tl.program_id(0)
    mergedy = tl.program_id(1)
    factory = tl.full((), 8, tl.int32)
    v1 = mergedy * factory
    v2 = tl.program_id(2)
    v3 = v2 // c2_i32
    v4 = v2 % c2_i32
    v5 = v3 * T
    NT_1 = T + NT
    NT_2 = NT_1 // c16_i32
    boh = v3 * NT_2
    p_dht = v2 * c4096_i32
    p_dht_3 = (dht + p_dht)
    p_dht_4 = v0 * c32_i32
    p_dht_5 = v1 * c16_i32
    p_dht_6 = tl.make_block_ptr(base=p_dht_3, shape=(c32_i64, c128_i64), strides=(c128_i64, c1_i64), offsets=(p_dht_4, p_dht_5), block_shape=(32, 128), order=(1, 0))
    b_dh = tl.load(p_dht_6, boundary_check=(0, 1), padding_option='zero')
    b_dh_7 = b_dh + cst_0
    mask_k_8 = tl.arange(0, 32)
    mask_k_9 = mask_k_8 < mask_k
    v6 = NT_2 - c1_i32
    p_qg = v5 * c2_i32
    p_qg_10 = p_qg + v4
    p_qg_11 = p_qg_10 * c32_i32
    p_qg_12 = (qg + p_qg_11)
    p_qg_13 = T.to(tl.int64)
    p_bg = (bg + p_qg_11)
    p_w = (w + p_qg_11)
    p_dv = p_qg_10 * c128_i32
    p_dv_14 = (dv + p_dv)
    p_do = (do + p_dv)
    p_dv2 = (dv2 + p_dv)
    b_dh_17 = b_dh_7
    for arg11 in tl.range(c_neg1_i32, v6, c1_i32):
        v7 = v6 - arg11
        i_t = v7 + c_neg1_i32
        p_dh = boh + i_t
        p_dh_18 = p_dh * c2_i32
        p_dh_19 = p_dh_18 + v4
        p_dh_20 = p_dh_19 * c4096_i32
        p_dh_21 = (dh + p_dh_20)
        p_dh_22 = tl.make_block_ptr(base=p_dh_21, shape=(c32_i64, c128_i64), strides=(c128_i64, c1_i64), offsets=(p_dht_4, p_dht_5), block_shape=(32, 128), order=(1, 0))
        v8 = b_dh_17.to(tl.float16)
        tl.store(p_dh_22, v8, boundary_check=(0, 1))
        p_qg_23 = i_t * c16_i32
        p_qg_24 = tl.make_block_ptr(base=p_qg_12, shape=(c32_i64, p_qg_13), strides=(c1_i64, c64_i64), offsets=(p_dht_4, p_qg_23), block_shape=(32, 16), order=(0, 1))
        p_bg_25 = tl.make_block_ptr(base=p_bg, shape=(p_qg_13, c32_i64), strides=(c64_i64, c1_i64), offsets=(p_qg_23, p_dht_4), block_shape=(16, 32), order=(1, 0))
        p_w_26 = tl.make_block_ptr(base=p_w, shape=(c32_i64, p_qg_13), strides=(c1_i64, c64_i64), offsets=(p_dht_4, p_qg_23), block_shape=(32, 16), order=(0, 1))
        p_dv_27 = tl.make_block_ptr(base=p_dv_14, shape=(p_qg_13, c128_i64), strides=(c256_i64, c1_i64), offsets=(p_qg_23, p_dht_5), block_shape=(16, 128), order=(1, 0))
        p_do_28 = tl.make_block_ptr(base=p_do, shape=(p_qg_13, c128_i64), strides=(c256_i64, c1_i64), offsets=(p_qg_23, p_dht_5), block_shape=(16, 128), order=(1, 0))
        p_dv2_29 = tl.make_block_ptr(base=p_dv2, shape=(p_qg_13, c128_i64), strides=(c256_i64, c1_i64), offsets=(p_qg_23, p_dht_5), block_shape=(16, 128), order=(1, 0))
        b_qg = tl.load(p_qg_24, boundary_check=(0, 1), padding_option='zero')
        b_bg = tl.load(p_bg_25, boundary_check=(0, 1), padding_option='zero')
        b_w = tl.load(p_w_26, boundary_check=(0, 1), padding_option='zero')
        b_do = tl.load(p_do_28, boundary_check=(0, 1), padding_option='zero')
        b_dv = tl.load(p_dv_27, boundary_check=(0, 1), padding_option='zero')
        b_dv2 = b_dv.to(tl.float32)
        b_dv2_30 = tl.dot(b_bg, v8, acc=b_dv2, input_precision="ieee", out_dtype=tl.float32)
        v9 = b_dv2_30.to(tl.float16)
        tl.store(p_dv2_29, v9, boundary_check=(0, 1))
        b_dh_tmp = tl.dot(b_qg, b_do, acc=cst_0, input_precision="ieee", out_dtype=tl.float32)
        b_dh_tmp_31 = tl.dot(b_w, v9, acc=b_dh_tmp, input_precision="ieee", out_dtype=tl.float32)
        last_idx = v7 * c16_i32
        last_idx_32 = tl.minimum(last_idx, T)
        last_idx_33 = last_idx_32 - c1_i32
        bg_last = v5 + last_idx_33
        bg_last_34 = bg_last * c2_i32
        bg_last_35 = bg_last_34 + v4
        bg_last_36 = bg_last_35 * c32_i32
        bg_last_37 = (gk + bg_last_36)
        bg_last_38 = tl.broadcast_to(bg_last_37, (32,))
        bg_last_39 = (bg_last_38 + mask_k_8)
        bg_last_40 = tl.load(bg_last_39, mask=mask_k_9, other=cst)
        b_dh_41 = tl.exp2(bg_last_40)
        b_dh_42 = tl.expand_dims(b_dh_41, 1)
        b_dh_43 = tl.broadcast_to(b_dh_42, (32, 128))
        b_dh_44 = b_dh_17 * b_dh_43
        b_dh_45 = b_dh_44 + b_dh_tmp_31
        b_dh_17 = b_dh_45
    b_dh_15 = b_dh_17
    p_dh0 = (dh0 + p_dht)
    p_dh0_16 = tl.make_block_ptr(base=p_dh0, shape=(c32_i64, c128_i64), strides=(c128_i64, c1_i64), offsets=(p_dht_4, p_dht_5), block_shape=(32, 128), order=(1, 0))
    tl.store(p_dh0_16, b_dh_15, boundary_check=(0, 1))
    return
