"""Reconstructed from merged.ttir for fl065.

Specialized to spec.json and physical grid (1, 4, 28).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 25839aa76ee1ea6cc0099976b404a3a86c12fdf1b6785e7fc8099c041804c10c
"""
import triton
import triton.language as tl


@triton.jit
def chunk_dplr_bwd_kernel_dv(
    A_qk,
    kg,
    do,
    dv,
    dh,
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
    NT = tl.full((), 15, tl.int32)
    c1024_i64 = tl.full((), 1024, tl.int64)
    p_Aqk = tl.full((), 64, tl.int64)
    c512_i64 = tl.full((), 512, tl.int64)
    c1_i32 = tl.full((), 1, tl.int32)
    dh_0 = tl.full((), 32768, tl.int32)
    b_A = tl.full((16, 16), 0.000000e+00, tl.float16)
    p_Aqk_1 = tl.full((), 16, tl.int64)
    cst = tl.full((16, 256), 0.000000e+00, tl.float32)
    c1_i64 = tl.full((), 1, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    c128_i64 = tl.full((), 128, tl.int64)
    c32_i32 = tl.full((), 32, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    c16_i32 = tl.full((), 16, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 8, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    NT_2 = T + NT
    NT_3 = NT_2 // c16_i32
    i_tg = v3 * NT_3
    i_tg_4 = i_tg + v1
    v5 = v3 * T
    A_qk_5 = v5 * c4_i32
    A_qk_6 = A_qk_5 + v4
    A_qk_7 = A_qk_6 * c16_i32
    A_qk_8 = (A_qk + A_qk_7)
    do_9 = A_qk_6 * c256_i32
    do_10 = (do + do_9)
    dv_11 = (dv + do_9)
    kg_12 = A_qk_6 * c128_i32
    kg_13 = (kg + kg_12)
    dh_14 = i_tg_4 * c4_i32
    dh_15 = dh_14 + v4
    dh_16 = dh_15 * dh_0
    dh_17 = (dh + dh_16)
    p_dh = v0 * c32_i32
    p_kg = v1 * c16_i32
    p_kg_18 = T.to(tl.int64)
    b_dv_32 = cst
    for i_k in tl.range(c0_i32, c4_i32, c1_i32):
        p_dh_33 = i_k * c32_i32
        p_dh_34 = tl.make_block_ptr(base=dh_17, shape=(c128_i64, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_dh_33, p_dh), block_shape=(32, 256), order=(1, 0))
        p_kg_35 = tl.make_block_ptr(base=kg_13, shape=(p_kg_18, c128_i64), strides=(c512_i64, c1_i64), offsets=(p_kg, p_dh_33), block_shape=(16, 32), order=(1, 0))
        b_dh = tl.load(p_dh_34, boundary_check=(0, 1), padding_option='zero')
        b_kg = tl.load(p_kg_35, boundary_check=(0, 1), padding_option='zero')
        b_dv_36 = tl.dot(b_kg, b_dh, acc=b_dv_32, input_precision="ieee", out_dtype=tl.float32)
        b_dv_32 = b_dv_36
    b_dv = b_dv_32
    p_Aqk_19 = v1 * c16_i32
    p_Aqk_20 = T.to(tl.int64)
    p_Aqk_21 = tl.make_block_ptr(base=A_qk_8, shape=(p_Aqk_1, p_Aqk_20), strides=(c1_i64, p_Aqk), offsets=(c0_i32, p_Aqk_19), block_shape=(16, 16), order=(0, 1))
    b_A_22 = tl.arange(0, 16)
    b_A_23 = tl.expand_dims(b_A_22, 1)
    b_A_24 = tl.expand_dims(b_A_22, 0)
    b_A_25 = tl.broadcast_to(b_A_23, (16, 16))
    b_A_26 = tl.broadcast_to(b_A_24, (16, 16))
    b_A_27 = b_A_25 <= b_A_26
    b_A_28 = tl.load(p_Aqk_21, boundary_check=(0, 1), padding_option='zero')
    b_A_29 = tl.where(b_A_27, b_A_28, b_A)
    p_do = v0 * c32_i32
    p_do_30 = tl.make_block_ptr(base=do_10, shape=(p_Aqk_20, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_Aqk_19, p_do), block_shape=(16, 256), order=(1, 0))
    p_dv = tl.make_block_ptr(base=dv_11, shape=(p_Aqk_20, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_Aqk_19, p_do), block_shape=(16, 256), order=(1, 0))
    b_do = tl.load(p_do_30, boundary_check=(0, 1), padding_option='zero')
    b_dv_31 = tl.dot(b_A_29, b_do, acc=b_dv, input_precision="ieee", out_dtype=tl.float32)
    v6 = b_dv_31.to(tl.float16)
    tl.store(p_dv, v6, boundary_check=(0, 1))
    return
