"""Reconstructed from merged.ttir for fl085.

Specialized to spec.json and physical grid (1, 2, 28).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 ebb7c8c99a592316a6d053fd635a84ed647acfa571bfcf91c236830a8d642cd7
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_gla_bwd_kernel_dv(
    k,
    g,
    A,
    do,
    dh,
    dv,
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
    STATE_V_FIRST: tl.constexpr,
):
    NT = tl.full((), 63, tl.int32)
    cst = tl.full((32,), 0.000000e+00, tl.float32)
    c32768_i32 = tl.full((), 32768, tl.int32)
    c512_i32 = tl.full((), 512, tl.int32)
    c512_i64 = tl.full((), 512, tl.int64)
    c128_i64 = tl.full((), 128, tl.int64)
    cst_0 = tl.full((32,), 128, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    cst_1 = tl.full((64, 256), 0.000000e+00, tl.float32)
    b_A = tl.full((64, 64), 0.000000e+00, tl.float32)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c32_i32 = tl.full((), 32, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c256_i64 = tl.full((), 256, tl.int64)
    c1_i64 = tl.full((), 1, tl.int64)
    p_A = tl.full((), 64, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 8, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    NT_2 = T + NT
    NT_3 = NT_2 // c64_i32
    i_tg = v3 * NT_3
    i_tg_4 = i_tg + v1
    v5 = v3 * T
    p_A_5 = v5 * c4_i32
    p_A_6 = p_A_5 + v4
    p_A_7 = p_A_6 * c64_i32
    p_A_8 = (A + p_A_7)
    p_A_9 = v1 * c64_i32
    p_A_10 = T.to(tl.int64)
    p_A_11 = tl.make_block_ptr(base=p_A_8, shape=(p_A, p_A_10), strides=(c1_i64, c256_i64), offsets=(c0_i32, p_A_9), block_shape=(64, 64), order=(0, 1))
    p_do = p_A_6 * c256_i32
    p_do_12 = (do + p_do)
    p_do_13 = v0 * c32_i32
    p_do_14 = tl.make_block_ptr(base=p_do_12, shape=(p_A_10, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_A_9, p_do_13), block_shape=(64, 256), order=(1, 0))
    p_dv = (dv + p_do)
    p_dv_15 = tl.make_block_ptr(base=p_dv, shape=(p_A_10, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_A_9, p_do_13), block_shape=(64, 256), order=(1, 0))
    b_A_16 = tl.load(p_A_11, boundary_check=(0, 1), padding_option='zero')
    b_do = tl.load(p_do_14, boundary_check=(0, 1), padding_option='zero')
    b_A_17 = tl.arange(0, 64)
    b_A_18 = tl.expand_dims(b_A_17, 1)
    b_A_19 = tl.expand_dims(b_A_17, 0)
    b_A_20 = tl.broadcast_to(b_A_18, (64, 64))
    b_A_21 = tl.broadcast_to(b_A_19, (64, 64))
    b_A_22 = b_A_20 <= b_A_21
    b_A_23 = tl.where(b_A_22, b_A_16, b_A)
    b_dv = b_do.to(tl.float32)
    b_dv_24 = tl.dot(b_A_23, b_dv, acc=cst_1, input_precision="ieee", out_dtype=tl.float32)
    o_k = tl.arange(0, 32)
    p_k = p_A_6 * c128_i32
    p_k_25 = (k + p_k)
    p_gk = (g + p_k)
    p_gn = p_A_9 + c64_i32
    p_gn_26 = tl.minimum(p_gn, T)
    p_gn_27 = v5 + p_gn_26
    p_gn_28 = p_gn_27 - c1_i32
    p_gn_29 = p_gn_28 * c512_i32
    p_gn_30 = (g + p_gn_29)
    p_gn_31 = v4 * c128_i32
    p_gn_32 = (p_gn_30 + p_gn_31)
    p_gn_33 = tl.broadcast_to(p_gn_32, (32,))
    p_dh = i_tg_4 * c4_i32
    p_dh_34 = p_dh + v4
    p_dh_35 = p_dh_34 * c32768_i32
    p_dh_36 = (dh + p_dh_35)
    b_dv_38 = b_dv_24
    for i_k in tl.range(c0_i32, c4_i32, c1_i32):
        o_k_39 = i_k * c32_i32
        o_k_40 = tl.broadcast_to(o_k_39, (32,))
        o_k_41 = o_k_40 + o_k
        m_k = o_k_41 < cst_0
        p_k_42 = tl.make_block_ptr(base=p_k_25, shape=(p_A_10, c128_i64), strides=(c512_i64, c1_i64), offsets=(p_A_9, o_k_39), block_shape=(64, 32), order=(1, 0))
        p_gk_43 = tl.make_block_ptr(base=p_gk, shape=(p_A_10, c128_i64), strides=(c512_i64, c1_i64), offsets=(p_A_9, o_k_39), block_shape=(64, 32), order=(1, 0))
        p_gn_44 = (p_gn_33 + o_k_41)
        p_dh_45 = tl.make_block_ptr(base=p_dh_36, shape=(c128_i64, c256_i64), strides=(c256_i64, c1_i64), offsets=(o_k_39, p_do_13), block_shape=(32, 256), order=(1, 0))
        b_k = tl.load(p_k_42, boundary_check=(0, 1), padding_option='zero')
        b_gk = tl.load(p_gk_43, boundary_check=(0, 1), padding_option='zero')
        b_dh = tl.load(p_dh_45, boundary_check=(0, 1), padding_option='zero')
        b_gn = tl.load(p_gn_44, mask=m_k, other=cst)
        b_gn_46 = tl.expand_dims(b_gn, 0)
        b_gn_47 = tl.broadcast_to(b_gn_46, (64, 32))
        b_gn_48 = b_gn_47 - b_gk
        b_gn_49 = tl.exp2(b_gn_48)
        b_k_50 = b_k.to(tl.float32)
        b_k_51 = b_k_50 * b_gn_49
        b_k_52 = b_k_51.to(tl.float16)
        b_dv_53 = b_dh.to(tl.float16)
        b_dv_54 = tl.dot(b_k_52, b_dv_53, acc=b_dv_38, input_precision="ieee", out_dtype=tl.float32)
        b_dv_38 = b_dv_54
    b_dv_37 = b_dv_38
    v6 = b_dv_37.to(tl.float16)
    tl.store(p_dv_15, v6, boundary_check=(0, 1))
    return
