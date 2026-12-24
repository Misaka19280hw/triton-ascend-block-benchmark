"""Reconstructed from merged.ttir for fl070.

Specialized to spec.json and physical grid (1, 1, 16).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 0b2041236c076b362104e58a655bcf124c6ad98dd8d6c141d7bebf847c364ede
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_generalized_iplr_delta_rule_fwd_kernel_h(
    k,
    v,
    d,
    b,
    u,
    v_new,
    h,
    h0,
    ht,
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
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    c15_i32 = tl.full((), 15, tl.int32)
    NT = tl.full((), 63, tl.int32)
    c8192_i32 = tl.full((), 8192, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst = tl.full((64, 128), 0.000000e+00, tl.float32)
    c512_i64 = tl.full((), 512, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    c1_i64 = tl.full((), 1, tl.int64)
    c128_i64 = tl.full((), 128, tl.int64)
    c64_i64 = tl.full((), 64, tl.int64)
    c16_i32 = tl.full((), 16, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    v0 = tl.program_id(0)
    mergedy = tl.program_id(1)
    factory = tl.full((), 8, tl.int32)
    v1 = mergedy * factory
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    v5 = v3 * T
    NT_0 = T + NT
    NT_1 = NT_0 // c64_i32
    boh = v3 * NT_1
    p_h = v0 * c64_i32
    p_h_2 = v1 * c16_i32
    p_k = v5 * c4_i32
    p_k_3 = p_k + v4
    p_k_4 = p_k_3 * c64_i32
    p_k_5 = (k + p_k_4)
    p_k_6 = T.to(tl.int64)
    p_b = (b + p_k_4)
    p_d = (d + p_k_4)
    p_v = p_k_3 * c128_i32
    p_v_7 = (v + p_v)
    p_u = (u + p_v)
    p_v_new = (v_new + p_v)
    b_h_8 = cst
    for i_t in tl.range(c0_i32, NT_1, c1_i32):
        p_h_9 = boh + i_t
        p_h_10 = p_h_9 * c4_i32
        p_h_11 = p_h_10 + v4
        p_h_12 = p_h_11 * c8192_i32
        p_h_13 = (h + p_h_12)
        p_h_14 = tl.make_block_ptr(base=p_h_13, shape=(c64_i64, c128_i64), strides=(c128_i64, c1_i64), offsets=(p_h, p_h_2), block_shape=(64, 128), order=(1, 0))
        v6 = b_h_8.to(tl.float16)
        tl.store(p_h_14, v6, boundary_check=(0, 1))
        v7 = i_t * c64_i32
        v8 = T - v7
        v9 = tl.minimum(v8, c64_i32)
        v10 = v9 + c15_i32
        v11 = v10 // c16_i32
        b_hc_16 = cst
        for i_c in tl.range(c0_i32, v11, c1_i32):
            p_k_17 = i_c * c16_i32
            p_k_18 = v7 + p_k_17
            p_k_19 = tl.make_block_ptr(base=p_k_5, shape=(c64_i64, p_k_6), strides=(c1_i64, c256_i64), offsets=(p_h, p_k_18), block_shape=(64, 16), order=(0, 1))
            p_b_20 = tl.make_block_ptr(base=p_b, shape=(c64_i64, p_k_6), strides=(c1_i64, c256_i64), offsets=(p_h, p_k_18), block_shape=(64, 16), order=(0, 1))
            p_d_21 = tl.make_block_ptr(base=p_d, shape=(p_k_6, c64_i64), strides=(c256_i64, c1_i64), offsets=(p_k_18, p_h), block_shape=(16, 64), order=(1, 0))
            p_v_22 = tl.make_block_ptr(base=p_v_7, shape=(p_k_6, c128_i64), strides=(c512_i64, c1_i64), offsets=(p_k_18, p_h_2), block_shape=(16, 128), order=(1, 0))
            p_u_23 = tl.make_block_ptr(base=p_u, shape=(p_k_6, c128_i64), strides=(c512_i64, c1_i64), offsets=(p_k_18, p_h_2), block_shape=(16, 128), order=(1, 0))
            p_v_new_24 = tl.make_block_ptr(base=p_v_new, shape=(p_k_6, c128_i64), strides=(c512_i64, c1_i64), offsets=(p_k_18, p_h_2), block_shape=(16, 128), order=(1, 0))
            b_k = tl.load(p_k_19, boundary_check=(0, 1), padding_option='zero')
            b_v = tl.load(p_v_22, boundary_check=(0, 1), padding_option='zero')
            b_d = tl.load(p_d_21, boundary_check=(0, 1), padding_option='zero')
            b_b = tl.load(p_b_20, boundary_check=(0, 1), padding_option='zero')
            b_v2 = tl.load(p_u_23, boundary_check=(0, 1), padding_option='zero')
            b_v2_25 = b_v2.to(tl.float32)
            b_v2_26 = tl.dot(b_d, v6, acc=b_v2_25, input_precision="ieee", out_dtype=tl.float32)
            b_hc_27 = tl.dot(b_k, b_v, acc=b_hc_16, input_precision="ieee", out_dtype=tl.float32)
            b_hc_28 = b_v2_26.to(tl.float16)
            b_hc_29 = tl.dot(b_b, b_hc_28, acc=b_hc_27, input_precision="ieee", out_dtype=tl.float32)
            tl.store(p_v_new_24, b_hc_28, boundary_check=(0, 1))
            b_hc_16 = b_hc_29
        b_hc = b_hc_16
        b_h_15 = b_h_8 + b_hc
        b_h_8 = b_h_15
    b_h = b_h_8
    return
