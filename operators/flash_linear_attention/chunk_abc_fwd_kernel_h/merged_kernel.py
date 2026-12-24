"""Reconstructed from merged.ttir for gc044.

Specialized to spec.json and physical grid (1, 1, 56).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 97ffd167766f62161f0aa3e2840e684349387fc418c831590bc6da70f8f839e5
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_abc_fwd_kernel_h(
    k,
    v,
    z,
    h,
    h0,
    ht,
    T,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NT: tl.constexpr,
    NORMK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
):
    c63_i32 = tl.full((), 63, tl.int32)
    c6144_i32 = tl.full((), 6144, tl.int32)
    c24576_i32 = tl.full((), 24576, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst = tl.full((384, 16), 0.000000e+00, tl.float32)
    c16_i64 = tl.full((), 16, tl.int64)
    c384_i64 = tl.full((), 384, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c384_i32 = tl.full((), 384, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c16_i32 = tl.full((), 16, tl.int32)
    v0 = tl.program_id(0)
    mergedy = tl.program_id(1)
    factory = tl.full((), 6, tl.int32)
    v1 = mergedy * factory
    v2 = tl.program_id(2)
    p_z0 = v2 * T
    p_z0_0 = p_z0 * c16_i32
    p_z0_1 = (z + p_z0_0)
    p_z0_2 = T * c16_i32
    p_z0_3 = v0 * c16_i32
    p_z0_4 = p_z0_2.to(tl.int64)
    p_z0_5 = tl.make_block_ptr(base=p_z0_1, shape=(p_z0_4,), strides=(c1_i64,), offsets=(p_z0_3,), block_shape=(16,), order=(0,))
    b_zp = tl.load(p_z0_5)
    p_k = p_z0 * c384_i32
    p_k_6 = (k + p_k)
    p_k_7 = v1 * c64_i32
    p_k_8 = T.to(tl.int64)
    p_v = (v + p_z0_0)
    p_h = v2 * c24576_i32
    p_h_9 = (h + p_h)
    b_h, b_zp_11 = cst, b_zp
    for i_t in tl.range(c0_i32, c4_i32, c1_i32):
        p_k_12 = i_t * c64_i32
        p_k_13 = tl.make_block_ptr(base=p_k_6, shape=(c384_i64, p_k_8), strides=(c1_i64, c384_i64), offsets=(p_k_7, p_k_12), block_shape=(384, 64), order=(0, 1))
        p_v_14 = tl.make_block_ptr(base=p_v, shape=(p_k_8, c16_i64), strides=(c16_i64, c1_i64), offsets=(p_k_12, p_z0_3), block_shape=(64, 16), order=(1, 0))
        p_h_15 = i_t * c6144_i32
        p_h_16 = (p_h_9 + p_h_15)
        p_h_17 = tl.make_block_ptr(base=p_h_16, shape=(c384_i64, c16_i64), strides=(c16_i64, c1_i64), offsets=(p_k_7, p_z0_3), block_shape=(384, 16), order=(1, 0))
        v3 = b_h.to(tl.float16)
        tl.store(p_h_17, v3, boundary_check=(0, 1))
        b_k = tl.load(p_k_13, boundary_check=(0, 1), padding_option='zero')
        b_v = tl.load(p_v_14, boundary_check=(0, 1), padding_option='zero')
        p_zc = p_k_12 + c63_i32
        p_zc_18 = p_zc * c16_i32
        p_zc_19 = p_zc_18 + p_z0_3
        p_zc_20 = tl.make_block_ptr(base=p_z0_1, shape=(p_z0_4,), strides=(c1_i64,), offsets=(p_zc_19,), block_shape=(16,), order=(0,))
        b_zc = tl.load(p_zc_20, boundary_check=(0,), padding_option='zero')
        v4 = b_zp_11 - b_zc
        v5 = tl.exp(v4)
        b_h_21 = tl.expand_dims(v5, 0)
        b_h_22 = tl.broadcast_to(b_h_21, (384, 16))
        b_h_23 = b_h * b_h_22
        b_v_24 = tl.expand_dims(b_zc, 0)
        b_v_25 = b_v.to(tl.float32)
        b_v_26 = tl.broadcast_to(b_v_24, (64, 16))
        b_v_27 = b_v_25 - b_v_26
        b_v_28 = tl.exp(b_v_27)
        b_v_29 = b_v_28.to(tl.float16)
        b_h_30 = tl.dot(b_k, b_v_29, acc=b_h_23, input_precision="ieee", out_dtype=tl.float32)
        b_h, b_zp_11 = b_h_30, b_zc
    b_zp_10_result0, b_zp_10_result1 = b_h, b_zp_11
    return
