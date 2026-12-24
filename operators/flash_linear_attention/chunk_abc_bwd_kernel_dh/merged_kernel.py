"""Reconstructed from merged.ttir for gc047.

Specialized to spec.json and physical grid (1, 1, 56).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 a70eb8cf5f7cccbf13e26d241de848bf95b6faef2edd9d9a49929b6c82180d7c
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_abc_bwd_kernel_dh(
    q,
    z,
    do,
    dh,
    scale,
    T,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NT: tl.constexpr,
    NORMK: tl.constexpr,
):
    c4096_i32 = tl.full((), 4096, tl.int32)
    c16384_i32 = tl.full((), 16384, tl.int32)
    c2_i32 = tl.full((), 2, tl.int32)
    c3_i32 = tl.full((), 3, tl.int32)
    c_neg1_i32 = tl.full((), -1, tl.int32)
    cst = tl.full((16, 256), 0.000000e+00, tl.float32)
    c256_i64 = tl.full((), 256, tl.int64)
    c256_i32 = tl.full((), 256, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c16_i64 = tl.full((), 16, tl.int64)
    c16_i32 = tl.full((), 16, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    b_zp = tl.full((16,), float("inf"), tl.float32)
    v0 = tl.program_id(0)
    mergedy = tl.program_id(1)
    factory = tl.full((), 4, tl.int32)
    v1 = mergedy * factory
    v2 = tl.program_id(2)
    p_q = v2 * T
    p_q_0 = p_q * c16_i32
    p_q_1 = (q + p_q_0)
    p_q_2 = v0 * c16_i32
    p_q_3 = T.to(tl.int64)
    p_do = p_q * c256_i32
    p_do_4 = (do + p_do)
    p_do_5 = v1 * c64_i32
    p_dh = v2 * c16384_i32
    p_dh_6 = (dh + p_dh)
    b_q = tl.broadcast_to(scale, (16, 64))
    p_z = (z + p_q_0)
    p_zc = T * c16_i32
    p_zc_7 = p_zc.to(tl.int64)
    b_dh, b_zp_9 = cst, b_zp
    for arg6 in tl.range(c_neg1_i32, c3_i32, c1_i32):
        i_t = c2_i32 - arg6
        i_p = i_t * c64_i32
        i_p_10 = i_p - c1_i32
        i_p_11 = tl.maximum(i_p_10, c0_i32)
        p_q_12 = tl.make_block_ptr(base=p_q_1, shape=(c16_i64, p_q_3), strides=(c1_i64, c16_i64), offsets=(p_q_2, i_p), block_shape=(16, 64), order=(0, 1))
        p_do_13 = tl.make_block_ptr(base=p_do_4, shape=(p_q_3, c256_i64), strides=(c256_i64, c1_i64), offsets=(i_p, p_do_5), block_shape=(64, 256), order=(1, 0))
        p_dh_14 = i_t * c4096_i32
        p_dh_15 = (p_dh_6 + p_dh_14)
        p_dh_16 = tl.make_block_ptr(base=p_dh_15, shape=(c16_i64, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_q_2, p_do_5), block_shape=(16, 256), order=(1, 0))
        b_q_17 = tl.load(p_q_12, boundary_check=(0, 1), padding_option='zero')
        b_q_18 = b_q_17.to(tl.float32)
        b_q_19 = b_q_18 * b_q
        b_q_20 = b_q_19.to(tl.float16)
        b_do = tl.load(p_do_13, boundary_check=(0, 1), padding_option='zero')
        v3 = b_dh.to(tl.float16)
        tl.store(p_dh_16, v3, boundary_check=(0, 1))
        p_z_21 = tl.make_block_ptr(base=p_z, shape=(c16_i64, p_q_3), strides=(c1_i64, c16_i64), offsets=(p_q_2, i_p), block_shape=(16, 64), order=(0, 1))
        p_zc_22 = i_p_11 * c16_i32
        p_zc_23 = p_zc_22 + p_q_2
        p_zc_24 = tl.make_block_ptr(base=p_z, shape=(p_zc_7,), strides=(c1_i64,), offsets=(p_zc_23,), block_shape=(16,), order=(0,))
        b_zc = tl.load(p_zc_24, boundary_check=(0,), padding_option='zero')
        v4 = b_zc - b_zp_9
        v5 = tl.exp(v4)
        b_z = tl.load(p_z_21, boundary_check=(0, 1), padding_option='zero')
        b_q_25 = tl.expand_dims(b_zc, 1)
        b_q_26 = tl.broadcast_to(b_q_25, (16, 64))
        b_q_27 = b_q_26 - b_z
        b_q_28 = tl.exp(b_q_27)
        b_q_29 = b_q_20.to(tl.float32)
        b_q_30 = b_q_29 * b_q_28
        b_q_31 = b_q_30.to(tl.float16)
        b_dh_32 = tl.expand_dims(v5, 1)
        b_dh_33 = tl.broadcast_to(b_dh_32, (16, 256))
        b_dh_34 = b_dh * b_dh_33
        b_dh_35 = tl.dot(b_q_31, b_do, acc=b_dh_34, input_precision="ieee", out_dtype=tl.float32)
        b_dh, b_zp_9 = b_dh_35, b_zc
    b_zp_8_result0, b_zp_8_result1 = b_dh, b_zp_9
    return
