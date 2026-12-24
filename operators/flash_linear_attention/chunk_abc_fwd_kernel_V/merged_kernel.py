"""Reconstructed from merged.ttir for gc046.

Specialized to spec.json and physical grid (1, 4, 56).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 e6905081d1cf25c9dc94df95482efc7b8ecc2e16c14d598a18ae5d259354ddbf
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_abc_fwd_kernel_V(
    q,
    v,
    z,
    h,
    o,
    A,
    scale,
    T,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NT: tl.constexpr,
):
    c6144_i32 = tl.full((), 6144, tl.int32)
    c24576_i32 = tl.full((), 24576, tl.int32)
    c64_i64 = tl.full((), 64, tl.int64)
    cst = tl.full((64, 384), 0.000000e+00, tl.float32)
    c384_i64 = tl.full((), 384, tl.int64)
    c384_i32 = tl.full((), 384, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c16_i64 = tl.full((), 16, tl.int64)
    c16_i32 = tl.full((), 16, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 6, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    i_p = v1 * c64_i32
    i_p_0 = i_p - c1_i32
    i_p_1 = tl.maximum(i_p_0, c0_i32)
    p_q = v2 * T
    p_q_2 = p_q * c16_i32
    p_q_3 = (q + p_q_2)
    p_q_4 = T.to(tl.int64)
    p_q_5 = tl.make_block_ptr(base=p_q_3, shape=(p_q_4, c16_i64), strides=(c16_i64, c1_i64), offsets=(i_p, c0_i32), block_shape=(64, 16), order=(1, 0))
    p_z = (z + p_q_2)
    p_z_6 = tl.make_block_ptr(base=p_z, shape=(p_q_4, c16_i64), strides=(c16_i64, c1_i64), offsets=(i_p, c0_i32), block_shape=(64, 16), order=(1, 0))
    p_h = v2 * c24576_i32
    p_h_7 = (h + p_h)
    p_h_8 = v1 * c6144_i32
    p_h_9 = (p_h_7 + p_h_8)
    p_h_10 = v0 * c64_i32
    p_h_11 = tl.make_block_ptr(base=p_h_9, shape=(c16_i64, c384_i64), strides=(c384_i64, c1_i64), offsets=(c0_i32, p_h_10), block_shape=(16, 384), order=(1, 0))
    p_zp = T * c16_i32
    p_zp_12 = i_p_1 * c16_i32
    p_zp_13 = p_zp.to(tl.int64)
    p_zp_14 = tl.make_block_ptr(base=p_z, shape=(p_zp_13,), strides=(c1_i64,), offsets=(p_zp_12,), block_shape=(16,), order=(0,))
    b_q = tl.load(p_q_5, boundary_check=(0, 1), padding_option='zero')
    b_q_15 = b_q.to(tl.float32)
    b_q_16 = tl.broadcast_to(scale, (64, 16))
    b_q_17 = b_q_15 * b_q_16
    b_q_18 = b_q_17.to(tl.float16)
    b_z = tl.load(p_z_6, boundary_check=(0, 1), padding_option='zero')
    b_zp = tl.load(p_zp_14, boundary_check=(0,), padding_option='zero')
    b_q_19 = tl.expand_dims(b_zp, 0)
    b_q_20 = tl.broadcast_to(b_q_19, (64, 16))
    b_q_21 = b_q_20 - b_z
    b_q_22 = tl.exp(b_q_21)
    b_q_23 = b_q_18.to(tl.float32)
    b_q_24 = b_q_23 * b_q_22
    b_q_25 = b_q_24.to(tl.float16)
    b_h = tl.load(p_h_11, boundary_check=(0, 1), padding_option='zero')
    b_o = tl.dot(b_q_25, b_h, acc=cst, input_precision="ieee", out_dtype=tl.float32)
    p_v = p_q * c384_i32
    p_v_26 = (v + p_v)
    p_v_27 = tl.make_block_ptr(base=p_v_26, shape=(p_q_4, c384_i64), strides=(c384_i64, c1_i64), offsets=(i_p, p_h_10), block_shape=(64, 384), order=(1, 0))
    p_o = (o + p_v)
    p_o_28 = tl.make_block_ptr(base=p_o, shape=(p_q_4, c384_i64), strides=(c384_i64, c1_i64), offsets=(i_p, p_h_10), block_shape=(64, 384), order=(1, 0))
    p_A = p_q * c64_i32
    p_A_29 = (A + p_A)
    p_A_30 = tl.make_block_ptr(base=p_A_29, shape=(p_q_4, c64_i64), strides=(c64_i64, c1_i64), offsets=(i_p, c0_i32), block_shape=(64, 64), order=(1, 0))
    b_v = tl.load(p_v_27, boundary_check=(0, 1), padding_option='zero')
    b_A = tl.load(p_A_30, boundary_check=(0, 1), padding_option='zero')
    b_o_31 = tl.dot(b_A, b_v, acc=b_o, input_precision="ieee", out_dtype=tl.float32)
    v3 = b_o_31.to(tl.float16)
    tl.store(p_o_28, v3, boundary_check=(0, 1))
    return
