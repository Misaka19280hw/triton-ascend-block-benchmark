"""Reconstructed from merged.ttir for gc094.

Specialized to spec.json and physical grid (1, 32, 16).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 31ebba605f651a2b89bf4ae6279a97171a5b4b5ba5f168b86c8e849c15b57b1a
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def kda_gate_chunk_cumsum_vector_kernel(
    s,
    A_log,
    dt_bias,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    lower_bound,
    T,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
):
    b_gate = tl.full((8, 512), 2.000000e+01, tl.float32)
    b_gate_0 = tl.full((8, 512), 1.000000e+00, tl.float32)
    b_gate_1 = tl.full((), 0.000000e+00, tl.float32)
    c1_i64 = tl.full((), 1, tl.int64)
    c4096_i64 = tl.full((), 4096, tl.int64)
    c512_i64 = tl.full((), 512, tl.int64)
    c32_i32 = tl.full((), 32, tl.int32)
    c512_i32 = tl.full((), 512, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    adjRoot = tl.program_id(0)
    adjFactor = tl.full((), 16, tl.int32)
    v0 = adjRoot * adjFactor
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c8_i32
    v4 = v2 % c8_i32
    v5 = v3 * T
    p_s = v5 * c8_i32
    p_s_2 = p_s + v4
    p_s_3 = p_s_2 * c512_i32
    p_s_4 = (s + p_s_3)
    p_s_5 = v1 * c8_i32
    p_s_6 = v0 * c32_i32
    p_s_7 = T.to(tl.int64)
    p_s_8 = tl.make_block_ptr(base=p_s_4, shape=(p_s_7, c512_i64), strides=(c4096_i64, c1_i64), offsets=(p_s_5, p_s_6), block_shape=(8, 512), order=(1, 0))
    p_o = (o + p_s_3)
    p_o_9 = tl.make_block_ptr(base=p_o, shape=(p_s_7, c512_i64), strides=(c4096_i64, c1_i64), offsets=(p_s_5, p_s_6), block_shape=(8, 512), order=(1, 0))
    b_s = tl.load(p_s_8, boundary_check=(0, 1), padding_option='zero')
    b_s_10 = b_s.to(tl.float32)
    p_b = v4 * c512_i32
    p_b_11 = (dt_bias + p_b)
    p_b_12 = tl.make_block_ptr(base=p_b_11, shape=(c512_i64,), strides=(c1_i64,), offsets=(p_s_6,), block_shape=(512,), order=(0,))
    b_bias = tl.load(p_b_12, boundary_check=(0,), padding_option='zero')
    b_bias_13 = b_bias.to(tl.float32)
    b_s_14 = tl.expand_dims(b_bias_13, 0)
    b_s_15 = tl.broadcast_to(b_s_14, (8, 512))
    b_s_16 = b_s_10 + b_s_15
    b_A = (A_log + v4)
    b_A_17 = tl.load(b_A)
    b_A_18 = b_A_17.to(tl.float32)
    b_gate_19 = tl.exp(b_A_18)
    b_gate_20 = b_gate_1 - b_gate_19
    b_gate_21 = b_s_16 < b_gate
    b_gate_22 = tl.exp(b_s_16)
    b_gate_23 = b_gate_22 + b_gate_0
    b_gate_24 = tl.log(b_gate_23)
    b_gate_25 = tl.where(b_gate_21, b_gate_24, b_s_16)
    b_gate_26 = tl.broadcast_to(b_gate_20, (8, 512))
    b_gate_27 = b_gate_26 * b_gate_25
    b_o = tl.cumsum(b_gate_27, axis=0, reverse=False)
    tl.store(p_o_9, b_o, boundary_check=(0, 1))
    return
