"""Reconstructed from merged.ttir for FLA046.

Specialized to spec.json and physical grid (32, 4, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 f8244f0eb09b068d02b07736de74198d53a7297af7a890844eecdae13402f00d
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def gdn_gate_chunk_cumsum_scalar_kernel(
    g,
    A_log,
    dt_bias,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    b_gate = tl.full((64, 8), 2.000000e+01, tl.float32)
    b_gate_0 = tl.full((64, 8), 1.000000e+00, tl.float32)
    b_gate_1 = tl.full((), 0.000000e+00, tl.float32)
    c8_i64 = tl.full((), 8, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    v0 = tl.program_id(0)
    pair = tl.program_id(1)
    factor = tl.full((), 8, tl.int32)
    v1 = pair * factor
    offzero = tl.full((), 0, tl.int32)
    strideone = tl.full((), 1, tl.int64)
    nheads = tl.full((), 8, tl.int64)
    widelanes = tl.full((), 8, tl.int64)
    v2 = v1 // c8_i32
    v3 = v1 % c8_i32
    v4 = v2 * T
    p_g = v4 * c8_i32
    p_g_2 = (g + p_g)
    p_g_3 = (p_g_2 + v3)
    p_g_4 = v0 * c64_i32
    p_g_5 = T.to(tl.int64)
    p_g_6 = tl.make_block_ptr(base=p_g_3, shape=(p_g_5, widelanes), strides=(c8_i64, strideone), offsets=(p_g_4, offzero), block_shape=(64, 8), order=(1, 0))
    p_o = (o + p_g)
    p_o_7 = (p_o + v3)
    p_o_8 = tl.make_block_ptr(base=p_o_7, shape=(p_g_5, widelanes), strides=(c8_i64, strideone), offsets=(p_g_4, offzero), block_shape=(64, 8), order=(1, 0))
    b_g = tl.load(p_g_6, boundary_check=(0,), padding_option='zero')
    b_g_9 = (dt_bias + v3)
    laneside1 = tl.arange(0, 8)
    vside1 = tl.broadcast_to(b_g_9, (8,))
    side1 = (vside1 + laneside1)
    b_g_10 = tl.load(side1)
    row0 = tl.expand_dims(b_g_10, 0)
    b_g_11 = tl.broadcast_to(row0, (64, 8))
    b_g_12 = b_g + b_g_11
    b_A = (A_log + v3)
    laneside0 = tl.arange(0, 8)
    vside0 = tl.broadcast_to(b_A, (8,))
    side0 = (vside0 + laneside0)
    b_A_13 = tl.load(side0)
    b_gate_14 = tl.exp(b_A_13)
    zeros = tl.broadcast_to(b_gate_1, (8,))
    b_gate_15 = zeros - b_gate_14
    b_gate_16 = b_g_12 < b_gate
    b_gate_17 = tl.exp(b_g_12)
    b_gate_18 = b_gate_17 + b_gate_0
    b_gate_19 = tl.log(b_gate_18)
    b_gate_20 = tl.where(b_gate_16, b_gate_19, b_g_12)
    row1 = tl.expand_dims(b_gate_15, 0)
    b_gate_21 = tl.broadcast_to(row1, (64, 8))
    b_gate_22 = b_gate_21 * b_gate_20
    b_o = tl.cumsum(b_gate_22, axis=0, reverse=False)
    b_o_23 = tl.broadcast_to(scale, (64, 8))
    b_o_24 = b_o * b_o_23
    tl.store(p_o_8, b_o_24, boundary_check=(0,))
    return
