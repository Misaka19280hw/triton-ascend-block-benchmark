"""Reconstructed from merged.ttir for gc076.

Specialized to spec.json and physical grid (32, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 7a784e9403bdbf150f6e72743d378c4423337b2bb225a67dad4b6051f80d0017
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def gdn_gate_fwd_kernel(
    g,
    A_log,
    dt_bias,
    yg,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    b_yg = tl.full((128, 64), 2.000000e+01, tl.float32)
    b_yg_0 = tl.full((128, 64), 1.000000e+00, tl.float32)
    b_yg_1 = tl.full((), 0.000000e+00, tl.float32)
    c64_i64 = tl.full((), 64, tl.int64)
    c128_i32 = tl.full((), 128, tl.int32)
    v0 = tl.program_id(0)
    pair = tl.program_id(1)
    factor = tl.full((), 64, tl.int32)
    v1 = pair * factor
    offzero = tl.full((), 0, tl.int32)
    strideone = tl.full((), 1, tl.int64)
    widelanes = tl.full((), 64, tl.int64)
    b_A = (A_log + v1)
    laneside0 = tl.arange(0, 64)
    vside0 = tl.broadcast_to(b_A, (64,))
    side0 = (vside0 + laneside0)
    b_A_2 = tl.load(side0)
    p_g = (g + v1)
    p_g_3 = v0 * c128_i32
    p_g_4 = T.to(tl.int64)
    p_g_5 = tl.make_block_ptr(base=p_g, shape=(p_g_4, widelanes), strides=(c64_i64, strideone), offsets=(p_g_3, offzero), block_shape=(128, 64), order=(1, 0))
    p_yg = (yg + v1)
    p_yg_6 = tl.make_block_ptr(base=p_yg, shape=(p_g_4, widelanes), strides=(c64_i64, strideone), offsets=(p_g_3, offzero), block_shape=(128, 64), order=(1, 0))
    b_g = tl.load(p_g_5, boundary_check=(0,), padding_option='zero')
    b_g_7 = (dt_bias + v1)
    laneside1 = tl.arange(0, 64)
    vside1 = tl.broadcast_to(b_g_7, (64,))
    side1 = (vside1 + laneside1)
    b_g_8 = tl.load(side1)
    row0 = tl.expand_dims(b_g_8, 0)
    b_g_9 = tl.broadcast_to(row0, (128, 64))
    b_g_10 = b_g + b_g_9
    b_yg_11 = tl.exp(b_A_2)
    zeros = tl.broadcast_to(b_yg_1, (64,))
    b_yg_12 = zeros - b_yg_11
    b_yg_13 = b_g_10 < b_yg
    b_yg_14 = tl.exp(b_g_10)
    b_yg_15 = b_yg_14 + b_yg_0
    b_yg_16 = tl.log(b_yg_15)
    b_yg_17 = tl.where(b_yg_13, b_yg_16, b_g_10)
    row1 = tl.expand_dims(b_yg_12, 0)
    b_yg_18 = tl.broadcast_to(row1, (128, 64))
    b_yg_19 = b_yg_18 * b_yg_17
    tl.store(p_yg_6, b_yg_19, boundary_check=(0,))
    return
