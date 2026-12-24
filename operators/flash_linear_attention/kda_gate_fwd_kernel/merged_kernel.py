"""Reconstructed from merged.ttir for fl104.

Specialized to spec.json and physical grid (28, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 9a10942aca89014808d338f9b2d49474a9c076f4a381f1ab737999e0179d32c8
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def kda_gate_fwd_kernel(
    g,
    A_log,
    dt_bias,
    beta,
    yg,
    yb,
    lower_bound,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_BETA: tl.constexpr,
    USE_LOWER_BOUND: tl.constexpr,
):
    b_yg = tl.full((128, 32), 2.000000e+01, tl.float32)
    b_yg_0 = tl.full((128, 32), 1.000000e+00, tl.float32)
    b_yg_1 = tl.full((), 0.000000e+00, tl.float32)
    c0_i32 = tl.full((), 0, tl.int32)
    c32_i64 = tl.full((), 32, tl.int64)
    c1_i64 = tl.full((), 1, tl.int64)
    c128_i32 = tl.full((), 128, tl.int32)
    v0 = tl.program_id(0)
    headPid = tl.program_id(1)
    hf = tl.full((), 32, tl.int32)
    hw = tl.full((), 32, tl.int64)
    v1 = headPid * hf
    b_A = (A_log + v1)
    headRange = tl.arange(0, 32)
    headPtrs = tl.broadcast_to(b_A, (32,))
    allHeads = (headPtrs + headRange)
    b_A_2 = tl.load(allHeads)
    p_g = (g + v1)
    p_g_3 = v0 * c128_i32
    p_g_4 = T.to(tl.int64)
    p_g_5 = tl.make_block_ptr(base=p_g, shape=(p_g_4, hw), strides=(c32_i64, c1_i64), offsets=(p_g_3, c0_i32), block_shape=(128, 32), order=(1, 0))
    p_yg = (yg + v1)
    p_yg_6 = tl.make_block_ptr(base=p_yg, shape=(p_g_4, hw), strides=(c32_i64, c1_i64), offsets=(p_g_3, c0_i32), block_shape=(128, 32), order=(1, 0))
    b_g = tl.load(p_g_5, boundary_check=(0, 1), padding_option='zero')
    p_b = tl.make_block_ptr(base=dt_bias, shape=(c32_i64,), strides=(c1_i64,), offsets=(v1,), block_shape=(32,), order=(0,))
    b_g_7 = tl.load(p_b, boundary_check=(0,), padding_option='zero')
    b_g_8 = tl.expand_dims(b_g_7, 0)
    b_g_9 = tl.broadcast_to(b_g_8, (128, 32))
    b_g_10 = b_g + b_g_9
    b_yg_11 = tl.exp(b_A_2)
    zeroHeads = tl.broadcast_to(b_yg_1, (32,))
    b_yg_12 = zeroHeads - b_yg_11
    b_yg_13 = b_g_10 < b_yg
    b_yg_14 = tl.exp(b_g_10)
    b_yg_15 = b_yg_14 + b_yg_0
    b_yg_16 = tl.log(b_yg_15)
    b_yg_17 = tl.where(b_yg_13, b_yg_16, b_g_10)
    headCol = tl.expand_dims(b_yg_12, 1)
    headRows = tl.broadcast_to(headCol, (32, 1))
    headFlat = tl.reshape(headRows, (1, 32))
    b_yg_18 = tl.broadcast_to(headFlat, (128, 32))
    b_yg_19 = b_yg_18 * b_yg_17
    tl.store(p_yg_6, b_yg_19, boundary_check=(0, 1))
    return
