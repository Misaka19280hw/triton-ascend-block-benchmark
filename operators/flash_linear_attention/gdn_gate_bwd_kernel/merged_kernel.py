"""Reconstructed from merged.ttir for FLA268.

Specialized to spec.json and physical grid (128, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 f0050407d0d147ca7e32bef100cd0b28194d540f4a31fc94997d41a4c00caaea
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def gdn_gate_bwd_kernel(
    g,
    A_log,
    dt_bias,
    dyg,
    dg,
    dA,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    b_dg = tl.full((32, 64), 0.000000e+00, tl.float32)
    b_yg = tl.full((32, 64), 2.000000e+01, tl.float32)
    cst = tl.full((32, 64), 1.000000e+00, tl.float32)
    c64_i32 = tl.full((), 64, tl.int32)
    b_neg_expA = tl.full((), 0.000000e+00, tl.float32)
    c64_i64 = tl.full((), 64, tl.int64)
    c32_i32 = tl.full((), 32, tl.int32)
    v0 = tl.program_id(0)
    pair = tl.program_id(1)
    factor = tl.full((), 64, tl.int32)
    v1 = pair * factor
    offzero = tl.full((), 0, tl.int32)
    strideone = tl.full((), 1, tl.int64)
    nheads = tl.full((), 64, tl.int64)
    widelanes = tl.full((), 64, tl.int64)
    b_A = (A_log + v1)
    laneside0 = tl.arange(0, 64)
    vside0 = tl.broadcast_to(b_A, (64,))
    side0 = (vside0 + laneside0)
    b_A_0 = tl.load(side0)
    p_g = (g + v1)
    p_g_1 = v0 * c32_i32
    p_g_2 = T.to(tl.int64)
    p_g_3 = tl.make_block_ptr(base=p_g, shape=(p_g_2, widelanes), strides=(c64_i64, strideone), offsets=(p_g_1, offzero), block_shape=(32, 64), order=(1, 0))
    p_dg = (dg + v1)
    p_dg_4 = tl.make_block_ptr(base=p_dg, shape=(p_g_2, widelanes), strides=(c64_i64, strideone), offsets=(p_g_1, offzero), block_shape=(32, 64), order=(1, 0))
    p_dyg = (dyg + v1)
    p_dyg_5 = tl.make_block_ptr(base=p_dyg, shape=(p_g_2, widelanes), strides=(c64_i64, strideone), offsets=(p_g_1, offzero), block_shape=(32, 64), order=(1, 0))
    b_g = tl.load(p_g_3, boundary_check=(0,), padding_option='zero')
    b_dyg = tl.load(p_dyg_5, boundary_check=(0,), padding_option='zero')
    b_g_6 = (dt_bias + v1)
    laneside1 = tl.arange(0, 64)
    vside1 = tl.broadcast_to(b_g_6, (64,))
    side1 = (vside1 + laneside1)
    b_g_7 = tl.load(side1)
    row0 = tl.expand_dims(b_g_7, 0)
    b_g_8 = tl.broadcast_to(row0, (32, 64))
    b_g_9 = b_g + b_g_8
    b_neg_expA_10 = tl.exp(b_A_0)
    zeros = tl.broadcast_to(b_neg_expA, (64,))
    b_neg_expA_11 = zeros - b_neg_expA_10
    b_yg_12 = b_g_9 < b_yg
    b_yg_13 = tl.exp(b_g_9)
    b_yg_14 = b_yg_13 + cst
    b_yg_15 = tl.log(b_yg_14)
    b_yg_16 = tl.where(b_yg_12, b_yg_15, b_g_9)
    row1 = tl.expand_dims(b_neg_expA_11, 0)
    b_yg_17 = tl.broadcast_to(row1, (32, 64))
    b_yg_18 = b_yg_17 * b_yg_16
    b_dg_19 = b_dg - b_g_9
    b_dg_20 = tl.exp(b_dg_19)
    b_dg_21 = b_dg_20 + cst
    b_dg_22 = cst / b_dg_21
    b_dg_23 = b_dyg * b_dg_22
    b_dg_24 = b_yg_17 * b_dg_23
    b_dA = b_dyg * b_yg_18
    b_dA_25 = tl.sum(b_dA, axis=0)
    tl.store(p_dg_4, b_dg_24, boundary_check=(0,))
    v2 = v0 * c64_i32
    v3 = (dA + v2)
    v4 = (v3 + v1)
    laneoutlane = tl.arange(0, 64)
    voutlane = tl.broadcast_to(v4, (64,))
    outlane = (voutlane + laneoutlane)
    tl.store(outlane, b_dA_25)
    return
