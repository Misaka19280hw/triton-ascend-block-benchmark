"""Reconstructed from merged.ttir for gc093.

Specialized to spec.json and physical grid (512, 2, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 5d430b842c29f76626a9002bd0af3752577b372570709a621405788bd4861a71
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def kda_gate_bwd_kernel(
    g,
    A_log,
    dt_bias,
    beta,
    dyg,
    dyb,
    dg,
    dA,
    dbeta,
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
    b_dg = tl.full((32, 16), 0.000000e+00, tl.float32)
    b_yg = tl.full((32, 16), 2.000000e+01, tl.float32)
    cst = tl.full((32, 16), 1.000000e+00, tl.float32)
    b_A = tl.full((), 0.000000e+00, tl.float32)
    c0_i32 = tl.full((), 0, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    c16_i64 = tl.full((), 16, tl.int64)
    c32_i32 = tl.full((), 32, tl.int32)
    c16_i32 = tl.full((), 16, tl.int32)
    v0 = tl.program_id(0)
    lpPid = tl.program_id(1)
    lpFactor = tl.full((), 8, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 8)
    lp1 = tl.broadcast_to(lpBase, (8,))
    v1 = lp1 + lpOffsets
    lp2 = tl.broadcast_to(A_log, (8,))
    b_A_0 = (lp2 + v1)
    b_A_1 = tl.load(b_A_0)
    b_A_2 = b_A_1.to(tl.float32)
    lp3 = tl.broadcast_to(c16_i32, (8,))
    p_g = v1 * lp3
    lp4 = tl.broadcast_to(g, (8,))
    p_g_3 = (lp4 + p_g)
    p_g_4 = v0 * c32_i32
    p_g_5 = T.to(tl.int64)
    lp5 = lpBase * c16_i32
    lp6 = (g + lp5)
    lp7 = tl.full((), 8, tl.int64)
    lp8 = tl.full((), 16, tl.int64)
    lp9 = tl.full((), 0, tl.int32)
    p_g_6 = tl.make_block_ptr(base=lp6, shape=(lp7, p_g_5, c16_i64), strides=(lp8, c256_i64, c1_i64), offsets=(lp9, p_g_4, c0_i32), block_shape=(8, 32, 16), order=(2, 0, 1))
    lp10 = tl.broadcast_to(dg, (8,))
    p_dg = (lp10 + p_g)
    lp11 = lpBase * c16_i32
    lp12 = (dg + lp11)
    lp13 = tl.full((), 8, tl.int64)
    lp14 = tl.full((), 16, tl.int64)
    lp15 = tl.full((), 0, tl.int32)
    p_dg_7 = tl.make_block_ptr(base=lp12, shape=(lp13, p_g_5, c16_i64), strides=(lp14, c256_i64, c1_i64), offsets=(lp15, p_g_4, c0_i32), block_shape=(8, 32, 16), order=(2, 0, 1))
    lp16 = tl.broadcast_to(dyg, (8,))
    p_dyg = (lp16 + p_g)
    lp17 = lpBase * c16_i32
    lp18 = (dyg + lp17)
    lp19 = tl.full((), 8, tl.int64)
    lp20 = tl.full((), 16, tl.int64)
    lp21 = tl.full((), 0, tl.int32)
    p_dyg_8 = tl.make_block_ptr(base=lp18, shape=(lp19, p_g_5, c16_i64), strides=(lp20, c256_i64, c1_i64), offsets=(lp21, p_g_4, c0_i32), block_shape=(8, 32, 16), order=(2, 0, 1))
    b_g = tl.load(p_g_6, boundary_check=(1, 2), padding_option='zero')
    b_g_9 = b_g.to(tl.float32)
    b_dyg = tl.load(p_dyg_8, boundary_check=(1, 2), padding_option='zero')
    lp22 = lpBase * c16_i32
    lp23 = tl.full((), 8, tl.int64)
    lp24 = tl.full((), 16, tl.int64)
    lp25 = tl.full((), 0, tl.int32)
    p_b = tl.make_block_ptr(base=dt_bias, shape=(lp23, c256_i64), strides=(lp24, c1_i64), offsets=(lp25, lp22), block_shape=(8, 16), order=(1, 0))
    b_g_10 = tl.load(p_b, boundary_check=(1,), padding_option='zero')
    b_g_11 = b_g_10.to(tl.float32)
    b_g_12 = tl.expand_dims(b_g_11, 1)
    b_g_13 = tl.broadcast_to(b_g_12, (8, 32, 16))
    b_g_14 = b_g_9 + b_g_13
    b_A_15 = tl.exp(b_A_2)
    lp26 = tl.broadcast_to(b_A, (8,))
    b_A_16 = lp26 - b_A_15
    lp28 = tl.expand_dims(b_yg, 0)
    lp27 = tl.broadcast_to(lp28, (8, 32, 16))
    b_yg_17 = b_g_14 < lp27
    b_yg_18 = tl.exp(b_g_14)
    lp30 = tl.expand_dims(cst, 0)
    lp29 = tl.broadcast_to(lp30, (8, 32, 16))
    b_yg_19 = b_yg_18 + lp29
    b_yg_20 = tl.log(b_yg_19)
    b_yg_21 = tl.where(b_yg_17, b_yg_20, b_g_14)
    lp31 = tl.expand_dims(b_A_16, 1)
    lp32 = tl.expand_dims(lp31, 2)
    b_yg_22 = tl.broadcast_to(lp32, (8, 32, 16))
    b_yg_23 = b_yg_22 * b_yg_21
    lp34 = tl.expand_dims(b_dg, 0)
    lp33 = tl.broadcast_to(lp34, (8, 32, 16))
    b_dg_24 = lp33 - b_g_14
    b_dg_25 = tl.exp(b_dg_24)
    lp36 = tl.expand_dims(cst, 0)
    lp35 = tl.broadcast_to(lp36, (8, 32, 16))
    b_dg_26 = b_dg_25 + lp35
    lp38 = tl.expand_dims(cst, 0)
    lp37 = tl.broadcast_to(lp38, (8, 32, 16))
    b_dg_27 = lp37 / b_dg_26
    b_dg_28 = b_dyg * b_dg_27
    b_dg_29 = b_yg_22 * b_dg_28
    b_dA = b_dyg * b_yg_23
    b_dA_30 = tl.sum(b_dA, axis=2)
    b_dA_31 = tl.sum(b_dA_30, axis=1)
    tl.store(p_dg_7, b_dg_29, boundary_check=(1, 2))
    v2 = v0 * c16_i32
    v3 = (dA + v2)
    lp39 = tl.broadcast_to(v3, (8,))
    v4 = (lp39 + v1)
    tl.store(v4, b_dA_31)
    return
