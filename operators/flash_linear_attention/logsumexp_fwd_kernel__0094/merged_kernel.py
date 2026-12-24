"""Reconstructed from merged.ttir for fl001.

Specialized to spec.json and physical grid (32, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 1fbc4a7d345179e060e5d76f9136e53dca344ab1b359a2f5716d63fc6ceae4b6
"""
import triton
import triton.language as tl


@triton.jit
def logsumexp_fwd_kernel(
    x,
    z,
    scale,
    softcapping,
    D: tl.constexpr,
    B: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_SOFTCAPPING: tl.constexpr,
):
    b_x = tl.full((128,), float("-inf"), tl.float16)
    m_d = tl.full((128,), 128, tl.int64)
    c128_i64 = tl.full((), 128, tl.int64)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 32, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 32)
    lpInitial = tl.broadcast_to(lpBase, (32,))
    v0 = lpInitial + lpOffsets
    v1 = v0.to(tl.int64)
    v2 = tl.program_id(1)
    v3 = v2.to(tl.int64)
    o_d = v3 * c128_i64
    o_d_0 = tl.arange(0, 128)
    o_d_1 = o_d_0.to(tl.int64)
    o_d_2 = tl.broadcast_to(o_d, (128,))
    o_d_3 = o_d_2 + o_d_1
    m_d_4 = o_d_3 < m_d
    lp1 = tl.broadcast_to(c128_i64, (32,))
    b_x_5 = v1 * lp1
    lp2 = tl.broadcast_to(x, (32,))
    b_x_6 = (lp2 + b_x_5)
    lp3 = tl.expand_dims(b_x_6, 1)
    b_x_7 = tl.broadcast_to(lp3, (32, 128))
    lp5 = tl.expand_dims(o_d_3, 0)
    lp4 = tl.broadcast_to(lp5, (32, 128))
    b_x_8 = (b_x_7 + lp4)
    lp7 = tl.expand_dims(m_d_4, 0)
    lp6 = tl.broadcast_to(lp7, (32, 128))
    lp9 = tl.expand_dims(b_x, 0)
    lp8 = tl.broadcast_to(lp9, (32, 128))
    b_x_9 = tl.load(b_x_8, mask=lp6, other=lp8)
    b_x_10 = b_x_9.to(tl.float32)
    b_x_11 = tl.broadcast_to(scale, (128,))
    lp11 = tl.expand_dims(b_x_11, 0)
    lp10 = tl.broadcast_to(lp11, (32, 128))
    b_x_12 = b_x_10 * lp10
    b_m = tl.max(b_x_12, axis=1)
    lp12 = tl.expand_dims(b_m, 1)
    b_z = tl.broadcast_to(lp12, (32, 128))
    b_z_13 = b_x_12 - b_z
    b_z_14 = tl.exp(b_z_13)
    b_z_15 = tl.sum(b_z_14, axis=1)
    b_z_16 = tl.log(b_z_15)
    b_z_17 = b_z_16 + b_m
    lp13 = tl.broadcast_to(v3, (32,))
    v4 = v1 + lp13
    lp14 = tl.broadcast_to(z, (32,))
    v5 = (lp14 + v4)
    tl.store(v5, b_z_17)
    return
