"""Reconstructed from merged.ttir for gc042.

Specialized to spec.json and physical grid (1, 512, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 f8752b4cd0020f72fccd5189f4dcbaf0fcd1143d7ed660f147e4699a49504195
"""
import triton
import triton.language as tl


@triton.jit
def token_shift_fwd_kernel_short(
    x,
    y,
    cu_seqlens,
    cache,
    cache_out,
    T,
    D: tl.constexpr,
    BD: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_DECODE: tl.constexpr,
):
    cst = tl.full((64,), 0.000000e+00, tl.float32)
    m_d = tl.full((64,), 64, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    is_first_pos = tl.full((), 0, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 32, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 32)
    lp1 = tl.broadcast_to(lpBase, (32,))
    v0 = lp1 + lpOffsets
    v1 = tl.program_id(1)
    is_first_pos_0 = v1 == is_first_pos
    o_d = tl.arange(0, 64)
    m_d_1 = o_d < m_d
    lp2 = tl.broadcast_to(T, (32,))
    base_offset = v0 * lp2
    lp3 = tl.broadcast_to(c64_i32, (32,))
    base_offset_2 = base_offset * lp3
    base_offset_3 = v1 * c64_i32
    lp4 = tl.broadcast_to(base_offset_3, (32,))
    base_offset_4 = base_offset_2 + lp4
    lp5 = tl.expand_dims(base_offset_4, 1)
    base_offset_5 = tl.broadcast_to(lp5, (32, 64))
    lp7 = tl.expand_dims(o_d, 0)
    lp6 = tl.broadcast_to(lp7, (32, 64))
    base_offset_6 = base_offset_5 + lp6
    b_x = tl.broadcast_to(x, (64,))
    lp9 = tl.expand_dims(b_x, 0)
    lp8 = tl.broadcast_to(lp9, (32, 64))
    b_x_7 = (lp8 + base_offset_6)
    lp11 = tl.expand_dims(m_d_1, 0)
    lp10 = tl.broadcast_to(lp11, (32, 64))
    lp13 = tl.expand_dims(cst, 0)
    lp12 = tl.broadcast_to(lp13, (32, 64))
    b_x_8 = tl.load(b_x_7, mask=lp10, other=lp12)
    if is_first_pos_0:
        v2 = tl.broadcast_to(y, (64,))
        lp15 = tl.expand_dims(v2, 0)
        lp14 = tl.broadcast_to(lp15, (32, 64))
        v3 = (lp14 + base_offset_6)
        lp17 = tl.expand_dims(cst, 0)
        lp16 = tl.broadcast_to(lp17, (32, 64))
        v4 = lp16 - b_x_8
        lp19 = tl.expand_dims(m_d_1, 0)
        lp18 = tl.broadcast_to(lp19, (32, 64))
        tl.store(v3, v4, mask=lp18)
        return
    else:
        prev_offset = v1 - c1_i32
        prev_offset_9 = prev_offset * c64_i32
        lp20 = tl.broadcast_to(prev_offset_9, (32,))
        prev_offset_10 = base_offset_2 + lp20
        lp21 = tl.expand_dims(prev_offset_10, 1)
        prev_offset_11 = tl.broadcast_to(lp21, (32, 64))
        lp23 = tl.expand_dims(o_d, 0)
        lp22 = tl.broadcast_to(lp23, (32, 64))
        prev_offset_12 = prev_offset_11 + lp22
        lp25 = tl.expand_dims(b_x, 0)
        lp24 = tl.broadcast_to(lp25, (32, 64))
        prev_values = (lp24 + prev_offset_12)
        lp27 = tl.expand_dims(m_d_1, 0)
        lp26 = tl.broadcast_to(lp27, (32, 64))
        lp29 = tl.expand_dims(cst, 0)
        lp28 = tl.broadcast_to(lp29, (32, 64))
        prev_values_13 = tl.load(prev_values, mask=lp26, other=lp28)
        delta = prev_values_13 - b_x_8
        v5 = tl.broadcast_to(y, (64,))
        lp31 = tl.expand_dims(v5, 0)
        lp30 = tl.broadcast_to(lp31, (32, 64))
        v6 = (lp30 + base_offset_6)
        lp33 = tl.expand_dims(m_d_1, 0)
        lp32 = tl.broadcast_to(lp33, (32, 64))
        tl.store(v6, delta, mask=lp32)
        return
