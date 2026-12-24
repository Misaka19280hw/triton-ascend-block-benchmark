"""Reconstructed from merged.ttir for gc040.

Specialized to spec.json and physical grid (1, 512, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 e414b2ff7bdc3e8470de70daed205510b48629518d1fe42c7bac7ce2f3abab11
"""
import triton
import triton.language as tl


@triton.jit
def token_shift_bwd_kernel_short(
    dx,
    dy,
    cu_seqlens,
    grad_cache_in,
    grad_cache_out,
    T,
    D: tl.constexpr,
    BD: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    HAS_DCACHE: tl.constexpr,
):
    cst = tl.full((64,), 0.000000e+00, tl.float32)
    m_d = tl.full((64,), 64, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 32, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 32)
    lp1 = tl.broadcast_to(lpBase, (32,))
    v0 = lp1 + lpOffsets
    v1 = tl.program_id(1)
    is_last_pos = T - c1_i32
    is_last_pos_0 = v1 == is_last_pos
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
    b_dy = tl.broadcast_to(dy, (64,))
    lp9 = tl.expand_dims(b_dy, 0)
    lp8 = tl.broadcast_to(lp9, (32, 64))
    b_dy_7 = (lp8 + base_offset_6)
    lp11 = tl.expand_dims(m_d_1, 0)
    lp10 = tl.broadcast_to(lp11, (32, 64))
    lp13 = tl.expand_dims(cst, 0)
    lp12 = tl.broadcast_to(lp13, (32, 64))
    b_dy_8 = tl.load(b_dy_7, mask=lp10, other=lp12)
    if is_last_pos_0:
        lp15 = tl.expand_dims(cst, 0)
        lp14 = tl.broadcast_to(lp15, (32, 64))
        b_dx = lp14 - b_dy_8
        v2 = b_dx
    else:
        next_offset = v1 + c1_i32
        next_offset_9 = next_offset * c64_i32
        lp16 = tl.broadcast_to(next_offset_9, (32,))
        next_offset_10 = base_offset_2 + lp16
        lp17 = tl.expand_dims(next_offset_10, 1)
        next_offset_11 = tl.broadcast_to(lp17, (32, 64))
        lp19 = tl.expand_dims(o_d, 0)
        lp18 = tl.broadcast_to(lp19, (32, 64))
        next_offset_12 = next_offset_11 + lp18
        lp21 = tl.expand_dims(cst, 0)
        lp20 = tl.broadcast_to(lp21, (32, 64))
        b_dx__r1 = lp20 - b_dy_8
        lp23 = tl.expand_dims(b_dy, 0)
        lp22 = tl.broadcast_to(lp23, (32, 64))
        b_dx_13 = (lp22 + next_offset_12)
        lp25 = tl.expand_dims(m_d_1, 0)
        lp24 = tl.broadcast_to(lp25, (32, 64))
        lp27 = tl.expand_dims(cst, 0)
        lp26 = tl.broadcast_to(lp27, (32, 64))
        b_dx_14 = tl.load(b_dx_13, mask=lp24, other=lp26)
        b_dx_15 = b_dx__r1 + b_dx_14
        v2 = b_dx_15
    v3 = tl.broadcast_to(dx, (64,))
    lp29 = tl.expand_dims(v3, 0)
    lp28 = tl.broadcast_to(lp29, (32, 64))
    v4 = (lp28 + base_offset_6)
    lp31 = tl.expand_dims(m_d_1, 0)
    lp30 = tl.broadcast_to(lp31, (32, 64))
    tl.store(v4, v2, mask=lp30)
    return
