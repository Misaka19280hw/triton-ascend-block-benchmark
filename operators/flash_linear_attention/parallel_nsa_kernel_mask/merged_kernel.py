"""Reconstructed from merged.ttir for gc100.

Specialized to spec.json and physical grid (512, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 3f63fe41d232998b44efb0d142cf6a5fe41c6d6bbe7afa0cbfa9df10e013daba
"""
import triton
import triton.language as tl

@triton.jit
def _ttir_any(a, b):
    return a | b


@triton.jit(do_not_specialize=['T'])
def parallel_nsa_kernel_mask(
    block_indices,
    block_counts,
    block_mask,
    T,
    H: tl.constexpr,
    S: tl.constexpr,
    BS: tl.constexpr,
    NS: tl.constexpr,
    USE_BLOCK_COUNTS: tl.constexpr,
):
    c32_i32 = tl.full((), 32, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    v0 = tl.program_id(0)
    v1 = tl.program_id(1)
    lpPid = tl.program_id(2)
    lpFactor = tl.full((), 32, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 32)
    lp1 = tl.broadcast_to(lpBase, (32,))
    v2 = lp1 + lpOffsets
    lp2 = tl.broadcast_to(c8_i32, (32,))
    v3 = v2 // lp2
    lp3 = tl.broadcast_to(c8_i32, (32,))
    v4 = v2 % lp3
    b_i = v1 * T
    b_i_0 = b_i * c32_i32
    b_i_1 = (block_indices + b_i_0)
    b_i_2 = v0 * c32_i32
    b_i_3 = (b_i_1 + b_i_2)
    lp4 = tl.broadcast_to(c8_i32, (32,))
    b_i_4 = v3 * lp4
    lp5 = tl.broadcast_to(b_i_3, (32,))
    b_i_5 = (lp5 + b_i_4)
    b_i_6 = (b_i_5 + v4)
    b_i_7 = tl.load(b_i_6)
    lp6 = tl.broadcast_to(c64_i32, (32,))
    b_m = b_i_7 * lp6
    lp7 = tl.broadcast_to(v0, (32,))
    b_m_8 = b_m <= lp7
    lp8 = tl.broadcast_to(c8_i32, (32,))
    v5 = b_i_7 < lp8
    lp9 = tl.broadcast_to(c0_i32, (32,))
    v6 = b_i_7 >= lp9
    v7 = v5 & v6
    anyValid = tl.reduce(v7, 0, _ttir_any)
    if anyValid:
        v8 = (block_mask + b_i_0)
        v9 = (v8 + b_i_2)
        lp10 = tl.broadcast_to(v9, (32,))
        v10 = (lp10 + b_i_4)
        v11 = (v10 + b_i_7)
        v12 = tl.cast(v11, tl.pointer_type(tl.int8), bitcast=True)
        v13 = b_m_8.to(tl.int8)
        tl.store(v12, v13, mask=v7)
    return
