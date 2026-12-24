"""Reconstructed from merged.ttir for gc136.

Specialized to spec.json and physical grid (128, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 ce4b24c0b1893f437c88882d96d9412a2e88a626273c7b3850e408632256f602
"""
import triton
import triton.language as tl


@triton.jit
def softmax_fwd_kernel(
    x,
    p,
    D: tl.constexpr,
    B: tl.constexpr,
):
    b_x = tl.full((256,), float("-inf"), tl.float32)
    m_d = tl.full((256,), 256, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 8, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 8)
    lpInitial = tl.broadcast_to(lpBase, (8,))
    i_n = lpInitial + lpOffsets
    o_d = tl.arange(0, 256)
    m_d_0 = o_d < m_d
    lp1 = tl.broadcast_to(c256_i32, (8,))
    b_x_1 = i_n * lp1
    lp2 = tl.broadcast_to(x, (8,))
    b_x_2 = (lp2 + b_x_1)
    lp3 = tl.expand_dims(b_x_2, 1)
    b_x_3 = tl.broadcast_to(lp3, (8, 256))
    lp5 = tl.expand_dims(o_d, 0)
    lp4 = tl.broadcast_to(lp5, (8, 256))
    b_x_4 = (b_x_3 + lp4)
    lp7 = tl.expand_dims(m_d_0, 0)
    lp6 = tl.broadcast_to(lp7, (8, 256))
    lp9 = tl.expand_dims(b_x, 0)
    lp8 = tl.broadcast_to(lp9, (8, 256))
    b_x_5 = tl.load(b_x_4, mask=lp6, other=lp8)
    b_m = tl.max(b_x_5, axis=1)
    lp10 = tl.expand_dims(b_m, 1)
    b_x_6 = tl.broadcast_to(lp10, (8, 256))
    b_x_7 = b_x_5 - b_x_6
    b_x_8 = tl.exp(b_x_7)
    b_p = tl.sum(b_x_8, axis=1)
    lp11 = tl.expand_dims(b_p, 1)
    b_p_9 = tl.broadcast_to(lp11, (8, 256))
    b_p_10 = b_x_8 / b_p_9
    lp12 = tl.broadcast_to(p, (8,))
    v0 = (lp12 + b_x_1)
    lp13 = tl.expand_dims(v0, 1)
    v1 = tl.broadcast_to(lp13, (8, 256))
    lp15 = tl.expand_dims(o_d, 0)
    lp14 = tl.broadcast_to(lp15, (8, 256))
    v2 = (v1 + lp14)
    lp17 = tl.expand_dims(m_d_0, 0)
    lp16 = tl.broadcast_to(lp17, (8, 256))
    tl.store(v2, b_p_10, mask=lp16)
    return
