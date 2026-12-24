"""Reconstructed from merged.ttir for gc022.

Specialized to spec.json and physical grid (512, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 bc9d16e4bd6327c611ec46d0af5042cc0cdf9d382c98fcd357151271de0b32b7
"""
import triton
import triton.language as tl


@triton.jit
def elementwise_mul_kernel(
    x,
    g,
    N: tl.constexpr,
    B: tl.constexpr,
):
    cst = tl.full((512,), 262144, tl.int64)
    b_x = tl.full((512,), 0.000000e+00, tl.float32)
    o_x = tl.full((), 128, tl.int64)
    adjRoot = tl.program_id(0)
    adjFactor = tl.full((), 4, tl.int32)
    i_x = adjRoot * adjFactor
    i_x_0 = i_x.to(tl.int64)
    o_x_1 = i_x_0 * o_x
    o_x_2 = tl.arange(0, 512)
    o_x_3 = o_x_2.to(tl.int64)
    o_x_4 = tl.broadcast_to(o_x_1, (512,))
    o_x_5 = o_x_4 + o_x_3
    b_g = tl.load(g)
    b_x_6 = o_x_5 < cst
    b_x_7 = tl.broadcast_to(x, (512,))
    b_x_8 = (b_x_7 + o_x_5)
    b_x_9 = tl.load(b_x_8, mask=b_x_6, other=b_x)
    v0 = tl.broadcast_to(b_g, (512,))
    v1 = b_x_9 * v0
    tl.store(b_x_8, v1, mask=b_x_6)
    return
