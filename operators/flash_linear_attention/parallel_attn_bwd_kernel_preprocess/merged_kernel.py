"""Reconstructed from merged.ttir for gc057.

Specialized to spec.json and physical grid (3072, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 d414688501bb946ecb7acf0482d63c4af59292ec673e154be66e2b120b7ae143
"""
import triton
import triton.language as tl


@triton.jit
def parallel_attn_bwd_kernel_preprocess(
    o,
    do,
    delta,
    B: tl.constexpr,
    V: tl.constexpr,
):
    cst = tl.full((64,), 0.000000e+00, tl.float16)
    m_d = tl.full((64,), 60, tl.int32)
    c60_i32 = tl.full((), 60, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 32, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 32)
    lpInitial = tl.broadcast_to(lpBase, (32,))
    i_n = lpInitial + lpOffsets
    o_d = tl.arange(0, 64)
    m_d_0 = o_d < m_d
    lp1 = tl.broadcast_to(c60_i32, (32,))
    b_o = i_n * lp1
    lp2 = tl.broadcast_to(o, (32,))
    b_o_1 = (lp2 + b_o)
    lp3 = tl.expand_dims(b_o_1, 1)
    b_o_2 = tl.broadcast_to(lp3, (32, 64))
    lp5 = tl.expand_dims(o_d, 0)
    lp4 = tl.broadcast_to(lp5, (32, 64))
    b_o_3 = (b_o_2 + lp4)
    lp7 = tl.expand_dims(m_d_0, 0)
    lp6 = tl.broadcast_to(lp7, (32, 64))
    lp9 = tl.expand_dims(cst, 0)
    lp8 = tl.broadcast_to(lp9, (32, 64))
    b_o_4 = tl.load(b_o_3, mask=lp6, other=lp8)
    lp10 = tl.broadcast_to(do, (32,))
    b_do = (lp10 + b_o)
    lp11 = tl.expand_dims(b_do, 1)
    b_do_5 = tl.broadcast_to(lp11, (32, 64))
    lp13 = tl.expand_dims(o_d, 0)
    lp12 = tl.broadcast_to(lp13, (32, 64))
    b_do_6 = (b_do_5 + lp12)
    lp15 = tl.expand_dims(m_d_0, 0)
    lp14 = tl.broadcast_to(lp15, (32, 64))
    lp17 = tl.expand_dims(cst, 0)
    lp16 = tl.broadcast_to(lp17, (32, 64))
    b_do_7 = tl.load(b_do_6, mask=lp14, other=lp16)
    b_do_8 = b_do_7.to(tl.float32)
    b_delta = b_o_4.to(tl.float32)
    b_delta_9 = b_delta * b_do_8
    b_delta_10 = tl.reshape(b_delta_9, (32, 64), can_reorder=True)
    b_delta_11 = tl.sum(b_delta_10, axis=1)
    lp18 = tl.broadcast_to(delta, (32,))
    v0 = (lp18 + i_n)
    tl.store(v0, b_delta_11)
    return
