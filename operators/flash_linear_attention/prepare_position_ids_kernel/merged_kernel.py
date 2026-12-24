"""Reconstructed from merged.ttir for gc129.

Specialized to spec.json and physical grid (56, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 7d39ec2320393c2340100f247f2b656d793412accb4986f3483f078cb3735dd9
"""
import triton
import triton.language as tl


@triton.jit
def prepare_position_ids_kernel(
    y,
    cu_seqlens,
    B: tl.constexpr,
):
    c127_i32 = tl.full((), 127, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 16, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 16)
    lp1 = tl.broadcast_to(lpBase, (16,))
    i_n = lp1 + lpOffsets
    lp2 = tl.broadcast_to(cu_seqlens, (16,))
    v0 = (lp2 + i_n)
    v1 = tl.load(v0)
    v2 = v1.to(tl.int32)
    lp3 = tl.broadcast_to(c1_i32, (16,))
    v3 = (v0 + lp3)
    v4 = tl.load(v3)
    v5 = v4.to(tl.int32)
    T = v5 - v2
    o = tl.arange(0, 128)
    lp4 = tl.broadcast_to(c127_i32, (16,))
    v6 = T + lp4
    lp5 = tl.broadcast_to(c128_i32, (16,))
    v7 = v6 // lp5
    lp6 = tl.broadcast_to(c128_i32, (16,))
    v8 = v7 * lp6
    lp7 = tl.broadcast_to(y, (16,))
    v9 = (lp7 + v2)
    lp8 = tl.expand_dims(v9, 1)
    v10 = tl.broadcast_to(lp8, (16, 128))
    lp9 = tl.expand_dims(T, 1)
    v11 = tl.broadcast_to(lp9, (16, 128))
    groupBound = tl.max(v8, axis=0)
    for i in tl.range(c0_i32, groupBound, c128_i32):
        o_i = tl.broadcast_to(i, (128,))
        o_i_0 = o + o_i
        lp11 = tl.expand_dims(o_i_0, 0)
        lp10 = tl.broadcast_to(lp11, (16, 128))
        v12 = (v10 + lp10)
        lp13 = tl.expand_dims(o_i_0, 0)
        lp12 = tl.broadcast_to(lp13, (16, 128))
        v13 = lp12 < v11
        lp15 = tl.expand_dims(o_i_0, 0)
        lp14 = tl.broadcast_to(lp15, (16, 128))
        tl.store(v12, lp14, mask=v13)
    return
