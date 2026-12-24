"""Reconstructed from merged.ttir for gc137.

Specialized to spec.json and physical grid (128, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 fee6604c354b158b389bf3f58b095ff78fd4b0a014ccae94cc3ec55f75faacb1
"""
import triton
import triton.language as tl


@triton.jit
def softmax_bwd_kernel(
    p,
    dp,
    ds,
    D: tl.constexpr,
    B: tl.constexpr,
):
    cst = tl.full((256,), 0.000000e+00, tl.float32)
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
    b_p = i_n * lp1
    lp2 = tl.broadcast_to(p, (8,))
    b_p_1 = (lp2 + b_p)
    lp3 = tl.expand_dims(b_p_1, 1)
    b_p_2 = tl.broadcast_to(lp3, (8, 256))
    lp5 = tl.expand_dims(o_d, 0)
    lp4 = tl.broadcast_to(lp5, (8, 256))
    b_p_3 = (b_p_2 + lp4)
    lp7 = tl.expand_dims(m_d_0, 0)
    lp6 = tl.broadcast_to(lp7, (8, 256))
    lp9 = tl.expand_dims(cst, 0)
    lp8 = tl.broadcast_to(lp9, (8, 256))
    b_p_4 = tl.load(b_p_3, mask=lp6, other=lp8)
    lp10 = tl.broadcast_to(dp, (8,))
    b_dp = (lp10 + b_p)
    lp11 = tl.expand_dims(b_dp, 1)
    b_dp_5 = tl.broadcast_to(lp11, (8, 256))
    lp13 = tl.expand_dims(o_d, 0)
    lp12 = tl.broadcast_to(lp13, (8, 256))
    b_dp_6 = (b_dp_5 + lp12)
    lp15 = tl.expand_dims(m_d_0, 0)
    lp14 = tl.broadcast_to(lp15, (8, 256))
    lp17 = tl.expand_dims(cst, 0)
    lp16 = tl.broadcast_to(lp17, (8, 256))
    b_dp_7 = tl.load(b_dp_6, mask=lp14, other=lp16)
    b_pp = b_p_4 * b_dp_7
    b_pp_8 = tl.sum(b_pp, axis=1)
    lp18 = tl.expand_dims(b_pp_8, 1)
    b_ds = tl.broadcast_to(lp18, (8, 256))
    b_ds_9 = b_p_4 * b_ds
    b_ds_10 = b_pp - b_ds_9
    lp19 = tl.broadcast_to(ds, (8,))
    v0 = (lp19 + b_p)
    lp20 = tl.expand_dims(v0, 1)
    v1 = tl.broadcast_to(lp20, (8, 256))
    lp22 = tl.expand_dims(o_d, 0)
    lp21 = tl.broadcast_to(lp22, (8, 256))
    v2 = (v1 + lp21)
    lp24 = tl.expand_dims(m_d_0, 0)
    lp23 = tl.broadcast_to(lp24, (8, 256))
    tl.store(v2, b_ds_10, mask=lp23)
    return
