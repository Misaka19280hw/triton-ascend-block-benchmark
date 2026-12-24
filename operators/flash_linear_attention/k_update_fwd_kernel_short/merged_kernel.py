"""Reconstructed from merged.ttir for gc117.

Specialized to spec.json and physical grid (112, 2, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 e6b5d5b46f4d24d5f2597bd90807dca791fc50c62609185e0dd5f3d48b5f907d
"""
import triton
import triton.language as tl


@triton.jit
def k_update_fwd_kernel_short(
    k,
    a,
    ka,
    out,
    cu_seqlens,
    T,
    D,
    BD: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    cst = tl.full((128,), 1.000000e+00, tl.float32)
    cst_0 = tl.full((128,), 0.000000e+00, tl.float32)
    v0 = tl.program_id(0)
    lpPid = tl.program_id(1)
    lpFactor = tl.full((), 16, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 16)
    lpInitial = tl.broadcast_to(lpBase, (16,))
    v1 = lpInitial + lpOffsets
    offset = v0 * T
    offset_1 = offset * D
    lp1 = tl.broadcast_to(D, (16,))
    offset_2 = v1 * lp1
    lp2 = tl.broadcast_to(offset_1, (16,))
    offset_3 = lp2 + offset_2
    o_d = tl.arange(0, 128)
    m_d = tl.broadcast_to(D, (128,))
    m_d_4 = o_d < m_d
    lp3 = tl.expand_dims(offset_3, 1)
    off = tl.broadcast_to(lp3, (16, 128))
    lp5 = tl.expand_dims(o_d, 0)
    lp4 = tl.broadcast_to(lp5, (16, 128))
    off_5 = off + lp4
    b_k = tl.broadcast_to(k, (128,))
    lp7 = tl.expand_dims(b_k, 0)
    lp6 = tl.broadcast_to(lp7, (16, 128))
    b_k_6 = (lp6 + off_5)
    lp9 = tl.expand_dims(m_d_4, 0)
    lp8 = tl.broadcast_to(lp9, (16, 128))
    lp11 = tl.expand_dims(cst_0, 0)
    lp10 = tl.broadcast_to(lp11, (16, 128))
    b_k_7 = tl.load(b_k_6, mask=lp8, other=lp10)
    b_a = tl.broadcast_to(a, (128,))
    lp13 = tl.expand_dims(b_a, 0)
    lp12 = tl.broadcast_to(lp13, (16, 128))
    b_a_8 = (lp12 + off_5)
    lp15 = tl.expand_dims(m_d_4, 0)
    lp14 = tl.broadcast_to(lp15, (16, 128))
    lp17 = tl.expand_dims(cst_0, 0)
    lp16 = tl.broadcast_to(lp17, (16, 128))
    b_a_9 = tl.load(b_a_8, mask=lp14, other=lp16)
    b_ka = tl.broadcast_to(ka, (128,))
    b_ka_10 = (b_ka + o_d)
    b_ka_11 = tl.load(b_ka_10, mask=m_d_4, other=cst_0, eviction_policy='evict_last')
    lp19 = tl.expand_dims(cst, 0)
    lp18 = tl.broadcast_to(lp19, (16, 128))
    out_val = b_a_9 - lp18
    lp21 = tl.expand_dims(b_ka_11, 0)
    lp20 = tl.broadcast_to(lp21, (16, 128))
    out_val_12 = out_val * lp20
    lp23 = tl.expand_dims(cst, 0)
    lp22 = tl.broadcast_to(lp23, (16, 128))
    out_val_13 = out_val_12 + lp22
    out_val_14 = b_k_7 * out_val_13
    v2 = tl.broadcast_to(out, (128,))
    lp25 = tl.expand_dims(v2, 0)
    lp24 = tl.broadcast_to(lp25, (16, 128))
    v3 = (lp24 + off_5)
    lp27 = tl.expand_dims(m_d_4, 0)
    lp26 = tl.broadcast_to(lp27, (16, 128))
    tl.store(v3, out_val_14, mask=lp26)
    return
