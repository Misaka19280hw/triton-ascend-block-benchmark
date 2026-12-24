"""Reconstructed from merged.ttir for gc116.

Specialized to spec.json and physical grid (1, 64, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 2697ab6810fa0bffb1fbdb63e1aaf62d71aa42858518a6f83b93dd9753378eb5
"""
import triton
import triton.language as tl


@triton.jit
def k_update_bwd_kernel_long(
    grad_out,
    k,
    a,
    ka,
    dk,
    da,
    dka,
    cu_seqlens,
    chunk_indices,
    T,
    D,
    BD: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    cst = tl.full((64,), 0.000000e+00, tl.float16)
    c1_i32 = tl.full((), 1, tl.int32)
    cst_0 = tl.full((64,), 1.000000e+00, tl.float32)
    c64_i32 = tl.full((), 64, tl.int32)
    v0 = tl.program_id(0)
    v1 = tl.program_id(1)
    lpPid = tl.program_id(2)
    lpFactor = tl.full((), 8, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 8)
    lp1 = tl.broadcast_to(lpBase, (8,))
    v2 = lp1 + lpOffsets
    lp2 = tl.broadcast_to(T, (8,))
    bos = v2 * lp2
    t_start = v1 * c64_i32
    t_end = t_start + c64_i32
    t_end_1 = tl.minimum(t_end, T)
    o_d = v0 * c64_i32
    o_d_2 = tl.arange(0, 64)
    o_d_3 = tl.broadcast_to(o_d, (64,))
    o_d_4 = o_d_3 + o_d_2
    m_d = tl.broadcast_to(D, (64,))
    m_d_5 = o_d_4 < m_d
    b_go = tl.broadcast_to(grad_out, (64,))
    b_k = tl.broadcast_to(k, (64,))
    b_a = tl.broadcast_to(a, (64,))
    b_ka = tl.broadcast_to(ka, (64,))
    b_ka_6 = (b_ka + o_d_4)
    v3 = tl.broadcast_to(dk, (64,))
    v4 = tl.broadcast_to(da, (64,))
    v5 = tl.broadcast_to(dka, (64,))
    for t in tl.range(t_start, t_end_1, c1_i32):
        lp3 = tl.broadcast_to(t, (8,))
        global_t = bos + lp3
        lp4 = tl.broadcast_to(D, (8,))
        off = global_t * lp4
        lp5 = tl.expand_dims(off, 1)
        off_7 = tl.broadcast_to(lp5, (8, 64))
        lp7 = tl.expand_dims(o_d_4, 0)
        lp6 = tl.broadcast_to(lp7, (8, 64))
        off_8 = off_7 + lp6
        lp9 = tl.expand_dims(b_go, 0)
        lp8 = tl.broadcast_to(lp9, (8, 64))
        b_go_9 = (lp8 + off_8)
        lp11 = tl.expand_dims(m_d_5, 0)
        lp10 = tl.broadcast_to(lp11, (8, 64))
        lp13 = tl.expand_dims(cst, 0)
        lp12 = tl.broadcast_to(lp13, (8, 64))
        b_go_10 = tl.load(b_go_9, mask=lp10, other=lp12)
        b_go_11 = b_go_10.to(tl.float32)
        lp15 = tl.expand_dims(b_k, 0)
        lp14 = tl.broadcast_to(lp15, (8, 64))
        b_k_12 = (lp14 + off_8)
        lp17 = tl.expand_dims(m_d_5, 0)
        lp16 = tl.broadcast_to(lp17, (8, 64))
        lp19 = tl.expand_dims(cst, 0)
        lp18 = tl.broadcast_to(lp19, (8, 64))
        b_k_13 = tl.load(b_k_12, mask=lp16, other=lp18)
        b_k_14 = b_k_13.to(tl.float32)
        lp21 = tl.expand_dims(b_a, 0)
        lp20 = tl.broadcast_to(lp21, (8, 64))
        b_a_15 = (lp20 + off_8)
        lp23 = tl.expand_dims(m_d_5, 0)
        lp22 = tl.broadcast_to(lp23, (8, 64))
        lp25 = tl.expand_dims(cst, 0)
        lp24 = tl.broadcast_to(lp25, (8, 64))
        b_a_16 = tl.load(b_a_15, mask=lp22, other=lp24)
        b_a_17 = b_a_16.to(tl.float32)
        b_ka_18 = tl.load(b_ka_6, mask=m_d_5, other=cst, eviction_policy='evict_last')
        b_ka_19 = b_ka_18.to(tl.float32)
        lp27 = tl.expand_dims(v3, 0)
        lp26 = tl.broadcast_to(lp27, (8, 64))
        v6 = (lp26 + off_8)
        lp29 = tl.expand_dims(cst_0, 0)
        lp28 = tl.broadcast_to(lp29, (8, 64))
        v7 = b_a_17 - lp28
        lp31 = tl.expand_dims(b_ka_19, 0)
        lp30 = tl.broadcast_to(lp31, (8, 64))
        v8 = v7 * lp30
        lp33 = tl.expand_dims(cst_0, 0)
        lp32 = tl.broadcast_to(lp33, (8, 64))
        v9 = v8 + lp32
        v10 = b_go_11 * v9
        v11 = v10.to(tl.float16)
        lp35 = tl.expand_dims(m_d_5, 0)
        lp34 = tl.broadcast_to(lp35, (8, 64))
        tl.store(v6, v11, mask=lp34)
        lp37 = tl.expand_dims(v4, 0)
        lp36 = tl.broadcast_to(lp37, (8, 64))
        v12 = (lp36 + off_8)
        v13 = b_go_11 * b_k_14
        lp39 = tl.expand_dims(b_ka_19, 0)
        lp38 = tl.broadcast_to(lp39, (8, 64))
        v14 = v13 * lp38
        v15 = v14.to(tl.float16)
        lp41 = tl.expand_dims(m_d_5, 0)
        lp40 = tl.broadcast_to(lp41, (8, 64))
        tl.store(v12, v15, mask=lp40)
        lp43 = tl.expand_dims(v5, 0)
        lp42 = tl.broadcast_to(lp43, (8, 64))
        v16 = (lp42 + off_8)
        v17 = v13 * v7
        lp45 = tl.expand_dims(m_d_5, 0)
        lp44 = tl.broadcast_to(lp45, (8, 64))
        tl.store(v16, v17, mask=lp44)
    return
