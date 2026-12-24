"""Reconstructed from merged.ttir for gc038.

Specialized to spec.json and physical grid (16, 32, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 029a46a568211c614c871f6fc93bb30a653b10bde9d2388761458a017a6be685
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def rotary_embedding_kernel(
    x,
    cos,
    sin,
    y,
    cu_seqlens,
    chunk_indices,
    seq_offsets,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    TR: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    IS_SEQLEN_OFFSETS_TENSOR: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    INTERLEAVED: tl.constexpr,
    CONJUGATE: tl.constexpr,
):
    c32_i32 = tl.full((), 32, tl.int32)
    c16_i32 = tl.full((), 16, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c1024_i32 = tl.full((), 1024, tl.int32)
    cst = tl.full((1, 32), 32, tl.int32)
    cst_0 = tl.full((1, 32), 0.000000e+00, tl.float32)
    cst_1 = tl.full((1, 32), 1.000000e+00, tl.float32)
    cst_2 = tl.full((32,), 32, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    v0 = tl.program_id(0)
    v1 = tl.program_id(1)
    lpPid = tl.program_id(2)
    lpFactor = tl.full((), 16, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 16)
    lp1 = tl.broadcast_to(lpBase, (16,))
    v2 = lp1 + lpOffsets
    x_3 = v1 * T
    x_4 = x_3 * c1024_i32
    x_5 = (x + x_4)
    lp2 = tl.broadcast_to(c64_i32, (16,))
    x_6 = v2 * lp2
    lp3 = tl.broadcast_to(x_5, (16,))
    x_7 = (lp3 + x_6)
    y_8 = (y + x_4)
    lp4 = tl.broadcast_to(y_8, (16,))
    y_9 = (lp4 + x_6)
    v3 = v0 >= T
    if v3:
        return
    else:
        o_cs = v0 + seq_offsets
        m_t = v0 >= c0_i32
        m_t_10 = v0 < T
        m_t_11 = m_t & m_t_10
        m_t_12 = o_cs >= c0_i32
        m_t_13 = m_t_11 & m_t_12
        m_t_14 = o_cs < c16_i32
        m_t_15 = m_t_13 & m_t_14
        o_r = tl.arange(0, 32)
        p_x = v0 * c16_i32
        p_x_16 = p_x * c64_i32
        lp5 = tl.broadcast_to(p_x_16, (16,))
        p_x_17 = (x_7 + lp5)
        p_x_18 = tl.expand_dims(o_r, 0)
        lp6 = tl.expand_dims(p_x_17, 1)
        lp7 = tl.expand_dims(lp6, 2)
        p_x_19 = tl.broadcast_to(lp7, (16, 1, 32))
        lp9 = tl.expand_dims(p_x_18, 0)
        lp8 = tl.broadcast_to(lp9, (16, 1, 32))
        p_x_20 = (p_x_19 + lp8)
        p_cos = o_cs * c32_i32
        p_cos_21 = tl.broadcast_to(p_cos, (1, 32))
        p_cos_22 = p_cos_21 + p_x_18
        p_cos_23 = tl.broadcast_to(cos, (1, 32))
        p_cos_24 = (p_cos_23 + p_cos_22)
        p_sin = tl.broadcast_to(sin, (1, 32))
        p_sin_25 = (p_sin + p_cos_22)
        mask = o_r < cst_2
        mask_26 = tl.expand_dims(mask, 0)
        mask_27 = tl.broadcast_to(m_t_15, (1, 32))
        mask_28 = mask_27 & mask_26
        b_cos = tl.load(p_cos_24, mask=mask_28, other=cst_1)
        b_sin = tl.load(p_sin_25, mask=mask_28, other=cst_0)
        lp11 = tl.expand_dims(mask_28, 0)
        lp10 = tl.broadcast_to(lp11, (16, 1, 32))
        lp13 = tl.expand_dims(cst_0, 0)
        lp12 = tl.broadcast_to(lp13, (16, 1, 32))
        b_x0 = tl.load(p_x_20, mask=lp10, other=lp12)
        lp15 = tl.expand_dims(cst, 0)
        lp14 = tl.broadcast_to(lp15, (16, 1, 32))
        b_x1 = (p_x_20 + lp14)
        lp17 = tl.expand_dims(mask_28, 0)
        lp16 = tl.broadcast_to(lp17, (16, 1, 32))
        lp19 = tl.expand_dims(cst_0, 0)
        lp18 = tl.broadcast_to(lp19, (16, 1, 32))
        b_x1_29 = tl.load(b_x1, mask=lp16, other=lp18)
        lp21 = tl.expand_dims(b_cos, 0)
        lp20 = tl.broadcast_to(lp21, (16, 1, 32))
        b_o0 = b_x0 * lp20
        lp23 = tl.expand_dims(b_sin, 0)
        lp22 = tl.broadcast_to(lp23, (16, 1, 32))
        b_o0_30 = b_x1_29 * lp22
        b_o0_31 = b_o0 - b_o0_30
        lp25 = tl.expand_dims(b_sin, 0)
        lp24 = tl.broadcast_to(lp25, (16, 1, 32))
        b_o1 = b_x0 * lp24
        lp27 = tl.expand_dims(b_cos, 0)
        lp26 = tl.broadcast_to(lp27, (16, 1, 32))
        b_o1_32 = b_x1_29 * lp26
        b_o1_33 = b_o1 + b_o1_32
        p_y = tl.broadcast_to(p_x_16, (1, 32))
        p_y_34 = p_y + p_x_18
        lp28 = tl.expand_dims(y_9, 1)
        lp29 = tl.expand_dims(lp28, 2)
        p_y_35 = tl.broadcast_to(lp29, (16, 1, 32))
        lp31 = tl.expand_dims(p_y_34, 0)
        lp30 = tl.broadcast_to(lp31, (16, 1, 32))
        p_y_36 = (p_y_35 + lp30)
        lp33 = tl.expand_dims(mask_28, 0)
        lp32 = tl.broadcast_to(lp33, (16, 1, 32))
        tl.store(p_y_36, b_o0_31, mask=lp32)
        lp35 = tl.expand_dims(cst, 0)
        lp34 = tl.broadcast_to(lp35, (16, 1, 32))
        v4 = (p_y_36 + lp34)
        lp37 = tl.expand_dims(mask_28, 0)
        lp36 = tl.broadcast_to(lp37, (16, 1, 32))
        tl.store(v4, b_o1_33, mask=lp36)
        return
