"""Reconstructed from merged.ttir for gc140.

Specialized to spec.json and physical grid (8, 14, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 a6a85257e11c6102c39b707e62b9ea328c84b25b08979d6dcc7658fd63b05497
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def solve_tril_16x16_kernel(
    A,
    Ai,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    USE_TMA: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    DOT_PRECISION: tl.constexpr,
):
    c512_i32 = tl.full((), 512, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c2_i32 = tl.full((), 2, tl.int32)
    cst = tl.full((32, 16), 0.000000e+00, tl.float32)
    cst_0 = tl.full((16, 32, 16), 0.000000e+00, tl.float32)
    c0_i32 = tl.full((), 0, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c512_i64 = tl.full((), 512, tl.int64)
    c16_i64 = tl.full((), 16, tl.int64)
    c16_i32 = tl.full((), 16, tl.int32)
    c32_i32 = tl.full((), 32, tl.int32)
    v0 = tl.program_id(0)
    headpid = tl.program_id(1)
    group = tl.full((), 32, tl.int32)
    width = tl.full((), 512, tl.int64)
    headcols = tl.arange(0, 512)
    v1 = headpid * group
    v2 = v1 // c32_i32
    v3 = v1 % c32_i32
    v4 = v2 * T
    o_i = tl.arange(0, 16)
    m_A = tl.expand_dims(o_i, 1)
    m_A_1 = tl.expand_dims(o_i, 0)
    m_A_2 = tl.broadcast_to(m_A, (16, 16))
    m_A_3 = tl.broadcast_to(m_A_1, (16, 16))
    m_A_4 = m_A_2 > m_A_3
    m_I = m_A_2 == m_A_3
    A_5 = v4 * c32_i32
    A_6 = A_5 + v3
    A_7 = A_6 * c16_i32
    A_8 = (A + A_7)
    Ai_9 = (Ai + A_7)
    offset = v0 * c16_i32
    offset_10 = offset % c16_i32
    p_A = T.to(tl.int64)
    p_A_11 = tl.make_block_ptr(base=A_8, shape=(p_A, width), strides=(c512_i64, c1_i64), offsets=(offset, offset_10), block_shape=(16, 512), order=(1, 0))
    flatA = tl.load(p_A_11, boundary_check=(0, 1), padding_option='zero')
    b_A = tl.reshape(flatA, (16, 32, 16))
    m_A_4u = tl.expand_dims(m_A_4, 1)
    m_A_4g = tl.broadcast_to(m_A_4u, (16, 32, 16))
    b_A_12 = tl.where(m_A_4g, b_A, cst_0)
    b_A_13 = cst_0 - b_A_12
    v5 = T - offset
    v6 = tl.minimum(v5, c16_i32)
    b_a = tl.broadcast_to(offset_10, (512,))
    b_A_17 = b_A_13
    for i in tl.range(c2_i32, v6, c1_i32):
        b_a_18 = offset + i
        b_a_19 = b_a_18 * c512_i32
        b_a_20 = (A_8 + b_a_19)
        b_a_21 = tl.broadcast_to(b_a_20, (512,))
        b_a_22 = (b_a_21 + headcols)
        b_a_23 = (b_a_22 + b_a)
        flatRow = tl.load(b_a_23)
        b_a_24 = tl.reshape(flatRow, (32, 16))
        b_a_25 = cst - b_a_24
        b_a_26 = tl.broadcast_to(i, (16,))
        b_a_27 = o_i < b_a_26
        b_a_27u = tl.expand_dims(b_a_27, 0)
        b_a_27g = tl.broadcast_to(b_a_27u, (32, 16))
        b_a_28 = tl.where(b_a_27g, b_a_25, cst)
        b_a_29 = tl.expand_dims(b_a_28, 2)
        rowAxis = tl.permute(b_a_29, (1, 0, 2))
        b_a_30 = tl.broadcast_to(rowAxis, (16, 32, 16))
        b_a_31 = b_a_30 * b_A_17
        b_a_32 = tl.sum(b_a_31, axis=0)
        b_a_33 = b_a_28 + b_a_32
        b_A_34 = o_i == b_a_26
        b_A_35 = tl.expand_dims(b_A_34, 1)
        b_A_36 = tl.expand_dims(b_a_33, 0)
        b_A_37 = tl.broadcast_to(b_A_36, (16, 32, 16))
        maskRow = tl.expand_dims(b_A_35, 1)
        b_A_38 = tl.broadcast_to(maskRow, (16, 32, 16))
        b_A_39 = tl.where(b_A_38, b_A_37, b_A_17)
        b_A_17 = b_A_39
    b_A_14 = b_A_17
    m_Iu = tl.expand_dims(m_I, 1)
    m_Ig = tl.broadcast_to(m_Iu, (16, 32, 16))
    b_A_15 = m_Ig.to(tl.float32)
    b_A_16 = b_A_14 + b_A_15
    p_Ai = tl.make_block_ptr(base=Ai_9, shape=(p_A, width), strides=(c512_i64, c1_i64), offsets=(offset, c0_i32), block_shape=(16, 512), order=(1, 0))
    flatOut = tl.reshape(b_A_16, (16, 512))
    tl.store(p_Ai, flatOut, boundary_check=(0, 1))
    return
