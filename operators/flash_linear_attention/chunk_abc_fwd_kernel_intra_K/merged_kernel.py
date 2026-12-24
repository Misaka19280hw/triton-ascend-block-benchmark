"""Reconstructed from merged.ttir for gc055.

Specialized to spec.json and physical grid (1, 8, 28).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 5766fd5617c92728a7543c508b6599ac1772175572ac584a15f7ac0736616c5a
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_abc_fwd_kernel_intra_K(
    v,
    z,
    o,
    A,
    T,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BV: tl.constexpr,
    NC: tl.constexpr,
):
    cst = tl.full((16,), 0.000000e+00, tl.float16)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    o_A = tl.full((16,), 64, tl.int32)
    cst_0 = tl.full((16, 256), 0.000000e+00, tl.float32)
    c64_i64 = tl.full((), 64, tl.int64)
    c1_i64 = tl.full((), 1, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    c16_i32 = tl.full((), 16, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 4, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v1 // c4_i32
    v4 = v1 % c4_i32
    p_z = v2 * T
    p_z_1 = p_z * c256_i32
    p_z_2 = (z + p_z_1)
    p_z_3 = v3 * c64_i32
    p_z_4 = v4 * c16_i32
    p_z_5 = p_z_3 + p_z_4
    p_z_6 = v0 * c64_i32
    p_z_7 = T.to(tl.int64)
    p_z_8 = tl.make_block_ptr(base=p_z_2, shape=(p_z_7, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_z_5, p_z_6), block_shape=(16, 256), order=(1, 0))
    p_zn = T * c256_i32
    p_zn_9 = p_z_5 * c256_i32
    p_zn_10 = p_zn_9 + p_z_6
    p_zn_11 = p_zn.to(tl.int64)
    p_zn_12 = tl.make_block_ptr(base=p_z_2, shape=(p_zn_11,), strides=(c1_i64,), offsets=(p_zn_10,), block_shape=(256,), order=(0,))
    b_zn = tl.load(p_zn_12, boundary_check=(0,), padding_option='zero')
    p_A = p_z * c64_i32
    p_A_13 = (A + p_A)
    p_v = (v + p_z_1)
    b_o = tl.expand_dims(b_zn, 0)
    b_o_14 = tl.broadcast_to(b_o, (16, 256))
    b_o_34 = cst_0
    for i_j in tl.range(c0_i32, v4, c1_i32):
        p_A_35 = i_j * c16_i32
        p_A_36 = tl.make_block_ptr(base=p_A_13, shape=(p_z_7, c64_i64), strides=(c64_i64, c1_i64), offsets=(p_z_5, p_A_35), block_shape=(16, 16), order=(1, 0))
        p_v_37 = p_z_3 + p_A_35
        p_v_38 = tl.make_block_ptr(base=p_v, shape=(p_z_7, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_v_37, p_z_6), block_shape=(16, 256), order=(1, 0))
        b_v = tl.load(p_v_38, boundary_check=(0, 1), padding_option='zero')
        b_A_39 = tl.load(p_A_36, boundary_check=(0, 1), padding_option='zero')
        b_o_40 = b_v.to(tl.float32)
        b_o_41 = b_o_40 - b_o_14
        b_o_42 = tl.exp(b_o_41)
        b_o_43 = b_o_42.to(tl.float16)
        b_o_44 = tl.dot(b_A_39, b_o_43, acc=b_o_34, input_precision="ieee", out_dtype=tl.float32)
        b_o_34 = b_o_44
    b_o_15 = b_o_34
    b_z = tl.load(p_z_8, boundary_check=(0, 1), padding_option='zero')
    b_o_16 = tl.expand_dims(b_zn, 0)
    b_o_17 = tl.broadcast_to(b_o_16, (16, 256))
    b_o_18 = b_o_17 - b_z
    b_o_19 = tl.exp(b_o_18)
    b_o_20 = b_o_15 * b_o_19
    o_i = tl.arange(0, 16)
    o_A_21 = p_z * c64_i32
    o_A_22 = tl.broadcast_to(p_z_5, (16,))
    o_A_23 = o_A_22 + o_i
    o_A_24 = o_A_23 * o_A
    o_A_25 = tl.broadcast_to(o_A_21, (16,))
    o_A_26 = o_A_25 + o_A_24
    o_A_27 = tl.broadcast_to(p_z_4, (16,))
    o_A_28 = o_A_26 + o_A_27
    m_A = tl.broadcast_to(T, (16,))
    m_A_29 = o_A_23 < m_A
    p_v_30 = (v + p_z_1)
    b_A = tl.broadcast_to(A, (16,))
    b_A_31 = (b_A + o_A_28)
    m_i = tl.expand_dims(o_i, 1)
    b_o_34__r1 = b_o_20
    for j in tl.range(c0_i32, c16_i32, c1_i32):
        p_v_35 = p_z_5 + j
        p_v_36 = p_v_35 * c256_i32
        p_v_37__r1 = p_v_36 + p_z_6
        p_v_38__r1 = tl.make_block_ptr(base=p_v_30, shape=(p_zn_11,), strides=(c1_i64,), offsets=(p_v_37__r1,), block_shape=(256,), order=(0,))
        b_A_39__r1 = tl.broadcast_to(j, (16,))
        b_A_40 = (b_A_31 + b_A_39__r1)
        b_A_41 = tl.load(b_A_40, mask=m_A_29, other=cst)
        b_v__r1 = tl.load(p_v_38__r1, boundary_check=(0,), padding_option='zero')
        b_v_42 = b_v__r1.to(tl.float32)
        m_i_43 = tl.broadcast_to(j, (16, 1))
        m_i_44 = m_i >= m_i_43
        b_o_45 = tl.expand_dims(b_A_41, 1)
        b_o_46 = tl.expand_dims(b_v_42, 0)
        b_o_47 = tl.broadcast_to(b_o_46, (16, 256))
        b_o_48 = b_o_47 - b_z
        b_o_49 = tl.exp(b_o_48)
        b_o_50 = b_o_45.to(tl.float32)
        b_o_51 = tl.broadcast_to(b_o_50, (16, 256))
        b_o_52 = b_o_51 * b_o_49
        b_o_53 = tl.broadcast_to(m_i_44, (16, 256))
        b_o_54 = tl.where(b_o_53, b_o_52, cst_0)
        b_o_55 = b_o_34__r1 + b_o_54
        b_o_34__r1 = b_o_55
    b_o_32 = b_o_34__r1
    p_o = (o + p_z_1)
    p_o_33 = tl.make_block_ptr(base=p_o, shape=(p_z_7, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_z_5, p_z_6), block_shape=(16, 256), order=(1, 0))
    v5 = b_o_32.to(tl.float16)
    tl.store(p_o_33, v5, boundary_check=(0, 1))
    return
