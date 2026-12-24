"""Reconstructed from merged.ttir for gc054.

Specialized to spec.json and physical grid (1, 8, 28).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 7f88acd0304884e327047aa872dbfd741ae4929a3730a34e1a268a7e24efe74b
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_abc_bwd_kernel_rcum_intra(
    s,
    z,
    ss,
    doo,
    T,
    S: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BS: tl.constexpr,
    NC: tl.constexpr,
):
    c0_i32 = tl.full((), 0, tl.int32)
    b_doo = tl.full((16, 16), 1.000000e+00, tl.float16)
    p_zn = tl.full((), 15, tl.int32)
    cst = tl.full((16, 256), 0.000000e+00, tl.float32)
    c1_i32 = tl.full((), 1, tl.int32)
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
    o_i = tl.arange(0, 16)
    p_s = v2 * T
    p_s_0 = p_s * c256_i32
    p_s_1 = (s + p_s_0)
    p_s_2 = v3 * c64_i32
    p_s_3 = v4 * c16_i32
    p_s_4 = p_s_2 + p_s_3
    p_s_5 = v0 * c64_i32
    p_s_6 = T.to(tl.int64)
    p_s_7 = tl.make_block_ptr(base=p_s_1, shape=(p_s_6, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_s_4, p_s_5), block_shape=(16, 256), order=(1, 0))
    p_zn_8 = (z + p_s_0)
    p_zn_9 = T * c256_i32
    p_zn_10 = p_s_4 + p_zn
    p_zn_11 = p_zn_10 * c256_i32
    p_zn_12 = p_zn_11 + p_s_5
    p_zn_13 = p_zn_9.to(tl.int64)
    p_zn_14 = tl.make_block_ptr(base=p_zn_8, shape=(p_zn_13,), strides=(c1_i64,), offsets=(p_zn_12,), block_shape=(256,), order=(0,))
    p_doo = (doo + p_s_0)
    p_doo_15 = tl.make_block_ptr(base=p_doo, shape=(p_s_6, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_s_4, p_s_5), block_shape=(16, 256), order=(1, 0))
    b_s = tl.load(p_s_7, boundary_check=(0, 1), padding_option='zero')
    b_zn = tl.load(p_zn_14, boundary_check=(0,), padding_option='zero')
    v5 = v4 + c1_i32
    p_ss = (ss + p_s_0)
    b_doo_16 = tl.expand_dims(b_zn, 0)
    b_doo_17 = tl.broadcast_to(b_doo_16, (16, 256))
    b_doo_32 = cst
    for i_j in tl.range(v5, c4_i32, c1_i32):
        p_z = i_j * c16_i32
        p_z_33 = p_s_2 + p_z
        p_z_34 = tl.make_block_ptr(base=p_zn_8, shape=(p_s_6, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_z_33, p_s_5), block_shape=(16, 256), order=(1, 0))
        p_ss_35 = tl.make_block_ptr(base=p_ss, shape=(p_s_6, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_z_33, p_s_5), block_shape=(16, 256), order=(1, 0))
        b_z = tl.load(p_z_34, boundary_check=(0, 1), padding_option='zero')
        b_ss = tl.load(p_ss_35, boundary_check=(0, 1), padding_option='zero')
        b_doo_36 = b_doo_17 - b_z
        b_doo_37 = tl.exp(b_doo_36)
        b_doo_38 = b_ss * b_doo_37
        b_doo_39 = b_doo_32 + b_doo_38
        b_doo_32 = b_doo_39
    b_doo_18 = b_doo_32
    b_doo_19 = tl.expand_dims(b_zn, 0)
    b_doo_20 = b_s.to(tl.float32)
    b_doo_21 = tl.broadcast_to(b_doo_19, (16, 256))
    b_doo_22 = b_doo_20 - b_doo_21
    b_doo_23 = tl.exp(b_doo_22)
    b_doo_24 = b_doo_18.to(tl.float16)
    b_doo_25 = tl.dot(b_doo, b_doo_24, acc=cst, input_precision="ieee", out_dtype=tl.float32)
    b_doo_26 = b_doo_23 * b_doo_25
    p_ss_27 = (ss + p_s_0)
    m_i = tl.expand_dims(o_i, 1)
    b_doo_32__r1 = b_doo_26
    for j in tl.range(c0_i32, c16_i32, c1_i32):
        p_z__r1 = p_s_4 + j
        p_z_33__r1 = p_z__r1 * c256_i32
        p_z_34__r1 = p_z_33__r1 + p_s_5
        p_z_35 = tl.make_block_ptr(base=p_zn_8, shape=(p_zn_13,), strides=(c1_i64,), offsets=(p_z_34__r1,), block_shape=(256,), order=(0,))
        p_ss_36 = tl.make_block_ptr(base=p_ss_27, shape=(p_zn_13,), strides=(c1_i64,), offsets=(p_z_34__r1,), block_shape=(256,), order=(0,))
        b_z__r1 = tl.load(p_z_35, boundary_check=(0,), padding_option='zero')
        b_ss__r1 = tl.load(p_ss_36, boundary_check=(0,), padding_option='zero')
        m_i_37 = tl.broadcast_to(j, (16, 1))
        m_i_38 = m_i <= m_i_37
        b_doo_39__r1 = tl.expand_dims(b_z__r1, 0)
        b_doo_40 = tl.broadcast_to(b_doo_39__r1, (16, 256))
        b_doo_41 = b_doo_20 - b_doo_40
        b_doo_42 = tl.exp(b_doo_41)
        b_doo_43 = tl.expand_dims(b_ss__r1, 0)
        b_doo_44 = tl.broadcast_to(b_doo_43, (16, 256))
        b_doo_45 = b_doo_42 * b_doo_44
        b_doo_46 = tl.broadcast_to(m_i_38, (16, 256))
        b_doo_47 = tl.where(b_doo_46, b_doo_45, cst)
        b_doo_48 = b_doo_32__r1 + b_doo_47
        b_doo_32__r1 = b_doo_48
    b_doo_28 = b_doo_32__r1
    b_doo_29 = tl.load(p_doo_15, boundary_check=(0, 1), padding_option='zero')
    b_doo_30 = b_doo_29.to(tl.float32)
    b_doo_31 = b_doo_28 + b_doo_30
    v6 = b_doo_31.to(tl.float16)
    tl.store(p_doo_15, v6, boundary_check=(0, 1))
    return
