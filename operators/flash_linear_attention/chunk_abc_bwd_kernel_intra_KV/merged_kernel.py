"""Reconstructed from merged.ttir for gc052.

Specialized to spec.json and physical grid (1, 8, 28).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 6054ceb4615c7f2b3f212f7849c8b3ac1fc84edaab4531a08c8d9af3a4db58c0
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_abc_bwd_kernel_intra_KV(
    v,
    z,
    A,
    do,
    dv,
    T,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BV: tl.constexpr,
    NC: tl.constexpr,
):
    c0_i32 = tl.full((), 0, tl.int32)
    p_zn = tl.full((), 15, tl.int32)
    cst = tl.full((16, 256), 0.000000e+00, tl.float32)
    c64_i64 = tl.full((), 64, tl.int64)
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
    p_v = v2 * T
    p_v_0 = p_v * c256_i32
    p_v_1 = (v + p_v_0)
    p_v_2 = v3 * c64_i32
    p_v_3 = v4 * c16_i32
    p_v_4 = p_v_2 + p_v_3
    p_v_5 = v0 * c64_i32
    p_v_6 = T.to(tl.int64)
    p_v_7 = tl.make_block_ptr(base=p_v_1, shape=(p_v_6, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_v_4, p_v_5), block_shape=(16, 256), order=(1, 0))
    p_zn_8 = (z + p_v_0)
    p_zn_9 = T * c256_i32
    p_zn_10 = p_v_4 + p_zn
    p_zn_11 = p_zn_10 * c256_i32
    p_zn_12 = p_zn_11 + p_v_5
    p_zn_13 = p_zn_9.to(tl.int64)
    p_zn_14 = tl.make_block_ptr(base=p_zn_8, shape=(p_zn_13,), strides=(c1_i64,), offsets=(p_zn_12,), block_shape=(256,), order=(0,))
    b_zn = tl.load(p_zn_14, boundary_check=(0,), padding_option='zero')
    b_v = tl.load(p_v_7, boundary_check=(0, 1), padding_option='zero')
    v5 = v4 + c1_i32
    p_A = p_v * c64_i32
    p_A_15 = (A + p_A)
    p_do = (do + p_v_0)
    b_do = tl.expand_dims(b_zn, 0)
    b_do_16 = tl.broadcast_to(b_do, (16, 256))
    b_dv_30 = cst
    for i_j in tl.range(v5, c4_i32, c1_i32):
        p_z = i_j * c16_i32
        p_z_31 = p_v_2 + p_z
        p_z_32 = tl.make_block_ptr(base=p_zn_8, shape=(p_v_6, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_z_31, p_v_5), block_shape=(16, 256), order=(1, 0))
        p_A_33 = tl.make_block_ptr(base=p_A_15, shape=(c64_i64, p_v_6), strides=(c1_i64, c64_i64), offsets=(p_v_3, p_z_31), block_shape=(16, 16), order=(0, 1))
        p_do_34 = tl.make_block_ptr(base=p_do, shape=(p_v_6, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_z_31, p_v_5), block_shape=(16, 256), order=(1, 0))
        b_z = tl.load(p_z_32, boundary_check=(0, 1), padding_option='zero')
        b_do_35 = tl.load(p_do_34, boundary_check=(0, 1), padding_option='zero')
        b_do_36 = b_do_16 - b_z
        b_do_37 = tl.exp(b_do_36)
        b_do_38 = b_do_35.to(tl.float32)
        b_do_39 = b_do_38 * b_do_37
        b_do_40 = b_do_39.to(tl.float16)
        b_A = tl.load(p_A_33, boundary_check=(0, 1), padding_option='zero')
        b_dv_41 = tl.dot(b_A, b_do_40, acc=b_dv_30, input_precision="ieee", out_dtype=tl.float32)
        b_dv_30 = b_dv_41
    b_dv = b_dv_30
    b_dv_17 = tl.expand_dims(b_zn, 0)
    b_dv_18 = b_v.to(tl.float32)
    b_dv_19 = tl.broadcast_to(b_dv_17, (16, 256))
    b_dv_20 = b_dv_18 - b_dv_19
    b_dv_21 = tl.exp(b_dv_20)
    b_dv_22 = b_dv * b_dv_21
    o_i = tl.arange(0, 16)
    p_A_23 = p_v * c64_i32
    p_A_24 = (A + p_A_23)
    p_A_25 = T * c64_i32
    p_A_26 = p_A_25.to(tl.int64)
    p_do_27 = (do + p_v_0)
    m_i = tl.expand_dims(o_i, 1)
    b_dv_30__r1 = b_dv_22
    for j in tl.range(c0_i32, c16_i32, c1_i32):
        p_z__r1 = p_v_4 + j
        p_z_31__r1 = p_z__r1 * c256_i32
        p_z_32__r1 = p_z_31__r1 + p_v_5
        p_z_33 = tl.make_block_ptr(base=p_zn_8, shape=(p_zn_13,), strides=(c1_i64,), offsets=(p_z_32__r1,), block_shape=(256,), order=(0,))
        p_A_34 = p_z__r1 * c64_i32
        p_A_35 = p_A_34 + p_v_3
        p_A_36 = tl.make_block_ptr(base=p_A_24, shape=(p_A_26,), strides=(c1_i64,), offsets=(p_A_35,), block_shape=(16,), order=(0,))
        p_do_37 = tl.make_block_ptr(base=p_do_27, shape=(p_zn_13,), strides=(c1_i64,), offsets=(p_z_32__r1,), block_shape=(256,), order=(0,))
        b_A__r1 = tl.load(p_A_36, boundary_check=(0,), padding_option='zero')
        b_z__r1 = tl.load(p_z_33, boundary_check=(0,), padding_option='zero')
        b_do_38__r1 = tl.load(p_do_37, boundary_check=(0,), padding_option='zero')
        m_i_39 = tl.broadcast_to(j, (16, 1))
        m_i_40 = m_i <= m_i_39
        b_dv_41__r1 = tl.expand_dims(b_z__r1, 0)
        b_dv_42 = tl.broadcast_to(b_dv_41__r1, (16, 256))
        b_dv_43 = b_dv_18 - b_dv_42
        b_dv_44 = tl.exp(b_dv_43)
        b_dv_45 = tl.expand_dims(b_A__r1, 1)
        b_dv_46 = b_dv_45.to(tl.float32)
        b_dv_47 = tl.broadcast_to(b_dv_46, (16, 256))
        b_dv_48 = b_dv_44 * b_dv_47
        b_dv_49 = tl.expand_dims(b_do_38__r1, 0)
        b_dv_50 = b_dv_49.to(tl.float32)
        b_dv_51 = tl.broadcast_to(b_dv_50, (16, 256))
        b_dv_52 = b_dv_48 * b_dv_51
        b_dv_53 = tl.broadcast_to(m_i_40, (16, 256))
        b_dv_54 = tl.where(b_dv_53, b_dv_52, cst)
        b_dv_55 = b_dv_30__r1 + b_dv_54
        b_dv_30__r1 = b_dv_55
    b_dv_28 = b_dv_30__r1
    p_dv = (dv + p_v_0)
    p_dv_29 = tl.make_block_ptr(base=p_dv, shape=(p_v_6, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_v_4, p_v_5), block_shape=(16, 256), order=(1, 0))
    tl.store(p_dv_29, b_dv_28, boundary_check=(0, 1))
    return
