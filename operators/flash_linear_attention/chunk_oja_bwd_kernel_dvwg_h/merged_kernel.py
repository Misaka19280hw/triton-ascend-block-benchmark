"""Reconstructed from merged.ttir for fl051.

Specialized to spec.json and physical grid (2, 1, 28).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 e7483b5b4096c36bfef30a500eb505ffbeda6b1c3b4b79270ee853cdb15c4ea6
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_oja_bwd_kernel_dvwg_h(
    k,
    v,
    gv,
    h,
    dh,
    dk,
    dw,
    dv,
    dgv_last,
    dgk,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_GV: tl.constexpr,
    HAVE_GK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    b_dgv_last = tl.full((1, 128), 0.000000e+00, tl.float32)
    NT = tl.full((), 63, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst = tl.full((128,), 0.000000e+00, tl.float32)
    p_gn = tl.full((), 1024, tl.int32)
    c32768_i64 = tl.full((), 32768, tl.int64)
    cst_0 = tl.full((64, 128), 0.000000e+00, tl.float16)
    cst_1 = tl.full((64, 128), 0.000000e+00, tl.float32)
    c512_i64 = tl.full((), 512, tl.int64)
    c1_i64 = tl.full((), 1, tl.int64)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c1_i32 = tl.full((), 1, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    m_v = tl.full((128,), 256, tl.int32)
    c32_i32 = tl.full((), 32, tl.int32)
    c256_i64 = tl.full((), 256, tl.int64)
    c128_i64 = tl.full((), 128, tl.int64)
    c256_i32 = tl.full((), 256, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 4, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    NT_2 = T + NT
    NT_3 = NT_2 // c64_i32
    i_tg = v3 * NT_3
    i_tg_4 = i_tg + v1
    v5 = v3 * T
    k_5 = v5 * c4_i32
    k_6 = k_5 + v4
    k_7 = k_6 * c128_i32
    k_8 = (k + k_7)
    v_9 = k_6 * c256_i32
    v_10 = (v + v_9)
    gv_11 = (gv + v_9)
    h_12 = i_tg_4 * c4_i32
    h_13 = h_12 + v4
    h_14 = h_13.to(tl.int64)
    h_15 = h_14 * c32768_i64
    h_16 = (h + h_15)
    dh_17 = (dh + h_15)
    dk_18 = (dk + k_7)
    dw_19 = (dw + v_9)
    dv_20 = (dv + v_9)
    dgv_last_21 = (dgv_last + v_9)
    o_v = v0 * c32_i32
    o_v_22 = tl.arange(0, 128)
    o_v_23 = tl.broadcast_to(o_v, (128,))
    o_v_24 = o_v_23 + o_v_22
    m_v_25 = o_v_24 < m_v
    p_gn_26 = v1 * c64_i32
    p_gn_27 = p_gn_26 + c64_i32
    p_gn_28 = tl.minimum(T, p_gn_27)
    p_gn_29 = p_gn_28 - c1_i32
    p_gn_30 = p_gn_29 * p_gn
    p_gn_31 = (gv_11 + p_gn_30)
    p_gn_32 = tl.broadcast_to(p_gn_31, (128,))
    p_gn_33 = (p_gn_32 + o_v_24)
    p_gv = T.to(tl.int64)
    p_gv_34 = tl.make_block_ptr(base=gv_11, shape=(p_gv, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_gn_26, o_v), block_shape=(64, 128), order=(1, 0))
    b_gn = tl.load(p_gn_33, mask=m_v_25, other=cst)
    b_gv = tl.load(p_gv_34, boundary_check=(0, 1), padding_option='zero')
    b_dgv_last_35 = tl.exp(b_gn)
    b_dgv_last_36 = tl.expand_dims(b_dgv_last_35, 0)
    b_dgv_last_37 = tl.broadcast_to(b_dgv_last_36, (32, 128))
    b_dvg, b_dw, b_dgv_last_50 = cst_1, cst_1, cst
    for i_k in tl.range(c0_i32, c4_i32, c1_i32):
        p_k = i_k * c32_i32
        p_k_51 = tl.make_block_ptr(base=k_8, shape=(p_gv, c128_i64), strides=(c512_i64, c1_i64), offsets=(p_gn_26, p_k), block_shape=(64, 32), order=(1, 0))
        p_dk = tl.make_block_ptr(base=dk_18, shape=(p_gv, c128_i64), strides=(c512_i64, c1_i64), offsets=(p_gn_26, p_k), block_shape=(64, 32), order=(1, 0))
        p_h = tl.make_block_ptr(base=h_16, shape=(c128_i64, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_k, o_v), block_shape=(32, 128), order=(1, 0))
        p_dh = tl.make_block_ptr(base=dh_17, shape=(c128_i64, c256_i64), strides=(c256_i64, c1_i64), offsets=(p_k, o_v), block_shape=(32, 128), order=(1, 0))
        b_k = tl.load(p_k_51, boundary_check=(0, 1), padding_option='zero')
        b_dk = tl.load(p_dk, boundary_check=(0, 1), padding_option='zero')
        b_h = tl.load(p_h, boundary_check=(0, 1), padding_option='zero')
        b_dh = tl.load(p_dh, boundary_check=(0, 1), padding_option='zero')
        b_dvg_52 = tl.dot(b_k, b_dh, acc=b_dvg, input_precision="ieee", out_dtype=tl.float32)
        b_dw_53 = tl.dot(b_dk, b_h, acc=b_dw, input_precision="ieee", out_dtype=tl.float32)
        b_dgv_last_54 = b_h * b_dh
        b_dgv_last_55 = b_dgv_last_54.to(tl.float32)
        b_dgv_last_56 = b_dgv_last_55 * b_dgv_last_37
        b_dgv_last_57 = tl.sum(b_dgv_last_56, axis=0)
        b_dgv_last_58 = b_dgv_last_50 + b_dgv_last_57
        b_dvg, b_dw, b_dgv_last_50 = b_dvg_52, b_dw_53, b_dgv_last_58
    b_dgv_last_38_result0, b_dgv_last_38_result1, b_dgv_last_38_result2 = b_dvg, b_dw, b_dgv_last_50
    b_dv = tl.expand_dims(b_gn, 0)
    b_dv_39 = tl.broadcast_to(b_dv, (64, 128))
    b_dv_40 = b_dv_39 - b_gv
    b_dv_41 = tl.exp(b_dv_40)
    b_dv_42 = b_dgv_last_38_result0 * b_dv_41
    p_v = tl.make_block_ptr(base=v_10, shape=(p_gv, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_gn_26, o_v), block_shape=(64, 128), order=(1, 0))
    p_dv = tl.make_block_ptr(base=dv_20, shape=(p_gv, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_gn_26, o_v), block_shape=(64, 128), order=(1, 0))
    p_dw = tl.make_block_ptr(base=dw_19, shape=(p_gv, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_gn_26, o_v), block_shape=(64, 128), order=(1, 0))
    p_dgv_last = tl.make_block_ptr(base=dgv_last_21, shape=(p_gv, c256_i64), strides=(c1024_i64, c1_i64), offsets=(p_gn_26, o_v), block_shape=(64, 128), order=(1, 0))
    b_v = tl.load(p_v, boundary_check=(0, 1), padding_option='zero')
    b_dgv_last_43 = b_v.to(tl.float32)
    b_dgv_last_44 = b_dv_42 * b_dgv_last_43
    b_dgv_last_45 = tl.sum(b_dgv_last_44, axis=0)
    b_dgv_last_46 = b_dgv_last_38_result2 + b_dgv_last_45
    b_dgv_last_47 = tl.expand_dims(b_dgv_last_46, 0)
    b_dgv_last_48 = b_dgv_last_47 + b_dgv_last
    b_dgv_last_49 = tl.broadcast_to(b_dgv_last_48, (64, 128))
    tl.store(p_dv, b_dv_42, boundary_check=(0, 1))
    v6 = b_dgv_last_38_result1.to(tl.float16)
    v7 = cst_0 - v6
    tl.store(p_dw, v7, boundary_check=(0, 1))
    tl.store(p_dgv_last, b_dgv_last_49, boundary_check=(0, 1))
    return
