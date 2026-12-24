"""Reconstructed from merged.ttir for gc087.

Specialized to spec.json and physical grid (8, 14, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 84101bd3444cf6340df8fa4017d7acc5af56ee1e6f161e967dfd8ed34e483501
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def prepare_wy_repr_fwd_kernel_chunk32(
    A_ab,
    A_ab_inv,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    c1_i32 = tl.full((), 1, tl.int32)
    cst = tl.full((16, 32, 16), 0.000000e+00, tl.float32)
    c0_i32 = tl.full((), 0, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c512_i64 = tl.full((), 512, tl.int64)
    c16_i64 = tl.full((), 16, tl.int64)
    c16_i32 = tl.full((), 16, tl.int32)
    c32_i32 = tl.full((), 32, tl.int32)
    v0 = tl.program_id(0)
    headpid = tl.program_id(1)
    factor = tl.full((), 32, tl.int32)
    width = tl.full((), 512, tl.int64)
    v1 = headpid * factor
    v2 = v1 // c32_i32
    v3 = v1 % c32_i32
    v4 = v2 * T
    p_Aab = v4 * c32_i32
    p_Aab_0 = p_Aab + v3
    p_Aab_1 = p_Aab_0 * c16_i32
    p_Aab_2 = (A_ab + p_Aab_1)
    p_Aab_3 = v0 * c16_i32
    p_Aab_4 = T.to(tl.int64)
    p_Aab_5 = tl.make_block_ptr(base=p_Aab_2, shape=(p_Aab_4, width), strides=(c512_i64, c1_i64), offsets=(p_Aab_3, c0_i32), block_shape=(16, 512), order=(1, 0))
    p_Aab_inv = (A_ab_inv + p_Aab_1)
    p_Aab_inv_6 = tl.make_block_ptr(base=p_Aab_inv, shape=(p_Aab_4, width), strides=(c512_i64, c1_i64), offsets=(p_Aab_3, c0_i32), block_shape=(16, 512), order=(1, 0))
    flatA = tl.load(p_Aab_5, boundary_check=(0, 1), padding_option='zero')
    b_A_ab = tl.reshape(flatA, (16, 32, 16))
    b_A_ab_7 = tl.arange(0, 16)
    b_A_ab_8 = tl.expand_dims(b_A_ab_7, 1)
    b_A_ab_9 = tl.expand_dims(b_A_ab_7, 0)
    b_A_ab_10 = tl.broadcast_to(b_A_ab_8, (16, 16))
    b_A_ab_11 = tl.broadcast_to(b_A_ab_9, (16, 16))
    b_A_ab_12 = b_A_ab_10 > b_A_ab_11
    b_A_ab_12u = tl.expand_dims(b_A_ab_12, 1)
    b_A_ab_12g = tl.broadcast_to(b_A_ab_12u, (16, 32, 16))
    b_A_ab_13 = tl.where(b_A_ab_12g, b_A_ab, cst)
    b_A_ab_18 = b_A_ab_13
    for i in tl.range(c1_i32, c16_i32, c1_i32):
        mask = tl.broadcast_to(i, (16,))
        mask_19 = b_A_ab_7 == mask
        b_a = tl.expand_dims(mask_19, 1)
        maskRow = tl.expand_dims(b_a, 1)
        b_a_20 = tl.broadcast_to(maskRow, (16, 32, 16))
        b_a_21 = tl.where(b_a_20, b_A_ab_18, cst)
        b_a_22 = tl.sum(b_a_21, axis=0)
        b_a_23 = tl.expand_dims(b_a_22, 2)
        rowAxis = tl.permute(b_a_23, (1, 0, 2))
        b_a_24 = tl.broadcast_to(rowAxis, (16, 32, 16))
        b_a_25 = b_a_24 * b_A_ab_18
        b_a_26 = tl.sum(b_a_25, axis=0)
        b_a_27 = b_A_ab_7 < mask
        b_a_28 = b_a_27.to(tl.float32)
        rowWeight = tl.expand_dims(b_a_28, 0)
        allWeights = tl.broadcast_to(rowWeight, (32, 16))
        b_a_29 = b_a_26 * allWeights
        b_a_30 = b_a_22 + b_a_29
        b_A_ab_31 = tl.expand_dims(b_a_30, 0)
        b_A_ab_32 = tl.broadcast_to(b_A_ab_31, (16, 32, 16))
        b_A_ab_33 = tl.where(b_a_20, b_A_ab_32, b_A_ab_18)
        b_A_ab_18 = b_A_ab_33
    b_A_ab_14 = b_A_ab_18
    b_A_ab_15 = b_A_ab_10 == b_A_ab_11
    b_A_ab_15u = tl.expand_dims(b_A_ab_15, 1)
    b_A_ab_15g = tl.broadcast_to(b_A_ab_15u, (16, 32, 16))
    b_A_ab_16 = b_A_ab_15g.to(tl.float32)
    b_A_ab_17 = b_A_ab_14 + b_A_ab_16
    flatOut = tl.reshape(b_A_ab_17, (16, 512))
    tl.store(p_Aab_inv_6, flatOut, boundary_check=(0, 1))
    return
