"""Reconstructed from merged.ttir for gc125.

Specialized to spec.json and physical grid (64, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 5e7c573d537bc0fdbc7559de83beaa3966561f7b5d56fa11e3bd0dca438742a2
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_global_cumsum_scalar_kernel(
    s,
    o,
    scale,
    cu_seqlens,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEAD_FIRST: tl.constexpr,
):
    NT = tl.full((), 255, tl.int32)
    innerStride = tl.full((), 1, tl.int64)
    innerSize = tl.full((), 8, tl.int64)
    b_z = tl.full((8,), 0.000000e+00, tl.float32)
    c1_i32 = tl.full((), 1, tl.int32)
    c8_i64 = tl.full((), 8, tl.int64)
    c256_i32 = tl.full((), 256, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    adjRoot = tl.program_id(0)
    adjFactor = tl.full((), 8, tl.int32)
    i_nh = adjRoot * adjFactor
    v0 = i_nh // c8_i32
    v1 = i_nh % c8_i32
    v2 = v0 * T
    v3 = v2 + T
    T_0 = v3 - v2
    NT_1 = T_0 + NT
    NT_2 = NT_1 // c256_i32
    p_s = v2 * c8_i32
    p_s_3 = (s + p_s)
    p_s_4 = (p_s_3 + v1)
    p_s_5 = T_0.to(tl.int64)
    p_o = (o + p_s)
    p_o_6 = (p_o + v1)
    b_z_8 = b_z
    for i_c in tl.range(c0_i32, NT_2, c1_i32):
        p_s_9 = i_c * c256_i32
        p_s_10 = tl.make_block_ptr(base=p_s_4, shape=(p_s_5, innerSize), strides=(c8_i64, innerStride), offsets=(p_s_9, c0_i32), block_shape=(256, 8), order=(1, 0))
        p_o_11 = tl.make_block_ptr(base=p_o_6, shape=(p_s_5, innerSize), strides=(c8_i64, innerStride), offsets=(p_s_9, c0_i32), block_shape=(256, 8), order=(1, 0))
        b_s = tl.load(p_s_10, boundary_check=(0,), padding_option='zero')
        b_o = tl.cumsum(b_s, axis=0, reverse=False)
        b_ss = tl.sum(b_s, axis=0)
        prevRow = tl.expand_dims(b_z_8, 0)
        b_o_12 = tl.broadcast_to(prevRow, (256, 8))
        b_o_13 = b_o + b_o_12
        v4 = i_c >= c0_i32
        if v4:
            b_z_14 = b_z_8 + b_ss
            v5 = b_z_14
        else:
            v5 = b_z_8
        tl.store(p_o_11, b_o_13, boundary_check=(0,))
        b_z_8 = v5
    b_z_7 = b_z_8
    return
