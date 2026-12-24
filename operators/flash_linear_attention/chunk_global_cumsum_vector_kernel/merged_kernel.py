"""Reconstructed from merged.ttir for gc126.

Specialized to spec.json and physical grid (8, 16, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 c26162add2d6ff9e6d0710f5fcf743ac092da3358a8c46d5702ea09a4b940708
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_global_cumsum_vector_kernel(
    s,
    o,
    scale,
    cu_seqlens,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    S: tl.constexpr,
    BT: tl.constexpr,
    BS: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEAD_FIRST: tl.constexpr,
):
    NT = tl.full((), 127, tl.int32)
    b_z = tl.full((64,), 0.000000e+00, tl.float32)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c4096_i64 = tl.full((), 4096, tl.int64)
    c512_i64 = tl.full((), 512, tl.int64)
    c32_i32 = tl.full((), 32, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    c512_i32 = tl.full((), 512, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    adjRoot = tl.program_id(0)
    adjFactor = tl.full((), 2, tl.int32)
    v0 = adjRoot * adjFactor
    v1 = tl.program_id(1)
    v2 = v1 // c8_i32
    v3 = v1 % c8_i32
    v4 = v2 * T
    v5 = v4 + T
    T_0 = v5 - v4
    NT_1 = T_0 + NT
    NT_2 = NT_1 // c128_i32
    p_s = v4 * c8_i32
    p_s_3 = p_s + v3
    p_s_4 = p_s_3 * c512_i32
    p_s_5 = (s + p_s_4)
    p_s_6 = v0 * c32_i32
    p_s_7 = T_0.to(tl.int64)
    p_o = (o + p_s_4)
    b_z_9 = b_z
    for i_c in tl.range(c0_i32, NT_2, c1_i32):
        p_s_10 = i_c * c128_i32
        p_s_11 = tl.make_block_ptr(base=p_s_5, shape=(p_s_7, c512_i64), strides=(c4096_i64, c1_i64), offsets=(p_s_10, p_s_6), block_shape=(128, 64), order=(1, 0))
        p_o_12 = tl.make_block_ptr(base=p_o, shape=(p_s_7, c512_i64), strides=(c4096_i64, c1_i64), offsets=(p_s_10, p_s_6), block_shape=(128, 64), order=(1, 0))
        b_s = tl.load(p_s_11, boundary_check=(0, 1), padding_option='zero')
        b_c = tl.expand_dims(b_z_9, 0)
        b_c_13 = tl.cumsum(b_s, axis=0, reverse=False)
        b_c_14 = tl.broadcast_to(b_c, (128, 64))
        b_c_15 = b_c_14 + b_c_13
        tl.store(p_o_12, b_c_15, boundary_check=(0, 1))
        b_z_16 = tl.sum(b_s, axis=0)
        b_z_17 = b_z_9 + b_z_16
        b_z_9 = b_z_17
    b_z_8 = b_z_9
    return
