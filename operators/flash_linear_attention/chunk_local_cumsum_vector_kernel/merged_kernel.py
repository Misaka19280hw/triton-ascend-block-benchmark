"""Reconstructed from merged.ttir for gc128.

Specialized to spec.json and physical grid (4, 32, 16).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 3427e029e064c8371c6a68f999b7533904da089760a1d3c73918643c684408c1
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_local_cumsum_vector_kernel(
    s,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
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
    c1_i64 = tl.full((), 1, tl.int64)
    c4096_i64 = tl.full((), 4096, tl.int64)
    c512_i64 = tl.full((), 512, tl.int64)
    c32_i32 = tl.full((), 32, tl.int32)
    c512_i32 = tl.full((), 512, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    adjRoot = tl.program_id(0)
    adjFactor = tl.full((), 4, tl.int32)
    v0 = adjRoot * adjFactor
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c8_i32
    v4 = v2 % c8_i32
    v5 = v3 * T
    p_s = v5 * c8_i32
    p_s_0 = p_s + v4
    p_s_1 = p_s_0 * c512_i32
    p_s_2 = (s + p_s_1)
    p_s_3 = v1 * c8_i32
    p_s_4 = v0 * c32_i32
    p_s_5 = T.to(tl.int64)
    p_s_6 = tl.make_block_ptr(base=p_s_2, shape=(p_s_5, c512_i64), strides=(c4096_i64, c1_i64), offsets=(p_s_3, p_s_4), block_shape=(8, 128), order=(1, 0))
    p_o = (o + p_s_1)
    p_o_7 = tl.make_block_ptr(base=p_o, shape=(p_s_5, c512_i64), strides=(c4096_i64, c1_i64), offsets=(p_s_3, p_s_4), block_shape=(8, 128), order=(1, 0))
    b_s = tl.load(p_s_6, boundary_check=(0, 1), padding_option='zero')
    b_o = tl.cumsum(b_s, axis=0, reverse=False)
    tl.store(p_o_7, b_o, boundary_check=(0, 1))
    return
