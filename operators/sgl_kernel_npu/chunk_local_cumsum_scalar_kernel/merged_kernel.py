"""Reconstructed from merged.ttir for sg010.

Specialized to spec.json and physical grid (7, 8, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 b4e5452ff0dcfbac95a4a9d3911b440492acd88b6bed3199938832601e03ef28
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_local_cumsum_scalar_kernel(
    s,
    o,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    BLOCK_T: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEAD_FIRST: tl.constexpr,
    CHUNK_SIZE: tl.constexpr,
):
    c0_i32 = tl.full((), 0, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    c4_i64 = tl.full((), 4, tl.int64)
    c256_i32 = tl.full((), 256, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    scanPid = tl.program_id(0)
    scanFactor = tl.full((), 8, tl.int32)
    v0 = scanPid * scanFactor
    v1 = tl.program_id(1)
    v2 = v1 * T
    ptr_s = v2 * c4_i32
    ptr_s_0 = (s + ptr_s)
    ptr_s_1 = v0 * c256_i32
    ptr_s_2 = T.to(tl.int64)
    ptr_s_3 = tl.make_block_ptr(base=ptr_s_0, shape=(ptr_s_2, c4_i64), strides=(c4_i64, c1_i64), offsets=(ptr_s_1, c0_i32), block_shape=(2048, 4), order=(1, 0))
    ptr_o = (o + ptr_s)
    ptr_o_4 = tl.make_block_ptr(base=ptr_o, shape=(ptr_s_2, c4_i64), strides=(c4_i64, c1_i64), offsets=(ptr_s_1, c0_i32), block_shape=(2048, 4), order=(1, 0))
    b_s = tl.load(ptr_s_3, boundary_check=(0,), padding_option='zero')
    b_s_5 = tl.reshape(b_s, (8, 256, 4))
    b_s_6 = tl.permute(b_s_5, (1, 0, 2))
    b_o = tl.cumsum(b_s_6, axis=0, reverse=False)
    b_o_7 = tl.permute(b_o, (1, 0, 2))
    b_o_8 = tl.reshape(b_o_7, (2048, 4))
    tl.store(ptr_o_4, b_o_8, boundary_check=(0,))
    return
