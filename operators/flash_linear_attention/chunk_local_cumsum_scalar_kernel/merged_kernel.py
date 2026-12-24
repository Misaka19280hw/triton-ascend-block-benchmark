"""Reconstructed from merged.ttir for gc127.

Specialized to spec.json and physical grid (16, 4, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 8c5e53b78ef95f237e8cc1e1e605d74f82fd9b2eabb6f70d702a9fde55df8e4e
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
    BT: tl.constexpr,
    REVERSE: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEAD_FIRST: tl.constexpr,
):
    c8_i64 = tl.full((), 8, tl.int64)
    c128_i32 = tl.full((), 128, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    v0 = tl.program_id(0)
    pair = tl.program_id(1)
    factor = tl.full((), 8, tl.int32)
    v1 = pair * factor
    offzero = tl.full((), 0, tl.int32)
    strideone = tl.full((), 1, tl.int64)
    widelanes = tl.full((), 8, tl.int64)
    v2 = v1 // c8_i32
    v3 = v1 % c8_i32
    v4 = v2 * T
    p_s = v4 * c8_i32
    p_s_0 = (s + p_s)
    p_s_1 = (p_s_0 + v3)
    p_s_2 = v0 * c128_i32
    p_s_3 = T.to(tl.int64)
    p_s_4 = tl.make_block_ptr(base=p_s_1, shape=(p_s_3, widelanes), strides=(c8_i64, strideone), offsets=(p_s_2, offzero), block_shape=(128, 8), order=(1, 0))
    p_o = (o + p_s)
    p_o_5 = (p_o + v3)
    p_o_6 = tl.make_block_ptr(base=p_o_5, shape=(p_s_3, widelanes), strides=(c8_i64, strideone), offsets=(p_s_2, offzero), block_shape=(128, 8), order=(1, 0))
    b_s = tl.load(p_s_4, boundary_check=(0,), padding_option='zero')
    b_o = tl.cumsum(b_s, axis=0, reverse=False)
    tl.store(p_o_6, b_o, boundary_check=(0,))
    return
