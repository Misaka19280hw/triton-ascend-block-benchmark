"""Reconstructed from merged.ttir for FLA244.

Specialized to spec.json and physical grid (32, 32, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 11d69ee4f5f2e1dbc47c86910b5956e48315c6d6e45e54e67fed93ea33d29059
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_comba_cumsum_scalar_fwd_kernel(
    g,
    g0,
    g1,
    scale,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    c8_i64 = tl.full((), 8, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    v0 = tl.program_id(0)
    pair = tl.program_id(1)
    factor = tl.full((), 8, tl.int32)
    v1 = pair * factor
    offzero = tl.full((), 0, tl.int32)
    strideone = tl.full((), 1, tl.int64)
    nheads = tl.full((), 8, tl.int64)
    widelanes = tl.full((), 8, tl.int64)
    v2 = v1 // c8_i32
    v3 = v1 % c8_i32
    v4 = v2 * T
    p_g = v4 * c8_i32
    p_g_0 = (g + p_g)
    p_g_1 = (p_g_0 + v3)
    p_g_2 = v0 * c64_i32
    p_g_3 = T.to(tl.int64)
    p_g_4 = tl.make_block_ptr(base=p_g_1, shape=(p_g_3, widelanes), strides=(c8_i64, strideone), offsets=(p_g_2, offzero), block_shape=(64, 8), order=(1, 0))
    p_g0 = (g0 + p_g)
    p_g0_5 = (p_g0 + v3)
    p_g0_6 = tl.make_block_ptr(base=p_g0_5, shape=(p_g_3, widelanes), strides=(c8_i64, strideone), offsets=(p_g_2, offzero), block_shape=(64, 8), order=(1, 0))
    p_g1 = (g1 + p_g)
    p_g1_7 = (p_g1 + v3)
    p_g1_8 = tl.make_block_ptr(base=p_g1_7, shape=(p_g_3, widelanes), strides=(c8_i64, strideone), offsets=(p_g_2, offzero), block_shape=(64, 8), order=(1, 0))
    b_g = tl.load(p_g_4, boundary_check=(0,), padding_option='zero')
    b_g_9 = tl.broadcast_to(scale, (64, 8))
    b_g_10 = b_g * b_g_9
    b_g1 = tl.cumsum(b_g_10, axis=0, reverse=False)
    b_g0 = b_g1 - b_g_10
    tl.store(p_g0_6, b_g0, boundary_check=(0,))
    tl.store(p_g1_8, b_g1, boundary_check=(0,))
    return
