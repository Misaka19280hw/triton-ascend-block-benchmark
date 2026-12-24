"""Reconstructed from merged.ttir for gc060.

Specialized to spec.json and physical grid (32, 32, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 3235b814d007a0f18e74227cee94e8c23ef55d8cd7048a14a0039f48e6e049a5
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_comba_cumsum_scalar_bwd_kernel(
    dg0,
    dgr,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    b_dgr = tl.full((64, 8), 0.000000e+00, tl.float32)
    c8_i64 = tl.full((), 8, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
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
    p_dg0 = v4 * c8_i32
    p_dg0_0 = (dg0 + p_dg0)
    p_dg0_1 = (p_dg0_0 + v3)
    p_dg0_2 = v0 * c64_i32
    p_dg0_3 = T.to(tl.int64)
    p_dg0_4 = tl.make_block_ptr(base=p_dg0_1, shape=(p_dg0_3, widelanes), strides=(c8_i64, strideone), offsets=(p_dg0_2, offzero), block_shape=(64, 8), order=(1, 0))
    p_dgr = (dgr + p_dg0)
    p_dgr_5 = (p_dgr + v3)
    p_dgr_6 = tl.make_block_ptr(base=p_dgr_5, shape=(p_dg0_3, widelanes), strides=(c8_i64, strideone), offsets=(p_dg0_2, offzero), block_shape=(64, 8), order=(1, 0))
    b_dg0 = tl.load(p_dg0_4, boundary_check=(0,), padding_option='zero')
    b_temp = tl.cumsum(b_dg0, axis=0, reverse=False)
    b_dz = tl.sum(b_dg0, axis=0)
    b_dgr_7 = b_dgr - b_temp
    row0 = tl.expand_dims(b_dz, 0)
    b_dgr_8 = tl.broadcast_to(row0, (64, 8))
    b_dgr_9 = b_dgr_7 + b_dgr_8
    tl.store(p_dgr_6, b_dgr_9, boundary_check=(0,))
    return
