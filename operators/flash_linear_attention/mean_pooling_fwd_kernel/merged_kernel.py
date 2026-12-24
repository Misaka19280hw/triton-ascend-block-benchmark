"""Reconstructed from merged.ttir for gc134.

Specialized to spec.json and physical grid (2, 28, 8).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 750992f2dfb123cddc5f482b15c6fc3751bf591bcde2e93ef2e92af1cef47e61
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def mean_pooling_fwd_kernel(
    x,
    o,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    NT = tl.full((), 7, tl.int32)
    c1_i64 = tl.full((), 1, tl.int64)
    p_x = tl.full((), 4096, tl.int64)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c128_i32 = tl.full((), 128, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    c1024_i32 = tl.full((), 1024, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    adjRoot = tl.program_id(0)
    adjFactor = tl.full((), 4, tl.int32)
    v0 = adjRoot * adjFactor
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    NT_0 = T + NT
    NT_1 = NT_0 // c8_i32
    i_tg = v3 * NT_1
    i_tg_2 = i_tg + v1
    v5 = v3 * T
    p_x_3 = v5 * c4_i32
    p_x_4 = p_x_3 + v4
    p_x_5 = p_x_4 * c1024_i32
    p_x_6 = (x + p_x_5)
    p_x_7 = v1 * c8_i32
    p_x_8 = v0 * c128_i32
    p_x_9 = T.to(tl.int64)
    p_x_10 = tl.make_block_ptr(base=p_x_6, shape=(p_x_9, c1024_i64), strides=(p_x, c1_i64), offsets=(p_x_7, p_x_8), block_shape=(8, 512), order=(1, 0))
    p_o = i_tg_2 * c4_i32
    p_o_11 = p_o + v4
    p_o_12 = p_o_11 * c1024_i32
    p_o_13 = (o + p_o_12)
    p_o_14 = tl.make_block_ptr(base=p_o_13, shape=(c1024_i64,), strides=(c1_i64,), offsets=(p_x_8,), block_shape=(512,), order=(0,))
    b_x = tl.load(p_x_10, boundary_check=(0, 1), padding_option='zero')
    b_o = tl.sum(b_x, axis=0)
    b_o_15 = T - p_x_7
    b_o_16 = tl.minimum(b_o_15, c8_i32)
    b_o_17 = b_o_16.to(tl.float32)
    b_o_18 = tl.broadcast_to(b_o_17, (512,))
    b_o_19 = b_o / b_o_18
    tl.store(p_o_14, b_o_19, boundary_check=(0,))
    return
