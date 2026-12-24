"""Reconstructed from merged.ttir for gc135.

Specialized to spec.json and physical grid (1, 28, 8).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 9f2bfd593735d29bdc69dabd2dfb4caf33637fe14f4c52fce51fc1e4eec22b90
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def mean_pooling_bwd_kernel(
    do,
    dx,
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
    p_dx = tl.full((), 4096, tl.int64)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c128_i32 = tl.full((), 128, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    c1024_i32 = tl.full((), 1024, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    adjRoot = tl.program_id(0)
    adjFactor = tl.full((), 8, tl.int32)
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
    p_dx_3 = v5 * c4_i32
    p_dx_4 = p_dx_3 + v4
    p_dx_5 = p_dx_4 * c1024_i32
    p_dx_6 = (dx + p_dx_5)
    p_dx_7 = v1 * c8_i32
    p_dx_8 = v0 * c128_i32
    p_dx_9 = T.to(tl.int64)
    p_dx_10 = tl.make_block_ptr(base=p_dx_6, shape=(p_dx_9, c1024_i64), strides=(p_dx, c1_i64), offsets=(p_dx_7, p_dx_8), block_shape=(8, 1024), order=(1, 0))
    p_do = i_tg_2 * c4_i32
    p_do_11 = p_do + v4
    p_do_12 = p_do_11 * c1024_i32
    p_do_13 = (do + p_do_12)
    p_do_14 = tl.make_block_ptr(base=p_do_13, shape=(c1024_i64,), strides=(c1_i64,), offsets=(p_dx_8,), block_shape=(1024,), order=(0,))
    b_do = tl.load(p_do_14, boundary_check=(0,), padding_option='zero')
    b_dx = T - p_dx_7
    b_dx_15 = tl.minimum(b_dx, c8_i32)
    b_dx_16 = b_dx_15.to(tl.float32)
    b_dx_17 = tl.expand_dims(b_do, 0)
    b_dx_18 = tl.broadcast_to(b_dx_16, (1, 1024))
    b_dx_19 = b_dx_17 / b_dx_18
    b_dx_20 = tl.broadcast_to(b_dx_19, (8, 1024))
    tl.store(p_dx_10, b_dx_20, boundary_check=(0, 1))
    return
