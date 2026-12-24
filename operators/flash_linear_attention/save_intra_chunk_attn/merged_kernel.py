"""Reconstructed from merged.ttir for fl036.

Specialized to spec.json and physical grid (2, 256, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 9551d30c7ac26fa0b9c450e583f6009252bc30a37160df274829267588a42f3e
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def save_intra_chunk_attn(
    A,
    A_local,
    T,
    BT: tl.constexpr,
):
    p_A_local = tl.full((), 0, tl.int32)
    c32_i64 = tl.full((), 32, tl.int64)
    c1_i64 = tl.full((), 1, tl.int64)
    c32_i32 = tl.full((), 32, tl.int32)
    v0 = tl.program_id(0)
    physical = tl.program_id(1)
    lanes = tl.full((), 4, tl.int32)
    batches = tl.full((), 4, tl.int64)
    first = tl.full((), 0, tl.int32)
    v1 = physical * lanes
    p_A = v1 * T
    p_A_0 = p_A * T
    p_A_1 = (A + p_A_0)
    p_A_2 = v0 * c32_i32
    p_A_3 = T.to(tl.int64)
    pitch0 = p_A_3 * p_A_3
    p_A_4 = tl.make_block_ptr(base=p_A_1, shape=(batches, p_A_3, p_A_3), strides=(pitch0, p_A_3, c1_i64), offsets=(first, p_A_2, p_A_2), block_shape=(4, 32, 32), order=(2, 1, 0))
    p_A_local_5 = p_A * c32_i32
    p_A_local_6 = (A_local + p_A_local_5)
    pitch1 = p_A_3 * c32_i64
    p_A_local_7 = tl.make_block_ptr(base=p_A_local_6, shape=(batches, p_A_3, c32_i64), strides=(pitch1, c32_i64, c1_i64), offsets=(first, p_A_2, p_A_local), block_shape=(4, 32, 32), order=(2, 1, 0))
    b_A_local = tl.load(p_A_local_7, boundary_check=(1, 2), padding_option='zero')
    tl.store(p_A_4, b_A_local, boundary_check=(1, 2))
    return
