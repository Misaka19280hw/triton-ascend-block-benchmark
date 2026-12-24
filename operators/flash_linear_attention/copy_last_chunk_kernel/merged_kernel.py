"""Reconstructed from merged.ttir for gc096.

Specialized to spec.json and physical grid (56, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 8f23e0cacb5b4755487df1cccc93253f75216a9dee41ae6c37db1b080759b7d5
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def copy_last_chunk_kernel(
    q,
    k,
    v,
    g,
    level_scales,
    cu_seqlens,
    q_prev,
    k_prev,
    v_prev,
    g_prev,
    level_scales_prev,
    offsets,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    L: tl.constexpr,
    BT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    c512_i32 = tl.full((), 512, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c4096_i32 = tl.full((), 4096, tl.int32)
    c8_i64 = tl.full((), 8, tl.int64)
    c8_i32 = tl.full((), 8, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c64_i64 = tl.full((), 64, tl.int64)
    c1_i64 = tl.full((), 1, tl.int64)
    c64_i32 = tl.full((), 64, tl.int32)
    physical = tl.program_id(0)
    lanes = tl.full((), 4, tl.int32)
    batches = tl.full((), 4, tl.int64)
    first = tl.full((), 0, tl.int32)
    i_nh = physical * lanes
    v0 = i_nh * T
    seq_offset = T // c64_i32
    seq_offset_0 = seq_offset * c64_i32
    p_g = (g + v0)
    p_g_1 = T.to(tl.int64)
    pitch0 = p_g_1 * c1_i64
    p_g_2 = tl.make_block_ptr(base=p_g, shape=(batches, p_g_1), strides=(pitch0, c1_i64), offsets=(first, seq_offset_0), block_shape=(4, 64), order=(1, 0))
    p_q = v0 * c64_i32
    p_q_3 = (q + p_q)
    pitch1 = p_g_1 * c64_i64
    p_q_4 = tl.make_block_ptr(base=p_q_3, shape=(batches, p_g_1, c64_i64), strides=(pitch1, c64_i64, c1_i64), offsets=(first, seq_offset_0, c0_i32), block_shape=(4, 64, 64), order=(2, 1, 0))
    p_k = (k + p_q)
    pitch2 = p_g_1 * c64_i64
    p_k_5 = tl.make_block_ptr(base=p_k, shape=(batches, p_g_1, c64_i64), strides=(pitch2, c64_i64, c1_i64), offsets=(first, seq_offset_0, c0_i32), block_shape=(4, 64, 64), order=(2, 1, 0))
    p_v = (v + p_q)
    pitch3 = p_g_1 * c64_i64
    p_v_6 = tl.make_block_ptr(base=p_v, shape=(batches, p_g_1, c64_i64), strides=(pitch3, c64_i64, c1_i64), offsets=(first, seq_offset_0, c0_i32), block_shape=(4, 64, 64), order=(2, 1, 0))
    p_g_prev = i_nh * c64_i32
    p_g_prev_7 = (g_prev + p_g_prev)
    pitch4 = c64_i64 * c1_i64
    p_g_prev_8 = tl.make_block_ptr(base=p_g_prev_7, shape=(batches, c64_i64), strides=(pitch4, c1_i64), offsets=(first, c0_i32), block_shape=(4, 64), order=(1, 0))
    p_q_prev = i_nh * c4096_i32
    p_q_prev_9 = (q_prev + p_q_prev)
    pitch5 = c64_i64 * c64_i64
    p_q_prev_10 = tl.make_block_ptr(base=p_q_prev_9, shape=(batches, c64_i64, c64_i64), strides=(pitch5, c64_i64, c1_i64), offsets=(first, c0_i32, c0_i32), block_shape=(4, 64, 64), order=(2, 1, 0))
    p_k_prev = (k_prev + p_q_prev)
    pitch6 = c64_i64 * c64_i64
    p_k_prev_11 = tl.make_block_ptr(base=p_k_prev, shape=(batches, c64_i64, c64_i64), strides=(pitch6, c64_i64, c1_i64), offsets=(first, c0_i32, c0_i32), block_shape=(4, 64, 64), order=(2, 1, 0))
    p_v_prev = (v_prev + p_q_prev)
    pitch7 = c64_i64 * c64_i64
    p_v_prev_12 = tl.make_block_ptr(base=p_v_prev, shape=(batches, c64_i64, c64_i64), strides=(pitch7, c64_i64, c1_i64), offsets=(first, c0_i32, c0_i32), block_shape=(4, 64, 64), order=(2, 1, 0))
    v1 = tl.load(p_g_2, boundary_check=(1,), padding_option='zero')
    tl.store(p_g_prev_8, v1, boundary_check=(1,))
    v2 = tl.load(p_q_4, boundary_check=(1, 2), padding_option='zero')
    tl.store(p_q_prev_10, v2, boundary_check=(1, 2))
    v3 = tl.load(p_k_5, boundary_check=(1, 2), padding_option='zero')
    tl.store(p_k_prev_11, v3, boundary_check=(1, 2))
    v4 = tl.load(p_v_6, boundary_check=(1, 2), padding_option='zero')
    tl.store(p_v_prev_12, v4, boundary_check=(1, 2))
    p_l = v0 * c8_i32
    p_l_13 = (level_scales + p_l)
    p_l_prev = i_nh * c512_i32
    p_l_prev_14 = (level_scales_prev + p_l_prev)
    for i in tl.range(c0_i32, c8_i32, c1_i32):
        pitch8 = p_g_1 * c8_i64
        p_l_15 = tl.make_block_ptr(base=p_l_13, shape=(batches, p_g_1, c8_i64), strides=(pitch8, c8_i64, c1_i64), offsets=(first, seq_offset_0, i), block_shape=(4, 64, 1), order=(2, 1, 0))
        pitch9 = c64_i64 * c8_i64
        p_l_prev_16 = tl.make_block_ptr(base=p_l_prev_14, shape=(batches, c64_i64, c8_i64), strides=(pitch9, c8_i64, c1_i64), offsets=(first, c0_i32, i), block_shape=(4, 64, 1), order=(2, 1, 0))
        v5 = tl.load(p_l_15, boundary_check=(1,), padding_option='zero')
        tl.store(p_l_prev_16, v5, boundary_check=(1,))
    return
