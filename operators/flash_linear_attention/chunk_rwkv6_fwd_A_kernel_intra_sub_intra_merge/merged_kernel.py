"""Reconstructed from merged.ttir for gc105.

Specialized to spec.json and physical grid (32, 4, 4).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 07d1d923182c0fc70692cd0ed470932949df957f22043d5fb8a2c550a34a0db3
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_rwkv6_fwd_A_kernel_intra_sub_intra_merge(
    A,
    A2,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    NK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    cst = tl.full((16, 16, 16), 0.000000e+00, tl.float32)
    c256_i32 = tl.full((), 256, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c1024_i64 = tl.full((), 1024, tl.int64)
    c64_i64 = tl.full((), 64, tl.int64)
    c1_i64 = tl.full((), 1, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    c16_i64 = tl.full((), 16, tl.int64)
    c0_i32 = tl.full((), 0, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    c16_i32 = tl.full((), 16, tl.int32)
    v0 = tl.program_id(0)
    v1 = tl.program_id(1)
    adjLen = tl.full((), 16, tl.int64)
    adj0 = tl.full((), 0, tl.int32)
    adjStep0 = tl.full((), 16, tl.int64)
    adjStep1 = tl.full((), 64, tl.int64)
    adjRoot = tl.program_id(2)
    adjFactor = tl.full((), 16, tl.int32)
    v2 = adjRoot * adjFactor
    v3 = v2 // c16_i32
    v4 = v2 % c16_i32
    v5 = v3 * T
    all = T * c4_i32
    v6 = v0 * c64_i32
    v7 = v1 * c16_i32
    v8 = v6 + v7
    v9 = v8 >= T
    if v9:
        return
    else:
        p_A = v4 * c16_i32
        p_A_0 = T.to(tl.int64)
        b_A_6 = cst
        for i_k in tl.range(c0_i32, c4_i32, c1_i32):
            p_A_7 = i_k * all
            p_A_8 = p_A_7 + v5
            p_A_9 = p_A_8 * c256_i32
            p_A_10 = (A + p_A_9)
            p_A_11 = (p_A_10 + p_A)
            p_A_12 = tl.make_block_ptr(base=p_A_11, shape=(adjLen, p_A_0, c16_i64), strides=(adjStep0, c256_i64, c1_i64), offsets=(adj0, v8, c0_i32), block_shape=(16, 16, 16), order=(2, 0, 1))
            b_A_13 = tl.load(p_A_12, boundary_check=(1, 2), padding_option='zero')
            b_A_14 = b_A_6 + b_A_13
            b_A_6 = b_A_14
        b_A = b_A_6
        p_A2 = v5 * c16_i32
        p_A2_1 = p_A2 + v4
        p_A2_2 = p_A2_1 * c64_i32
        p_A2_3 = (A2 + p_A2_2)
        p_A2_4 = T.to(tl.int64)
        p_A2_5 = tl.make_block_ptr(base=p_A2_3, shape=(adjLen, p_A2_4, c64_i64), strides=(adjStep1, c1024_i64, c1_i64), offsets=(adj0, v8, v7), block_shape=(16, 16, 16), order=(2, 0, 1))
        tl.store(p_A2_5, b_A, boundary_check=(1, 2))
        return
