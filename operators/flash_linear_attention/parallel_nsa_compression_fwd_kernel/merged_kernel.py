"""Reconstructed from merged.ttir for gc098.

Specialized to spec.json and physical grid (78, 1, 2).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 f8b1063655ff03b027f9a0462fd9e715171ac002332bc1c7ecc75ce0f61e30f1
"""
import triton
import triton.language as tl


@triton.jit
def parallel_nsa_compression_fwd_kernel(
    q,
    k,
    v,
    o,
    lse,
    scale,
    cu_seqlens,
    token_indices,
    chunk_offsets,
    T,
    H: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BC: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    physical = tl.program_id(0)
    num_singles = tl.full((), 15, tl.int32)
    nlanes = tl.full((), 16, tl.int32)
    is_single = physical < num_singles
    if is_single:
        old_cst = tl.full((16,), 0.000000e+00, tl.float32)
        old_c63_i32 = tl.full((), 63, tl.int32)
        old_c1024_i32 = tl.full((), 1024, tl.int32)
        old_cst_0 = tl.full((16, 64), float("-inf"), tl.float32)
        old_cst_1 = tl.full((16, 64), 0.000000e+00, tl.float32)
        old_b_m = tl.full((16,), float("-inf"), tl.float32)
        old_c0_i32 = tl.full((), 0, tl.int32)
        old_c1_i64 = tl.full((), 1, tl.int64)
        old_c64_i64 = tl.full((), 64, tl.int64)
        old_c16_i64 = tl.full((), 16, tl.int64)
        old_c64_i32 = tl.full((), 64, tl.int32)
        old_c16_i32 = tl.full((), 16, tl.int32)
        old_c1_i32 = tl.full((), 1, tl.int32)
        old_1 = tl.program_id(1)
        old_2 = tl.program_id(2)
        old_3 = old_2 * T
        old_boc = T + old_c63_i32
        old_boc_2 = old_boc // old_c64_i32
        old_boc_3 = old_2 * old_boc_2
        old_p_q = old_3 + physical
        old_p_q_4 = old_p_q * old_c1024_i32
        old_p_q_5 = (q + old_p_q_4)
        old_p_q_6 = tl.make_block_ptr(base=old_p_q_5, shape=(old_c16_i64, old_c64_i64), strides=(old_c64_i64, old_c1_i64), offsets=(old_c0_i32, old_c0_i32), block_shape=(16, 64), order=(1, 0))
        old_b_q = tl.load(old_p_q_6, boundary_check=(0, 1), padding_option='zero')
        old_b_q_7 = old_b_q.to(tl.float32)
        old_b_q_8 = tl.broadcast_to(scale, (16, 64))
        old_b_q_9 = old_b_q_7 * old_b_q_8
        old_b_q_10 = old_b_q_9.to(tl.float16)
        old_NC = physical + old_c1_i32
        old_NC_11 = old_NC // old_c64_i32
        old_p_o = (o + old_p_q_4)
        old_p_o_12 = old_1 * old_c64_i32
        old_p_o_13 = tl.make_block_ptr(base=old_p_o, shape=(old_c16_i64, old_c64_i64), strides=(old_c64_i64, old_c1_i64), offsets=(old_c0_i32, old_p_o_12), block_shape=(16, 64), order=(1, 0))
        old_o_c = tl.arange(0, 64)
        old_p_k = old_boc_3 * old_c64_i32
        old_p_k_14 = (k + old_p_k)
        old_p_k_15 = old_boc_2.to(tl.int64)
        old_p_v = (v + old_p_k)
        old_b_s = tl.broadcast_to(old_NC_11, (64,))
        old_b_o_16, old_b_m_17, old_b_acc = old_cst_1, old_b_m, old_cst
        for old_i_c in tl.range(old_c0_i32, old_NC_11, old_c64_i32):
            old_o_c_18 = tl.broadcast_to(old_i_c, (64,))
            old_o_c_19 = old_o_c_18 + old_o_c
            old_p_k_20 = tl.make_block_ptr(base=old_p_k_14, shape=(old_c64_i64, old_p_k_15), strides=(old_c1_i64, old_c64_i64), offsets=(old_c0_i32, old_i_c), block_shape=(64, 64), order=(0, 1))
            old_p_v_21 = tl.make_block_ptr(base=old_p_v, shape=(old_p_k_15, old_c64_i64), strides=(old_c64_i64, old_c1_i64), offsets=(old_i_c, old_p_o_12), block_shape=(64, 64), order=(1, 0))
            old_b_k = tl.load(old_p_k_20, boundary_check=(0, 1), padding_option='zero')
            old_b_v = tl.load(old_p_v_21, boundary_check=(0, 1), padding_option='zero')
            old_b_s_22 = tl.dot(old_b_q_10, old_b_k, acc=old_cst_1, input_precision="ieee", out_dtype=tl.float32)
            old_b_s_23 = old_o_c_19 < old_b_s
            old_b_s_24 = tl.expand_dims(old_b_s_23, 0)
            old_b_s_25 = tl.broadcast_to(old_b_s_24, (16, 64))
            old_b_s_26 = tl.where(old_b_s_25, old_b_s_22, old_cst_0)
            old_8 = tl.max(old_b_s_26, axis=1)
            old_9 = tl.maximum(old_b_m_17, old_8)
            old_b_r = old_b_m_17 - old_9
            old_b_r_27 = tl.exp(old_b_r)
            old_b_p = tl.expand_dims(old_9, 1)
            old_b_p_28 = tl.broadcast_to(old_b_p, (16, 64))
            old_b_p_29 = old_b_s_26 - old_b_p_28
            old_b_p_30 = tl.exp(old_b_p_29)
            old_b_acc_31 = old_b_acc * old_b_r_27
            old_b_acc_32 = tl.sum(old_b_p_30, axis=1)
            old_b_acc_33 = old_b_acc_31 + old_b_acc_32
            old_b_o_34 = tl.expand_dims(old_b_r_27, 1)
            old_b_o_35 = tl.broadcast_to(old_b_o_34, (16, 64))
            old_b_o_36 = old_b_o_16 * old_b_o_35
            old_b_o_37 = old_b_p_30.to(tl.float16)
            old_b_o_38 = tl.dot(old_b_o_37, old_b_v, acc=old_b_o_36, input_precision="ieee", out_dtype=tl.float32)
            old_b_o_16, old_b_m_17, old_b_acc = old_b_o_38, old_9, old_b_acc_33
        old_b_o_result0, old_b_o_result1, old_b_o_result2 = old_b_o_16, old_b_m_17, old_b_acc
        old_4 = old_NC_11 == old_c0_i32
        if old_4:
            old_5_result0, old_5_result1 = old_b_o_result0, old_cst
        else:
            old_b_o_16__r1 = tl.expand_dims(old_b_o_result2, 1)
            old_b_o_17 = tl.broadcast_to(old_b_o_16__r1, (16, 64))
            old_b_o_18 = old_b_o_result0 / old_b_o_17
            old_b_lse = tl.log(old_b_o_result2)
            old_b_lse_19 = old_b_o_result1 + old_b_lse
            old_5_result0, old_5_result1 = old_b_o_18, old_b_lse_19
        old_6 = old_5_result0.to(tl.float16)
        tl.store(old_p_o_13, old_6, boundary_check=(0, 1))
        old_7 = old_1 == old_c0_i32
        if old_7:
            old_8__r1 = old_p_q * old_c16_i32
            old_9__r1 = (lse + old_8__r1)
            old_10 = tl.arange(0, 16)
            old_11 = tl.broadcast_to(old_9__r1, (16,))
            old_12 = (old_11 + old_10)
            tl.store(old_12, old_5_result1)
    else:
        full = physical - num_singles
        offset = full * nlanes
        group_base = offset + num_singles
        new_cst = tl.full((256,), 0.000000e+00, tl.float32)
        new_c63_i32 = tl.full((), 63, tl.int32)
        new_c1024_i32 = tl.full((), 1024, tl.int32)
        new_cst_0 = tl.full((256, 64), float("-inf"), tl.float32)
        new_cst_1 = tl.full((256, 64), 0.000000e+00, tl.float32)
        new_b_m = tl.full((256,), float("-inf"), tl.float32)
        new_c0_i32 = tl.full((), 0, tl.int32)
        new_c1_i64 = tl.full((), 1, tl.int64)
        new_c64_i64 = tl.full((), 64, tl.int64)
        new_c16_i64 = tl.full((), 256, tl.int64)
        new_c64_i32 = tl.full((), 64, tl.int32)
        new_c16_i32 = tl.full((), 16, tl.int32)
        new_c1_i32 = tl.full((), 1, tl.int32)
        new_1 = tl.program_id(1)
        new_2 = tl.program_id(2)
        new_3 = new_2 * T
        new_boc = T + new_c63_i32
        new_boc_2 = new_boc // new_c64_i32
        new_boc_3 = new_2 * new_boc_2
        new_p_q = new_3 + group_base
        new_p_q_4 = new_p_q * new_c1024_i32
        new_p_q_5 = (q + new_p_q_4)
        new_p_q_6 = tl.make_block_ptr(base=new_p_q_5, shape=(new_c16_i64, new_c64_i64), strides=(new_c64_i64, new_c1_i64), offsets=(new_c0_i32, new_c0_i32), block_shape=(256, 64), order=(1, 0))
        new_b_q = tl.load(new_p_q_6, boundary_check=(0, 1), padding_option='zero')
        new_b_q_7 = new_b_q.to(tl.float32)
        new_b_q_8 = tl.broadcast_to(scale, (256, 64))
        new_b_q_9 = new_b_q_7 * new_b_q_8
        new_b_q_10 = new_b_q_9.to(tl.float16)
        new_NC = group_base + new_c1_i32
        new_NC_11 = new_NC // new_c64_i32
        new_p_o = (o + new_p_q_4)
        new_p_o_12 = new_1 * new_c64_i32
        new_p_o_13 = tl.make_block_ptr(base=new_p_o, shape=(new_c16_i64, new_c64_i64), strides=(new_c64_i64, new_c1_i64), offsets=(new_c0_i32, new_p_o_12), block_shape=(256, 64), order=(1, 0))
        new_o_c = tl.arange(0, 64)
        new_p_k = new_boc_3 * new_c64_i32
        new_p_k_14 = (k + new_p_k)
        new_p_k_15 = new_boc_2.to(tl.int64)
        new_p_v = (v + new_p_k)
        new_b_s = tl.broadcast_to(new_NC_11, (64,))
        new_b_o_16, new_b_m_17, new_b_acc = new_cst_1, new_b_m, new_cst
        for new_i_c in tl.range(new_c0_i32, new_NC_11, new_c64_i32):
            new_o_c_18 = tl.broadcast_to(new_i_c, (64,))
            new_o_c_19 = new_o_c_18 + new_o_c
            new_p_k_20 = tl.make_block_ptr(base=new_p_k_14, shape=(new_c64_i64, new_p_k_15), strides=(new_c1_i64, new_c64_i64), offsets=(new_c0_i32, new_i_c), block_shape=(64, 64), order=(0, 1))
            new_p_v_21 = tl.make_block_ptr(base=new_p_v, shape=(new_p_k_15, new_c64_i64), strides=(new_c64_i64, new_c1_i64), offsets=(new_i_c, new_p_o_12), block_shape=(64, 64), order=(1, 0))
            new_b_k = tl.load(new_p_k_20, boundary_check=(0, 1), padding_option='zero')
            new_b_v = tl.load(new_p_v_21, boundary_check=(0, 1), padding_option='zero')
            new_b_s_22 = tl.dot(new_b_q_10, new_b_k, acc=new_cst_1, input_precision="ieee", out_dtype=tl.float32)
            new_b_s_23 = new_o_c_19 < new_b_s
            new_b_s_24 = tl.expand_dims(new_b_s_23, 0)
            new_b_s_25 = tl.broadcast_to(new_b_s_24, (256, 64))
            new_b_s_26 = tl.where(new_b_s_25, new_b_s_22, new_cst_0)
            new_8 = tl.max(new_b_s_26, axis=1)
            new_9 = tl.maximum(new_b_m_17, new_8)
            new_b_r = new_b_m_17 - new_9
            new_b_r_27 = tl.exp(new_b_r)
            new_b_p = tl.expand_dims(new_9, 1)
            new_b_p_28 = tl.broadcast_to(new_b_p, (256, 64))
            new_b_p_29 = new_b_s_26 - new_b_p_28
            new_b_p_30 = tl.exp(new_b_p_29)
            new_b_acc_31 = new_b_acc * new_b_r_27
            new_b_acc_32 = tl.sum(new_b_p_30, axis=1)
            new_b_acc_33 = new_b_acc_31 + new_b_acc_32
            new_b_o_34 = tl.expand_dims(new_b_r_27, 1)
            new_b_o_35 = tl.broadcast_to(new_b_o_34, (256, 64))
            new_b_o_36 = new_b_o_16 * new_b_o_35
            new_b_o_37 = new_b_p_30.to(tl.float16)
            new_b_o_38 = tl.dot(new_b_o_37, new_b_v, acc=new_b_o_36, input_precision="ieee", out_dtype=tl.float32)
            new_b_o_16, new_b_m_17, new_b_acc = new_b_o_38, new_9, new_b_acc_33
        new_b_o_result0, new_b_o_result1, new_b_o_result2 = new_b_o_16, new_b_m_17, new_b_acc
        new_4 = new_NC_11 == new_c0_i32
        if new_4:
            new_5_result0, new_5_result1 = new_b_o_result0, new_cst
        else:
            new_b_o_16__r1 = tl.expand_dims(new_b_o_result2, 1)
            new_b_o_17 = tl.broadcast_to(new_b_o_16__r1, (256, 64))
            new_b_o_18 = new_b_o_result0 / new_b_o_17
            new_b_lse = tl.log(new_b_o_result2)
            new_b_lse_19 = new_b_o_result1 + new_b_lse
            new_5_result0, new_5_result1 = new_b_o_18, new_b_lse_19
        new_6 = new_5_result0.to(tl.float16)
        tl.store(new_p_o_13, new_6, boundary_check=(0, 1))
        new_7 = new_1 == new_c0_i32
        if new_7:
            new_8__r1 = new_p_q * new_c16_i32
            new_9__r1 = (lse + new_8__r1)
            new_10 = tl.arange(0, 256)
            new_11 = tl.broadcast_to(new_9__r1, (256,))
            new_12 = (new_11 + new_10)
            tl.store(new_12, new_5_result1)
    return
