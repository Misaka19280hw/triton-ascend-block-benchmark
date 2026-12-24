"""Reconstructed from merged.ttir for fl063.

Specialized to spec.json and physical grid (1, 1, 16).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 31421b894cf0c94e4207aedc0c985ad3b71a4cee4452da268ed62db6b06981f2
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_dplr_fwd_kernel_h(
    kg,
    v,
    w,
    bg,
    u,
    v_new,
    gk,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    c15_i32 = tl.full((), 15, tl.int32)
    c256_i32 = tl.full((), 256, tl.int32)
    c8192_i32 = tl.full((), 8192, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst = tl.full((64,), 0.000000e+00, tl.float32)
    cst_0 = tl.full((64,), 64, tl.int32)
    cst_1 = tl.full((64, 128), 0.000000e+00, tl.float32)
    c512_i64 = tl.full((), 512, tl.int64)
    c256_i64 = tl.full((), 256, tl.int64)
    c1_i64 = tl.full((), 1, tl.int64)
    c128_i64 = tl.full((), 128, tl.int64)
    c64_i64 = tl.full((), 64, tl.int64)
    c16_i32 = tl.full((), 16, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c4_i32 = tl.full((), 4, tl.int32)
    v0 = tl.program_id(0)
    mergedy = tl.program_id(1)
    factory = tl.full((), 8, tl.int32)
    v1 = mergedy * factory
    v2 = tl.program_id(2)
    v3 = v2 // c4_i32
    v4 = v2 % c4_i32
    v5 = v3 * T
    NT = T + c15_i32
    NT_2 = NT // c16_i32
    boh = v3 * NT_2
    o_k = v0 * c64_i32
    o_k_3 = tl.arange(0, 64)
    o_k_4 = tl.broadcast_to(o_k, (64,))
    o_k_5 = o_k_4 + o_k_3
    p_h = v1 * c16_i32
    p_kg = v5 * c4_i32
    p_kg_6 = p_kg + v4
    p_kg_7 = p_kg_6 * c64_i32
    p_kg_8 = (kg + p_kg_7)
    p_kg_9 = T.to(tl.int64)
    p_bg = (bg + p_kg_7)
    p_w = (w + p_kg_7)
    p_v = p_kg_6 * c128_i32
    p_v_10 = (v + p_v)
    p_u = (u + p_v)
    p_v_new = (v_new + p_v)
    b_g_last = o_k_5 < cst_0
    b_g_last_11 = v4 * c64_i32
    b_h_12 = cst_1
    for i_t in tl.range(c0_i32, NT_2, c1_i32):
        p_h_13 = boh + i_t
        p_h_14 = p_h_13 * c4_i32
        p_h_15 = p_h_14 + v4
        p_h_16 = p_h_15 * c8192_i32
        p_h_17 = (h + p_h_16)
        p_h_18 = tl.make_block_ptr(base=p_h_17, shape=(c64_i64, c128_i64), strides=(c128_i64, c1_i64), offsets=(o_k, p_h), block_shape=(64, 128), order=(1, 0))
        v6 = b_h_12.to(tl.float16)
        tl.store(p_h_18, v6, boundary_check=(0, 1))
        v7 = i_t * c16_i32
        v8 = T - v7
        v9 = tl.minimum(v8, c16_i32)
        v10 = v9 + c15_i32
        v11 = v10 // c16_i32
        b_hc_34 = cst_1
        for i_c in tl.range(c0_i32, v11, c1_i32):
            p_kg_35 = i_c * c16_i32
            p_kg_36 = v7 + p_kg_35
            p_kg_37 = tl.make_block_ptr(base=p_kg_8, shape=(c64_i64, p_kg_9), strides=(c1_i64, c256_i64), offsets=(o_k, p_kg_36), block_shape=(64, 16), order=(0, 1))
            p_bg_38 = tl.make_block_ptr(base=p_bg, shape=(c64_i64, p_kg_9), strides=(c1_i64, c256_i64), offsets=(o_k, p_kg_36), block_shape=(64, 16), order=(0, 1))
            p_w_39 = tl.make_block_ptr(base=p_w, shape=(p_kg_9, c64_i64), strides=(c256_i64, c1_i64), offsets=(p_kg_36, o_k), block_shape=(16, 64), order=(1, 0))
            p_v_40 = tl.make_block_ptr(base=p_v_10, shape=(p_kg_9, c128_i64), strides=(c512_i64, c1_i64), offsets=(p_kg_36, p_h), block_shape=(16, 128), order=(1, 0))
            p_u_41 = tl.make_block_ptr(base=p_u, shape=(p_kg_9, c128_i64), strides=(c512_i64, c1_i64), offsets=(p_kg_36, p_h), block_shape=(16, 128), order=(1, 0))
            p_v_new_42 = tl.make_block_ptr(base=p_v_new, shape=(p_kg_9, c128_i64), strides=(c512_i64, c1_i64), offsets=(p_kg_36, p_h), block_shape=(16, 128), order=(1, 0))
            b_kg = tl.load(p_kg_37, boundary_check=(0, 1), padding_option='zero')
            b_v = tl.load(p_v_40, boundary_check=(0, 1), padding_option='zero')
            b_w = tl.load(p_w_39, boundary_check=(0, 1), padding_option='zero')
            b_bg = tl.load(p_bg_38, boundary_check=(0, 1), padding_option='zero')
            b_v2 = tl.load(p_u_41, boundary_check=(0, 1), padding_option='zero')
            b_v2_43 = b_v2.to(tl.float32)
            b_v2_44 = tl.dot(b_w, v6, acc=b_v2_43, input_precision="ieee", out_dtype=tl.float32)
            b_hc_45 = tl.dot(b_kg, b_v, acc=b_hc_34, input_precision="ieee", out_dtype=tl.float32)
            b_hc_46 = b_bg.to(tl.float32)
            b_hc_47 = tl.dot(b_hc_46, b_v2_44, acc=b_hc_45, input_precision="ieee", out_dtype=tl.float32)
            v12 = b_v2_44.to(tl.float16)
            tl.store(p_v_new_42, v12, boundary_check=(0, 1))
            b_hc_34 = b_hc_47
        b_hc = b_hc_34
        last_idx = i_t + c1_i32
        last_idx_19 = last_idx * c16_i32
        last_idx_20 = tl.minimum(last_idx_19, T)
        last_idx_21 = last_idx_20 - c1_i32
        b_g_last_22 = v5 + last_idx_21
        b_g_last_23 = b_g_last_22 * c256_i32
        b_g_last_24 = (gk + b_g_last_23)
        b_g_last_25 = (b_g_last_24 + b_g_last_11)
        b_g_last_26 = tl.broadcast_to(b_g_last_25, (64,))
        b_g_last_27 = (b_g_last_26 + o_k_5)
        b_g_last_28 = tl.load(b_g_last_27, mask=b_g_last, other=cst)
        b_h_29 = tl.expand_dims(b_g_last_28, 1)
        b_h_30 = tl.exp2(b_h_29)
        b_h_31 = tl.broadcast_to(b_h_30, (64, 128))
        b_h_32 = b_h_12 * b_h_31
        b_h_33 = b_h_32 + b_hc
        b_h_12 = b_h_33
    b_h = b_h_12
    return
