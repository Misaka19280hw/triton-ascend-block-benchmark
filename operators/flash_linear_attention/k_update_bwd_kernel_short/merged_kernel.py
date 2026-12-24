"""Reconstructed from merged.ttir for gc115.

Specialized to spec.json and physical grid (32, 4, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 ab69a7a6ce709884f09a2bba117549e07c9bba6e54d75d51067d69b73ef05df0
"""
import triton
import triton.language as tl


@triton.jit
def k_update_bwd_kernel_short(
    grad_out,
    k,
    a,
    ka,
    dk,
    da,
    dka,
    cu_seqlens,
    T,
    D,
    BT: tl.constexpr,
    BD: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    b_ka = tl.full((1, 64), 0.000000e+00, tl.float16)
    cst = tl.full((128, 64), 0.000000e+00, tl.float16)
    cst_0 = tl.full((128, 64), 1.000000e+00, tl.float32)
    c8_i32 = tl.full((), 8, tl.int32)
    v0 = tl.program_id(0)
    adjRoot = tl.program_id(1)
    adjFactor = tl.full((), 16, tl.int32)
    v1 = adjRoot * adjFactor
    v2 = v1 * c8_i32
    bos = v0 * T
    t_vec = tl.arange(0, 128)
    t_vec_1 = tl.broadcast_to(v2, (128,))
    t_vec_2 = t_vec_1 + t_vec
    mask_t = tl.broadcast_to(T, (128,))
    mask_t_3 = t_vec_2 < mask_t
    global_t_vec = tl.broadcast_to(bos, (128,))
    global_t_vec_4 = global_t_vec + t_vec_2
    o_d = tl.arange(0, 64)
    o_d_5 = tl.expand_dims(o_d, 0)
    m_d = tl.broadcast_to(D, (1, 64))
    m_d_6 = o_d_5 < m_d
    off = tl.expand_dims(global_t_vec_4, 1)
    off_7 = tl.broadcast_to(D, (128, 1))
    off_8 = off * off_7
    off_9 = tl.broadcast_to(off_8, (128, 64))
    off_10 = tl.broadcast_to(o_d_5, (128, 64))
    off_11 = off_9 + off_10
    b_go = tl.expand_dims(mask_t_3, 1)
    b_go_12 = tl.broadcast_to(b_go, (128, 64))
    b_go_13 = tl.broadcast_to(m_d_6, (128, 64))
    b_go_14 = b_go_12 & b_go_13
    b_go_15 = tl.broadcast_to(grad_out, (128, 64))
    b_go_16 = (b_go_15 + off_11)
    b_go_17 = tl.load(b_go_16, mask=b_go_14, other=cst)
    b_go_18 = b_go_17.to(tl.float32)
    b_k = tl.broadcast_to(k, (128, 64))
    b_k_19 = (b_k + off_11)
    b_k_20 = tl.load(b_k_19, mask=b_go_14, other=cst)
    b_k_21 = b_k_20.to(tl.float32)
    b_a = tl.broadcast_to(a, (128, 64))
    b_a_22 = (b_a + off_11)
    b_a_23 = tl.load(b_a_22, mask=b_go_14, other=cst)
    b_a_24 = b_a_23.to(tl.float32)
    b_ka_25 = tl.broadcast_to(ka, (1, 64))
    b_ka_26 = (b_ka_25 + o_d_5)
    b_ka_27 = tl.load(b_ka_26, mask=m_d_6, other=b_ka, eviction_policy='evict_last')
    b_ka_28 = b_ka_27.to(tl.float32)
    dk_vec = b_a_24 - cst_0
    dk_vec_29 = tl.broadcast_to(b_ka_28, (128, 64))
    dk_vec_30 = dk_vec * dk_vec_29
    dk_vec_31 = dk_vec_30 + cst_0
    dk_vec_32 = b_go_18 * dk_vec_31
    da_vec = b_go_18 * b_k_21
    da_vec_33 = da_vec * dk_vec_29
    dka_vec = da_vec * dk_vec
    v3 = tl.broadcast_to(dk, (128, 64))
    v4 = (v3 + off_11)
    v5 = dk_vec_32.to(tl.float16)
    tl.store(v4, v5, mask=b_go_14)
    v6 = tl.broadcast_to(da, (128, 64))
    v7 = (v6 + off_11)
    v8 = da_vec_33.to(tl.float16)
    tl.store(v7, v8, mask=b_go_14)
    v9 = tl.broadcast_to(dka, (128, 64))
    v10 = (v9 + off_11)
    tl.store(v10, dka_vec, mask=b_go_14)
    return
