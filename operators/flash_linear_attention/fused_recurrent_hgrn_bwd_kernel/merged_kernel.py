"""Reconstructed from merged.ttir for fl097.

Specialized to spec.json and physical grid (1, 56, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 f5a38b126487e67dc160f4b891fd809b29b653e1267ee26fc6ce1de98646e5a3
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def fused_recurrent_hgrn_bwd_kernel(
    g,
    o,
    h0,
    dx,
    dg,
    do,
    dht,
    dh0,
    cu_seqlens,
    T,
    D: tl.constexpr,
    BD: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    USE_FINAL_STATE_GRADIENT: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    cst = tl.full((512,), -512, tl.int32)
    cst_0 = tl.full((512,), 0.000000e+00, tl.float32)
    c_neg1_i32 = tl.full((), -1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c2_i32 = tl.full((), 2, tl.int32)
    c1_i32 = tl.full((), 1, tl.int32)
    cst_1 = tl.full((512,), 512, tl.int32)
    c512_i32 = tl.full((), 512, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 4, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = v1 * T
    o_d = v0 * c128_i32
    o_d_2 = tl.arange(0, 512)
    o_d_3 = tl.broadcast_to(o_d, (512,))
    o_d_4 = o_d_3 + o_d_2
    mask = o_d_4 < cst_1
    p_g = v2 + T
    p_g_5 = p_g - c1_i32
    p_g_6 = p_g_5 * c512_i32
    p_g_7 = (g + p_g_6)
    p_g_8 = tl.broadcast_to(p_g_7, (512,))
    p_g_9 = (p_g_8 + o_d_4)
    p_o = p_g - c2_i32
    p_o_10 = p_o * c512_i32
    p_o_11 = (o + p_o_10)
    p_o_12 = tl.broadcast_to(p_o_11, (512,))
    p_o_13 = (p_o_12 + o_d_4)
    p_dx = (dx + p_g_6)
    p_dx_14 = tl.broadcast_to(p_dx, (512,))
    p_dx_15 = (p_dx_14 + o_d_4)
    p_dg = (dg + p_g_6)
    p_dg_16 = tl.broadcast_to(p_dg, (512,))
    p_dg_17 = (p_dg_16 + o_d_4)
    p_do = (do + p_g_6)
    p_do_18 = tl.broadcast_to(p_do, (512,))
    p_do_19 = (p_do_18 + o_d_4)
    v3 = T - c1_i32
    p_g_20, p_o_21, p_dx_22, p_dg_23, p_do_24, b_dh_25 = p_g_9, p_o_13, p_dx_15, p_dg_17, p_do_19, cst_0
    for arg6 in tl.range(c_neg1_i32, v3, c1_i32):
        b_g = v3 - arg6
        i = b_g + c_neg1_i32
        b_g_26 = tl.load(p_g_20, mask=mask, other=cst_0)
        b_do = tl.load(p_do_24, mask=mask, other=cst_0)
        v4 = i > c0_i32
        if v4:
            b_o = tl.load(p_o_21, mask=mask, other=cst_0)
            v5 = b_o
        else:
            v5 = cst_0
        b_dh_27 = b_dh_25 + b_do
        b_dh_28 = tl.exp(b_g_26)
        b_dh_29 = b_dh_27 * b_dh_28
        b_dg = b_dh_29 * v5
        tl.store(p_dx_22, b_dh_27, mask=mask)
        tl.store(p_dg_23, b_dg, mask=mask)
        p_g_30 = (p_g_20 + cst)
        p_o_31 = (p_o_21 + cst)
        p_dx_32 = (p_dx_22 + cst)
        p_dg_33 = (p_dg_23 + cst)
        p_do_34 = (p_do_24 + cst)
        p_g_20, p_o_21, p_dx_22, p_dg_23, p_do_24, b_dh_25 = p_g_30, p_o_31, p_dx_32, p_dg_33, p_do_34, b_dh_29
    b_dh_result0, b_dh_result1, b_dh_result2, b_dh_result3, b_dh_result4, b_dh_result5 = p_g_20, p_o_21, p_dx_22, p_dg_23, p_do_24, b_dh_25
    return
