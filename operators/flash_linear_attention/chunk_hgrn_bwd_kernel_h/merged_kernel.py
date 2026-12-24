"""Reconstructed from merged.ttir for fl094.

Specialized to spec.json and physical grid (1, 1, 56).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 833a042c07a7e41019648e9834c854e80a8e95b85043e8eb8d3f88c09123b840
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_hgrn_bwd_kernel_h(
    g,
    gc,
    dx,
    do,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    cst = tl.full((512,), -512, tl.int32)
    c_neg1_i32 = tl.full((), -1, tl.int32)
    cst_0 = tl.full((512,), 0.000000e+00, tl.float32)
    c1_i32 = tl.full((), 1, tl.int32)
    cst_1 = tl.full((512,), 512, tl.int32)
    c512_i32 = tl.full((), 512, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 4, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    o_d = v0 * c128_i32
    o_d_2 = tl.arange(0, 512)
    o_d_3 = tl.broadcast_to(o_d, (512,))
    o_d_4 = o_d_3 + o_d_2
    mask = o_d_4 < cst_1
    BC = v1 * c128_i32
    BC_5 = T - BC
    BC_6 = tl.minimum(BC_5, c128_i32)
    NT = tl.num_programs(1)
    p_g = v2 * T
    p_g_7 = p_g + BC
    p_g_8 = p_g_7 + BC_6
    p_g_9 = p_g_8 - c1_i32
    p_g_10 = p_g_9 * c512_i32
    p_g_11 = (g + p_g_10)
    p_g_12 = tl.broadcast_to(p_g_11, (512,))
    p_g_13 = (p_g_12 + o_d_4)
    p_gc = (gc + p_g_10)
    p_gc_14 = tl.broadcast_to(p_gc, (512,))
    p_gc_15 = (p_gc_14 + o_d_4)
    p_dx = (dx + p_g_10)
    p_dx_16 = tl.broadcast_to(p_dx, (512,))
    p_dx_17 = (p_dx_16 + o_d_4)
    p_do = (do + p_g_10)
    p_do_18 = tl.broadcast_to(p_do, (512,))
    p_do_19 = (p_do_18 + o_d_4)
    v3 = NT - c1_i32
    v4 = v1 == v3
    if v4:
        v5 = cst_0
    else:
        b_gc = p_g_7 + c128_i32
        b_gc_20 = b_gc * c512_i32
        b_gc_21 = (g + b_gc_20)
        b_gc_22 = tl.broadcast_to(b_gc_21, (512,))
        b_gc_23 = (b_gc_22 + o_d_4)
        b_gc_24 = tl.load(b_gc_23, mask=mask, other=cst_0)
        v5 = b_gc_24
    v6 = BC_6 - c1_i32
    p_g_20, p_gc_21, p_dx_22, p_do_23, b_gc__r1, b_dh_24 = p_g_13, p_gc_15, p_dx_17, p_do_19, v5, cst_0
    for arg5 in tl.range(c_neg1_i32, v6, c1_i32):
        tl.store(p_gc_21, b_gc__r1, mask=mask)
        b_g = tl.load(p_g_20, mask=mask, other=cst_0)
        b_do = tl.load(p_do_23, mask=mask, other=cst_0)
        b_gc_25 = b_gc__r1 + b_g
        b_dh_26 = b_dh_24 + b_do
        b_dh_27 = tl.exp(b_g)
        b_dh_28 = b_dh_26 * b_dh_27
        tl.store(p_dx_22, b_dh_26, mask=mask)
        p_g_29 = (p_g_20 + cst)
        p_gc_30 = (p_gc_21 + cst)
        p_dx_31 = (p_dx_22 + cst)
        p_do_32 = (p_do_23 + cst)
        p_g_20, p_gc_21, p_dx_22, p_do_23, b_gc__r1, b_dh_24 = p_g_29, p_gc_30, p_dx_31, p_do_32, b_gc_25, b_dh_28
    b_dh_result0, b_dh_result1, b_dh_result2, b_dh_result3, b_dh_result4, b_dh_result5 = p_g_20, p_gc_21, p_dx_22, p_do_23, b_gc__r1, b_dh_24
    return
