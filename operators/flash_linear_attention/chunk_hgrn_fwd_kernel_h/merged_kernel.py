"""Reconstructed from merged.ttir for fl092.

Specialized to spec.json and physical grid (1, 1, 56).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 3179f52200eb810ee276f5292ae72481ffa55d0e10ec22f1f7e772baab1f1305
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def chunk_hgrn_fwd_kernel_h(
    x,
    g,
    gc,
    o,
    h0,
    T,
    D: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
):
    cst = tl.full((512,), 0.000000e+00, tl.float32)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    c65536_i32 = tl.full((), 65536, tl.int32)
    cst_0 = tl.full((512,), 512, tl.int32)
    c512_i32 = tl.full((), 512, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 4, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = tl.program_id(2)
    o_d = v0 * c128_i32
    o_d_1 = tl.arange(0, 512)
    o_d_2 = tl.broadcast_to(o_d, (512,))
    o_d_3 = o_d_2 + o_d_1
    mask = o_d_3 < cst_0
    p_x = v2 * T
    p_x_4 = p_x * c512_i32
    p_x_5 = (x + p_x_4)
    p_x_6 = v1 * c65536_i32
    p_x_7 = (p_x_5 + p_x_6)
    p_x_8 = tl.broadcast_to(p_x_7, (512,))
    p_x_9 = (p_x_8 + o_d_3)
    p_g = (g + p_x_4)
    p_g_10 = (p_g + p_x_6)
    p_g_11 = tl.broadcast_to(p_g_10, (512,))
    p_g_12 = (p_g_11 + o_d_3)
    p_gc = (gc + p_x_4)
    p_gc_13 = (p_gc + p_x_6)
    p_gc_14 = tl.broadcast_to(p_gc_13, (512,))
    p_gc_15 = (p_gc_14 + o_d_3)
    p_o = (o + p_x_4)
    p_o_16 = (p_o + p_x_6)
    p_o_17 = tl.broadcast_to(p_o_16, (512,))
    p_o_18 = (p_o_17 + o_d_3)
    mask_t = v1 * c128_i32
    p_x_19, p_g_20, p_gc_21, p_o_22, b_h, b_gc_23 = p_x_9, p_g_12, p_gc_15, p_o_18, cst, cst
    for i in tl.range(c0_i32, c128_i32, c1_i32):
        mask_t_24 = mask_t + i
        mask_t_25 = mask_t_24 < T
        mask_t_26 = tl.broadcast_to(mask_t_25, (512,))
        mask_t_27 = mask & mask_t_26
        b_x = tl.load(p_x_19, mask=mask_t_27, other=cst)
        b_g = tl.load(p_g_20, mask=mask_t_27, other=cst)
        b_h_28 = tl.exp(b_g)
        b_h_29 = b_h_28 * b_h
        b_h_30 = b_h_29 + b_x
        b_gc_31 = b_gc_23 + b_g
        tl.store(p_gc_21, b_gc_31, mask=mask_t_27)
        tl.store(p_o_22, b_h_30, mask=mask_t_27)
        p_x_32 = (p_x_19 + cst_0)
        p_g_33 = (p_g_20 + cst_0)
        p_gc_34 = (p_gc_21 + cst_0)
        p_o_35 = (p_o_22 + cst_0)
        p_x_19, p_g_20, p_gc_21, p_o_22, b_h, b_gc_23 = p_x_32, p_g_33, p_gc_34, p_o_35, b_h_30, b_gc_31
    b_gc_result0, b_gc_result1, b_gc_result2, b_gc_result3, b_gc_result4, b_gc_result5 = p_x_19, p_g_20, p_gc_21, p_o_22, b_h, b_gc_23
    return
