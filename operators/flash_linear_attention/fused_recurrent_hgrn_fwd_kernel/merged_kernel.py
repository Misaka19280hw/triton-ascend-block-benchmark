"""Reconstructed from merged.ttir for fl096.

Specialized to spec.json and physical grid (1, 56, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 713c17e81ba624d56afa8730e7eb28cddeeeb3d57d08411d6102b5157156da38
"""
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['T'])
def fused_recurrent_hgrn_fwd_kernel(
    x,
    g,
    o,
    h0,
    ht,
    cu_seqlens,
    T,
    D: tl.constexpr,
    BD: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    cst = tl.full((512,), 0.000000e+00, tl.float32)
    c1_i32 = tl.full((), 1, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst_0 = tl.full((512,), 512, tl.int32)
    c512_i32 = tl.full((), 512, tl.int32)
    c128_i32 = tl.full((), 128, tl.int32)
    mergedx = tl.program_id(0)
    factorx = tl.full((), 4, tl.int32)
    v0 = mergedx * factorx
    v1 = tl.program_id(1)
    v2 = v1 * T
    o_d = v0 * c128_i32
    o_d_1 = tl.arange(0, 512)
    o_d_2 = tl.broadcast_to(o_d, (512,))
    o_d_3 = o_d_2 + o_d_1
    mask = o_d_3 < cst_0
    p_x = v2 * c512_i32
    p_x_4 = (x + p_x)
    p_x_5 = tl.broadcast_to(p_x_4, (512,))
    p_x_6 = (p_x_5 + o_d_3)
    p_g = (g + p_x)
    p_g_7 = tl.broadcast_to(p_g, (512,))
    p_g_8 = (p_g_7 + o_d_3)
    p_o = (o + p_x)
    p_o_9 = tl.broadcast_to(p_o, (512,))
    p_o_10 = (p_o_9 + o_d_3)
    p_x_11, p_g_12, p_o_13, b_h_14 = p_x_6, p_g_8, p_o_10, cst
    for _ in tl.range(c0_i32, T, c1_i32):
        b_x = tl.load(p_x_11, mask=mask, other=cst)
        b_g = tl.load(p_g_12, mask=mask, other=cst)
        b_h_15 = tl.exp(b_g)
        b_h_16 = b_h_15 * b_h_14
        b_h_17 = b_h_16 + b_x
        tl.store(p_o_13, b_h_17, mask=mask)
        p_x_18 = (p_x_11 + cst_0)
        p_g_19 = (p_g_12 + cst_0)
        p_o_20 = (p_o_13 + cst_0)
        p_x_11, p_g_12, p_o_13, b_h_14 = p_x_18, p_g_19, p_o_20, b_h_17
    b_h_result0, b_h_result1, b_h_result2, b_h_result3 = p_x_11, p_g_12, p_o_13, b_h_14
    return
