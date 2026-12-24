"""Reconstructed from merged.ttir for lk069.

Specialized to spec.json and physical grid (128, 1, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 d70228e0c82008c182de5f6aa6ccb4b3815be93a56adbe708aaf2a4cbefebfae
"""
import triton
import triton.language as tl


@triton.jit
def _sparsemax_forward_kernel(
    x_ptr,
    x_stride_row,
    sorted_x_ptr,
    sorted_x_stride_row,
    sorted_x_cumsum_ptr,
    sorted_x_cumsum_row,
    o_ptr,
    o_stride_row,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr,
):
    c1024_i32 = tl.full((), 1024, tl.int32)
    c0_i32 = tl.full((), 0, tl.int32)
    cst = tl.full((1024,), 1.000000e+00, tl.float32)
    cst_0 = tl.full((), 1.000000e+00, tl.float32)
    cst_1 = tl.full((1024,), 1, tl.int32)
    cst_2 = tl.full((1024,), 0.000000e+00, tl.float32)
    cst_3 = tl.full((1024,), float("-inf"), tl.float32)
    cst_4 = tl.full((), 0.000000e+00, tl.float32)
    lpPid = tl.program_id(0)
    lpFactor = tl.full((), 4, tl.int32)
    lpBase = lpPid * lpFactor
    lpOffsets = tl.arange(0, 4)
    lpInitial = tl.broadcast_to(lpBase, (4,))
    pid_row = lpInitial + lpOffsets
    lp1 = tl.broadcast_to(x_stride_row, (4,))
    ptr_x_data_row = pid_row * lp1
    lp2 = tl.broadcast_to(x_ptr, (4,))
    ptr_x_data_row_5 = (lp2 + ptr_x_data_row)
    lp3 = tl.broadcast_to(sorted_x_stride_row, (4,))
    ptr_sorted_x_data_row = pid_row * lp3
    lp4 = tl.broadcast_to(sorted_x_ptr, (4,))
    ptr_sorted_x_data_row_6 = (lp4 + ptr_sorted_x_data_row)
    lp5 = tl.broadcast_to(sorted_x_cumsum_row, (4,))
    ptr_sorted_x_cumsum_row = pid_row * lp5
    lp6 = tl.broadcast_to(sorted_x_cumsum_ptr, (4,))
    ptr_sorted_x_cumsum_row_7 = (lp6 + ptr_sorted_x_cumsum_row)
    lp7 = tl.broadcast_to(o_stride_row, (4,))
    ptr_output_row = pid_row * lp7
    lp8 = tl.broadcast_to(o_ptr, (4,))
    ptr_output_row_8 = (lp8 + ptr_output_row)
    _offs = tl.arange(0, 1024)
    mask = tl.broadcast_to(n_cols, (1024,))
    lp9 = tl.expand_dims(ptr_sorted_x_data_row_6, 1)
    z_sorted_block = tl.broadcast_to(lp9, (4, 1024))
    lp10 = tl.expand_dims(ptr_sorted_x_cumsum_row_7, 1)
    cssv = tl.broadcast_to(lp10, (4, 1024))
    lp11 = tl.broadcast_to(cst_4, (4,))
    lp12 = tl.broadcast_to(cst_4, (4,))
    s, k_int_11 = lp11, lp12
    for base_offs in tl.range(c0_i32, n_cols, c1024_i32):
        offs = tl.broadcast_to(base_offs, (1024,))
        offs_12 = offs + _offs
        mask_13 = offs_12 < mask
        lp14 = tl.expand_dims(offs_12, 0)
        lp13 = tl.broadcast_to(lp14, (4, 1024))
        z_sorted_block_14 = (z_sorted_block + lp13)
        lp16 = tl.expand_dims(mask_13, 0)
        lp15 = tl.broadcast_to(lp16, (4, 1024))
        lp18 = tl.expand_dims(cst_3, 0)
        lp17 = tl.broadcast_to(lp18, (4, 1024))
        z_sorted_block_15 = tl.load(z_sorted_block_14, mask=lp15, other=lp17, cache_modifier='.ca')
        lp20 = tl.expand_dims(offs_12, 0)
        lp19 = tl.broadcast_to(lp20, (4, 1024))
        cssv_16 = (cssv + lp19)
        lp22 = tl.expand_dims(mask_13, 0)
        lp21 = tl.broadcast_to(lp22, (4, 1024))
        lp24 = tl.expand_dims(cst_2, 0)
        lp23 = tl.broadcast_to(lp24, (4, 1024))
        cssv_17 = tl.load(cssv_16, mask=lp21, other=lp23, cache_modifier='.ca')
        r = offs_12 + cst_1
        r_18 = r.to(tl.float32)
        safe_r = tl.where(mask_13, r_18, cst)
        lp26 = tl.expand_dims(cst, 0)
        lp25 = tl.broadcast_to(lp26, (4, 1024))
        t_vec = cssv_17 - lp25
        lp28 = tl.expand_dims(safe_r, 0)
        lp27 = tl.broadcast_to(lp28, (4, 1024))
        t_vec_19 = t_vec / lp27
        support = z_sorted_block_15 > t_vec_19
        lp30 = tl.expand_dims(mask_13, 0)
        lp29 = tl.broadcast_to(lp30, (4, 1024))
        support_20 = support & lp29
        k_int_21 = support_20.to(tl.int32)
        k_int_22 = tl.sum(k_int_21, axis=1)
        k_int_23 = k_int_22.to(tl.float32)
        k_int_24 = k_int_11 + k_int_23
        lp32 = tl.expand_dims(cst_2, 0)
        lp31 = tl.broadcast_to(lp32, (4, 1024))
        s_25 = tl.where(support_20, z_sorted_block_15, lp31)
        s_26 = tl.sum(s_25, axis=1)
        s_27 = s + s_26
        s, k_int_11 = s_27, k_int_24
    k_int_result0, k_int_result1 = s, k_int_11
    lp33 = tl.broadcast_to(cst_0, (4,))
    k_clamped_int = tl.maximum(k_int_result1, lp33)
    lp34 = tl.broadcast_to(cst_0, (4,))
    tau = k_int_result0 - lp34
    tau_9 = tau / k_clamped_int
    mask_10 = tl.broadcast_to(n_cols, (1024,))
    lp35 = tl.expand_dims(ptr_x_data_row_5, 1)
    x_block = tl.broadcast_to(lp35, (4, 1024))
    lp36 = tl.expand_dims(tau_9, 1)
    y = tl.broadcast_to(lp36, (4, 1024))
    lp37 = tl.expand_dims(ptr_output_row_8, 1)
    v0 = tl.broadcast_to(lp37, (4, 1024))
    for base_offs__r1 in tl.range(c0_i32, n_cols, c1024_i32):
        offs__r1 = tl.broadcast_to(base_offs__r1, (1024,))
        offs_11 = offs__r1 + _offs
        mask_12 = offs_11 < mask_10
        lp39 = tl.expand_dims(offs_11, 0)
        lp38 = tl.broadcast_to(lp39, (4, 1024))
        x_block_13 = (x_block + lp38)
        lp41 = tl.expand_dims(mask_12, 0)
        lp40 = tl.broadcast_to(lp41, (4, 1024))
        lp43 = tl.expand_dims(cst_2, 0)
        lp42 = tl.broadcast_to(lp43, (4, 1024))
        x_block_14 = tl.load(x_block_13, mask=lp40, other=lp42, cache_modifier='.ca')
        y_15 = x_block_14 - y
        lp45 = tl.expand_dims(cst_2, 0)
        lp44 = tl.broadcast_to(lp45, (4, 1024))
        y_16 = tl.maximum(y_15, lp44)
        lp47 = tl.expand_dims(offs_11, 0)
        lp46 = tl.broadcast_to(lp47, (4, 1024))
        v1 = (v0 + lp46)
        lp49 = tl.expand_dims(mask_12, 0)
        lp48 = tl.broadcast_to(lp49, (4, 1024))
        tl.store(v1, y_16, mask=lp48, cache_modifier='.cs')
    return
