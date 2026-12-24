"""Reconstructed from merged.ttir for gc113.

Specialized to spec.json and physical grid (8, 32, 1).
Original source and license information are in kernels.py and NOTICE.
TTIR SHA256 042a674b86b635dea7b3620ee09df47b42e4fffcadae432d6ef1da382bcd8b62
"""
import triton
import triton.language as tl


@triton.jit
def addcmul_bwd_kernel1(
    ixr,
    ixw,
    ixk,
    ixv,
    ixa,
    ixg,
    dxr,
    dxw,
    dxk,
    dxv,
    dxa,
    dxg,
    ghidden,
    gx,
    use_xg: tl.constexpr,
    T,
    T_OFFSET,
    BT: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    DTYPE: tl.constexpr,
):
    cst = tl.full((1, 64), 0.000000e+00, tl.float32)
    cst_0 = tl.full((32, 64), 0.000000e+00, tl.float32)
    x_idx = tl.full((32, 1), 64, tl.int32)
    mask_d = tl.full((1, 64), 64, tl.int32)
    c64_i32 = tl.full((), 64, tl.int32)
    c8_i32 = tl.full((), 8, tl.int32)
    v0 = tl.program_id(0)
    physical = tl.program_id(1)
    extent = tl.full((), 4, tl.int32)
    v1 = physical * extent
    t_idx = v1 * c8_i32
    t_idx_1 = T_OFFSET + t_idx
    t_idx_2 = tl.arange(0, 32)
    t_idx_3 = tl.expand_dims(t_idx_2, 1)
    t_idx_4 = tl.broadcast_to(t_idx_1, (32, 1))
    t_idx_5 = t_idx_4 + t_idx_3
    mask_t = T + T_OFFSET
    mask_t_6 = tl.broadcast_to(mask_t, (32, 1))
    mask_t_7 = t_idx_5 < mask_t_6
    d_idx = tl.arange(0, 64)
    d_idx_8 = tl.expand_dims(d_idx, 0)
    mask_d_9 = d_idx_8 < mask_d
    mask = tl.broadcast_to(mask_t_7, (32, 64))
    mask_10 = tl.broadcast_to(mask_d_9, (32, 64))
    mask_11 = mask & mask_10
    offset_base = v0 * mask_t
    offset_base_12 = offset_base * c64_i32
    x_idx_13 = t_idx_5 * x_idx
    x_idx_14 = tl.broadcast_to(offset_base_12, (32, 1))
    x_idx_15 = x_idx_14 + x_idx_13
    x_idx_16 = tl.broadcast_to(x_idx_15, (32, 64))
    x_idx_17 = tl.broadcast_to(d_idx_8, (32, 64))
    x_idx_18 = x_idx_16 + x_idx_17
    b_dxr = tl.broadcast_to(dxr, (32, 64))
    b_dxr_19 = x_idx_18.to(tl.uint32).to(tl.int64)
    b_dxr_20 = (b_dxr + b_dxr_19)
    b_dxr_21 = tl.load(b_dxr_20, mask=mask_11, other=cst_0)
    b_dxw = tl.broadcast_to(dxw, (32, 64))
    b_dxw_22 = (b_dxw + b_dxr_19)
    b_dxw_23 = tl.load(b_dxw_22, mask=mask_11, other=cst_0)
    b_dxk = tl.broadcast_to(dxk, (32, 64))
    b_dxk_24 = (b_dxk + b_dxr_19)
    b_dxk_25 = tl.load(b_dxk_24, mask=mask_11, other=cst_0)
    b_dxv = tl.broadcast_to(dxv, (32, 64))
    b_dxv_26 = (b_dxv + b_dxr_19)
    b_dxv_27 = tl.load(b_dxv_26, mask=mask_11, other=cst_0)
    b_dxa = tl.broadcast_to(dxa, (32, 64))
    b_dxa_28 = (b_dxa + b_dxr_19)
    b_dxa_29 = tl.load(b_dxa_28, mask=mask_11, other=cst_0)
    b_ixr = tl.broadcast_to(ixr, (1, 64))
    b_ixr_30 = (b_ixr + d_idx_8)
    b_ixr_31 = tl.load(b_ixr_30, mask=mask_d_9, other=cst)
    b_ixw = tl.broadcast_to(ixw, (1, 64))
    b_ixw_32 = (b_ixw + d_idx_8)
    b_ixw_33 = tl.load(b_ixw_32, mask=mask_d_9, other=cst)
    b_ixk = tl.broadcast_to(ixk, (1, 64))
    b_ixk_34 = (b_ixk + d_idx_8)
    b_ixk_35 = tl.load(b_ixk_34, mask=mask_d_9, other=cst)
    b_ixv = tl.broadcast_to(ixv, (1, 64))
    b_ixv_36 = (b_ixv + d_idx_8)
    b_ixv_37 = tl.load(b_ixv_36, mask=mask_d_9, other=cst)
    b_ixa = tl.broadcast_to(ixa, (1, 64))
    b_ixa_38 = (b_ixa + d_idx_8)
    b_ixa_39 = tl.load(b_ixa_38, mask=mask_d_9, other=cst)
    g_hidden = b_dxr_21 + b_dxw_23
    g_hidden_40 = g_hidden + b_dxk_25
    g_hidden_41 = g_hidden_40 + b_dxv_27
    g_hidden_42 = g_hidden_41 + b_dxa_29
    g_x = tl.broadcast_to(b_ixr_31, (32, 64))
    g_x_43 = b_dxr_21 * g_x
    g_x_44 = tl.broadcast_to(b_ixw_33, (32, 64))
    g_x_45 = b_dxw_23 * g_x_44
    g_x_46 = g_x_43 + g_x_45
    g_x_47 = tl.broadcast_to(b_ixk_35, (32, 64))
    g_x_48 = b_dxk_25 * g_x_47
    g_x_49 = g_x_46 + g_x_48
    g_x_50 = tl.broadcast_to(b_ixv_37, (32, 64))
    g_x_51 = b_dxv_27 * g_x_50
    g_x_52 = g_x_49 + g_x_51
    g_x_53 = tl.broadcast_to(b_ixa_39, (32, 64))
    g_x_54 = b_dxa_29 * g_x_53
    g_x_55 = g_x_52 + g_x_54
    b_dxg = tl.broadcast_to(dxg, (32, 64))
    b_dxg_56 = (b_dxg + b_dxr_19)
    b_dxg_57 = tl.load(b_dxg_56, mask=mask_11, other=cst_0)
    b_ixg = tl.broadcast_to(ixg, (1, 64))
    b_ixg_58 = (b_ixg + d_idx_8)
    b_ixg_59 = tl.load(b_ixg_58, mask=mask_d_9, other=cst)
    g_hidden_60 = g_hidden_42 + b_dxg_57
    g_x_61 = tl.broadcast_to(b_ixg_59, (32, 64))
    g_x_62 = b_dxg_57 * g_x_61
    g_x_63 = g_x_55 + g_x_62
    v2 = tl.broadcast_to(ghidden, (32, 64))
    v3 = (v2 + b_dxr_19)
    tl.store(v3, g_hidden_60, mask=mask_11)
    v4 = tl.broadcast_to(gx, (32, 64))
    v5 = (v4 + b_dxr_19)
    tl.store(v5, g_x_63, mask=mask_11)
    return
