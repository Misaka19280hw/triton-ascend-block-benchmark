# Adapt from https://github.com/fla-org/flash-linear-attention/blob/main/fla/modules/l2norm.py
# -*- coding: utf-8 -*-
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

# Extracted from TritonAscendTest/sgl-kernel-npu at 9b71a11897bc29322a1effd87c5d97eeac1eaa38
# python/sgl_kernel_npu/sgl_kernel_npu/fla/l2norm.py (definition line 42)
# Source excerpt only. Imports and enclosing module are omitted.

@triton.jit
def l2norm_fwd_kernel_opt(
    x,
    y,
    eps,
    NB,
    T,
    D,
    MBS,
    BT: tl.constexpr,
    BD: tl.constexpr,
):
    i_t = tl.program_id(0)
    num_sub_blocks = tl.cdiv(MBS, BT)
    base_offset = i_t * MBS

    for sub_block_idx in range(num_sub_blocks):
        sub_offset = base_offset + sub_block_idx * BT

        p_x = tl.make_block_ptr(x, (T, D), (D, 1), (sub_offset, 0), (BT, BD), (1, 0))
        b_x = tl.load(p_x, boundary_check=(0, 1)).to(tl.float32)
        b_var = tl.sum(b_x * b_x, axis=1)
        b_y = b_x * tl.rsqrt(b_var + eps)[:, None]
        p_y = tl.make_block_ptr(y, (T, D), (D, 1), (sub_offset, 0), (BT, BD), (1, 0))
        tl.store(p_y, b_y.to(p_y.dtype.element_ty), boundary_check=(0, 1))
