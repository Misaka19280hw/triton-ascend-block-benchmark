# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# Extracted from TritonAscendTest/flash-linear-attention at 5752e83ce7e469cfc0a3145bf20d3c902b716d48
# fla/ops/attnres/fused.py (definition line 166)
# Source excerpt only. Imports and enclosing module are omitted.

@fla_cache_autotune(
    # bwd_dv carries more BL-axis reductions than fwd (b_dp, b_dp_w, b_dp_x, b_o_c1), plus a scattered dv store with no
    # fwd analogue; explore a wider grid along the per-thread = BD/num_warps contour (32, 64, 128).
    configs=[
        triton.Config({'BD': BD}, num_warps=num_warps, num_stages=num_stages)
        for BD, num_warps in [
            (64, 1),   (64, 2),
            (128, 1),  (128, 2),  (128, 4),
            (256, 2),  (256, 4),  (256, 8),
            (512, 4),  (512, 8),  (512, 16),
            (1024, 8), (1024, 16),
        ]
        for num_stages in [3, 4]
    ],
    key=['L', 'D', 'HAS_ONORM'],
    **autotune_cache_kwargs,
)
@triton.jit
def attnres_bwd_kernel_dv(
    q,
    res,     # int64 [L]
    w,
    ow,
    p,
    rstd,
    score_mean,
    o_rstd,
    do,
    dres,    # int64 [L]; data_ptr() of each per-source dv allocation
    dqw,
    dow_partial,
    N,
    scale: tl.constexpr,
    L: tl.constexpr,
    D: tl.constexpr,
    BL: tl.constexpr,
    BD: tl.constexpr,
    HAS_ONORM: tl.constexpr,
    DTYPE: tl.constexpr,
):
    i_n = tl.program_id(0).to(tl.int64)

    o_l = tl.arange(0, BL)
    m_l = o_l < L
    p_v = tl.load(res + o_l, mask=m_l, other=0).to(tl.pointer_type(DTYPE))
    # each residual storage is 16-byte aligned (the torch CUDA allocator is 256-byte aligned), so Triton can use wide loads.
    p_v = tl.multiple_of(p_v, 16)
    p_dv = tl.load(dres + o_l, mask=m_l, other=0).to(tl.pointer_type(DTYPE))
    p_dv = tl.multiple_of(p_dv, 16)

    p_p = tl.make_block_ptr(p + i_n, (L,), (N,), (0,), (BL,), (0,))
    p_rstd = tl.make_block_ptr(rstd + i_n, (L,), (N,), (0,), (BL,), (0,))
    p_score_mean = tl.make_block_ptr(score_mean + i_n, (L,), (N,), (0,), (BL,), (0,))
    # [BL]
    b_p = tl.load(p_p, boundary_check=(0,), padding_option="zero").to(tl.float32)
    b_rstd = tl.load(p_rstd, boundary_check=(0,), padding_option="zero").to(tl.float32)
    b_score_mean = tl.load(p_score_mean, boundary_check=(0,), padding_option="zero").to(tl.float32)

    # output RMSNorm bwd is folded into pass 1.
    # using fla's layernorm bwd factoring (`b_wdy = w * dy`), the mixed-gradient
    # formula from `fla/modules/layernorm.py` is:
    #
    #   b_do_pre = (b_o_wdy - b_o_xhat * b_o_c1) * b_o_rstd
    #              where b_o_wdy  = b_ow * b_do
    #                    b_o_xhat = b_o_pre * b_o_rstd
    #
    # plugging into the softmax-bwd's `b_dp[l] = sum_d v[l,d] * b_do_pre[d]`:
    #
    #   b_dp[l] = b_o_rstd * (sum_d v[l,d] * b_o_wdy[d] - b_o_c1 * sum_d v[l,d] * b_o_xhat[d])
    #           = b_o_rstd * (b_dp_w[l]                 - b_o_c1 * b_dp_x[l])
    #
    # `b_dp_w`, `b_dp_x`, `b_o_c1`, and `dow_partial` accumulate in the same D-loop that already loads `v` for `b_dp`.
    # no separate pre-pass is needed, and `v` is loaded only once across pass 1.
    b_o_rstd = tl.zeros([], dtype=tl.float32)
    b_o_c1 = tl.zeros([], dtype=tl.float32)
    b_dp_w = tl.zeros([BL], dtype=tl.float32)
    b_dp_x = tl.zeros([BL], dtype=tl.float32)
    if HAS_ONORM:
        b_o_rstd = tl.load(o_rstd + i_n).to(tl.float32)

    # [BL]
    b_dp = tl.zeros([BL], dtype=tl.float32)
    for i_d in range(0, D, BD):
        # [BD]
        o_d = i_d + tl.arange(0, BD)
        # hint that o_d is a contiguous stride-1 BD tile so Triton coalesces loads over the [BL, BD] pointer tile.
        # otherwise, `p_v[:, None] + offs[None, :]` looks opaque and becomes scattered loads.
        o_d = tl.max_contiguous(tl.multiple_of(o_d, BD), BD)
        m_d = o_d < D
        p_do = tl.make_block_ptr(do + i_n * D, (D,), (1,), (i_d,), (BD,), (0,))
        # [BL, BD] — pass 2 reloads the same v tile, so hint L2 to retain.
        b_v = tl.load(
            p_v[:, None] + (i_n * D + o_d[None, :]),
            mask=m_l[:, None] & m_d[None, :],
            other=0.0,
            eviction_policy="evict_last",
        ).to(tl.float32)
        # [BD]
        b_do = tl.load(p_do, boundary_check=(0,)).to(tl.float32)

        if HAS_ONORM:
            b_ow = tl.load(ow + o_d, mask=m_d, other=0.).to(tl.float32)
            # rebuild `b_o_pre` and `b_o_xhat` from the just-loaded `b_v` and saved softmax probs `b_p`.
            # reuse this `b_v` tile instead of loading v again.
            b_o_pre = tl.sum(b_v * b_p[:, None], axis=0)
            b_o_xhat = b_o_pre * b_o_rstd
            b_o_wdy = b_ow * b_do
            b_o_c1 += tl.sum(tl.where(m_d, b_o_xhat * b_o_wdy, 0.0), axis=0)
            b_dp_w += tl.sum(b_v * b_o_wdy[None, :], axis=1)
            b_dp_x += tl.sum(b_v * b_o_xhat[None, :], axis=1)
            p_dow = tl.make_block_ptr(dow_partial + i_n * D, (D,), (1,), (i_d,), (BD,), (0,))
            tl.store(p_dow, (b_o_xhat * b_do).to(p_dow.dtype.element_ty), boundary_check=(0,))
        else:
            b_dp += tl.sum(b_v * b_do[None, :], axis=1)

    if HAS_ONORM:
        b_o_c1 = b_o_c1 / D
        b_dp = b_o_rstd * (b_dp_w - b_o_c1 * b_dp_x)

    # softmax bwd via the standard delta trick: delta = sum_l p*dp = sum_d do*o.
    # [1]
    b_delta = tl.sum(b_p * b_dp, axis=0)
    # [BL]
    b_ds = b_p * (b_dp - b_delta) * scale

    for i_d in range(0, D, BD):
        # [BD]
        o_d = i_d + tl.arange(0, BD)
        # hint that o_d is a contiguous stride-1 BD tile so Triton coalesces loads over the [BL, BD] pointer tile.
        # otherwise, `p_v[:, None] + offs[None, :]` looks opaque and becomes scattered loads.
        o_d = tl.max_contiguous(tl.multiple_of(o_d, BD), BD)
        m_d = o_d < D
        m_v = m_l[:, None] & m_d[None, :]
        p_do = tl.make_block_ptr(do + i_n * D, (D,), (1,), (i_d,), (BD,), (0,))
        # [BL, BD]
        # last touch of this v tile; release the L2 line.
        b_v = tl.load(
            tl.multiple_of(p_v[:, None] + (i_n * D + o_d[None, :]), (1, 16)),
            mask=m_v,
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        # [BD]
        b_do = tl.load(p_do, boundary_check=(0,)).to(tl.float32)
        b_qw = tl.load(q + o_d, mask=m_d, other=0.).to(tl.float32) * tl.load(w + o_d, mask=m_d, other=0.).to(tl.float32)

        if HAS_ONORM:
            b_o_pre = tl.sum(b_v * b_p[:, None], axis=0)
            b_ow = tl.load(ow + o_d, mask=m_d, other=0.).to(tl.float32)
            b_o_xhat = b_o_pre * b_o_rstd
            b_do = (b_ow * b_do - b_o_xhat * b_o_c1) * b_o_rstd

        # [BL, BD]
        b_k = b_v * b_rstd[:, None]
        b_dv = b_p[:, None] * b_do[None, :] + b_ds[:, None] * b_rstd[:, None] * (
            b_qw[None, :] - b_k * b_score_mean[:, None]
        )

        p_dqw = tl.make_block_ptr(dqw + i_n * D, (D,), (1,), (i_d,), (BD,), (0,))
        tl.store(tl.multiple_of(p_dv[:, None] + (i_n * D + o_d[None, :]), (1, 16)), b_dv.to(DTYPE), mask=m_v)
        # [BD]
        tl.store(p_dqw, tl.sum(b_ds[:, None] * b_k, axis=0), boundary_check=(0,))
