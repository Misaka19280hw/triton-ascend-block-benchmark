# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# Extracted from TritonAscendTest/flash-linear-attention at 5752e83ce7e469cfc0a3145bf20d3c902b716d48
# fla/ops/attnres/fused.py (definition line 47)
# Source excerpt only. Imports and enclosing module are omitted.

@fla_cache_autotune(
    configs=[
        triton.Config({'BD': BD}, num_warps=num_warps, num_stages=num_stages)
        for BD, num_warps in [(64, 1), (128, 2), (256, 4), (512, 4), (1024, 8)]
        for num_stages in [3, 4]
    ],
    key=['L', 'D', 'HAS_ONORM'],
    **autotune_cache_kwargs,
)
@triton.jit
def attnres_fwd_kernel(
    q,
    res,
    w,
    o,
    p,
    rstd,
    score_mean,
    ow,         # output rms weight, [D]; None when HAS_ONORM=False
    o_rstd,     # output rstd, [N]; None when HAS_ONORM=False
    N,
    L: tl.constexpr,
    D: tl.constexpr,
    eps: tl.constexpr,
    scale: tl.constexpr,
    BL: tl.constexpr,
    BD: tl.constexpr,
    HAS_ONORM: tl.constexpr,
    DTYPE: tl.constexpr,
):
    i_n = tl.program_id(0).to(tl.int64)

    # [BL]
    o_l = tl.arange(0, BL)
    m_l = o_l < L

    # one-time gather of source base pointers; reused across all D-loops below.
    p_v = tl.load(res + o_l, mask=m_l, other=0).to(tl.pointer_type(DTYPE))
    # each residual storage is 16-byte aligned (the torch CUDA allocator is 256-byte aligned), so Triton can use wide loads.
    p_v = tl.multiple_of(p_v, 16)

    # [BL]
    b_var = tl.zeros([BL], dtype=tl.float32)
    b_logits = tl.zeros([BL], dtype=tl.float32)
    for i_d in range(0, D, BD):
        # [BD]
        o_d = i_d + tl.arange(0, BD)
        # hint that o_d is a contiguous stride-1 BD tile so Triton coalesces loads over the [BL, BD] pointer tile.
        # otherwise, `p_v[:, None] + offs[None, :]` looks opaque and becomes scattered loads.
        o_d = tl.max_contiguous(tl.multiple_of(o_d, BD), BD)
        m_d = o_d < D
        # [BL, BD] gather: row l from source l's storage at offset i_n*D + o_d
        b_v = tl.load(p_v[:, None] + (i_n * D + o_d[None, :]), mask=m_l[:, None] & m_d[None, :], other=0.0).to(tl.float32)
        # [BD]
        b_qw = tl.load(q + o_d, mask=m_d, other=0.).to(tl.float32) * tl.load(w + o_d, mask=m_d, other=0.).to(tl.float32)

        b_var += tl.sum(b_v * b_v, axis=1)
        b_logits += tl.sum(b_v * b_qw[None, :], axis=1)

    # [BL]
    b_rstd = tl.rsqrt(b_var / D + eps)
    # save `score / D` so bwd_dv does not repeat the full LxD dot product for `sum_d (v * rstd) * (w * q)`.
    b_score = b_logits * b_rstd
    b_logits = b_score * scale
    b_logits = tl.where(m_l, b_logits, -float("inf"))
    b_logits = exp(b_logits - tl.max(b_logits, axis=0))
    # [BL]
    b_p = b_logits / tl.sum(b_logits, axis=0)

    p_rstd = tl.make_block_ptr(rstd + i_n, (L,), (N,), (0,), (BL,), (0,))
    p_score_mean = tl.make_block_ptr(score_mean + i_n, (L,), (N,), (0,), (BL,), (0,))
    p_p = tl.make_block_ptr(p + i_n, (L,), (N,), (0,), (BL,), (0,))
    tl.store(p_rstd, b_rstd.to(p_rstd.dtype.element_ty), boundary_check=(0,))
    tl.store(p_score_mean, (b_score / D).to(p_score_mean.dtype.element_ty), boundary_check=(0,))
    tl.store(p_p, b_p.to(p_p.dtype.element_ty), boundary_check=(0,))

    # second pass: compute `b_o = sum_l p_l * v_l`, write it to `o`, and optionally accumulate `b_o_var` for output rstd.
    # `o` is allocated in the residual dtype; the pass 2 -> pass 3 round trip goes through a dtype cast (rtne rounding),
    # which is fine since the final output is in that dtype anyway.  pass 3 normalizes in place.
    b_o_var = tl.zeros([], dtype=tl.float32)
    for i_d in range(0, D, BD):
        o_d = i_d + tl.arange(0, BD)
        # hint that o_d is a contiguous stride-1 BD tile so Triton coalesces loads over the [BL, BD] pointer tile.
        # otherwise, `p_v[:, None] + offs[None, :]` looks opaque and becomes scattered loads.
        o_d = tl.max_contiguous(tl.multiple_of(o_d, BD), BD)
        m_d = o_d < D
        p_o = tl.make_block_ptr(o + i_n * D, (D,), (1,), (i_d,), (BD,), (0,))
        # [BL, BD]
        b_v = tl.load(p_v[:, None] + (i_n * D + o_d[None, :]), mask=m_l[:, None] & m_d[None, :], other=0.0).to(tl.float32)
        # [BD]
        b_o = tl.sum(b_v * b_p[:, None], axis=0)
        tl.store(p_o, b_o.to(p_o.dtype.element_ty), boundary_check=(0,))
        if HAS_ONORM:
            b_o_var += tl.sum(tl.where(m_d, b_o * b_o, 0.0), axis=0)

    if HAS_ONORM:
        b_o_rstd = tl.rsqrt(b_o_var / D + eps)
        tl.store(o_rstd + i_n, b_o_rstd)
        # ensure pass-2 stores to `o` are visible before pass 3 reads them back.
        tl.debug_barrier()
        # third pass: load staged `o`, apply RMSNorm with `ow`, and write back to `o`.
        for i_d in range(0, D, BD):
            o_d = i_d + tl.arange(0, BD)
            m_d = o_d < D
            p_o = tl.make_block_ptr(o + i_n * D, (D,), (1,), (i_d,), (BD,), (0,))
            # [BD]
            b_o = tl.load(p_o, boundary_check=(0,)).to(tl.float32)
            b_ow = tl.load(ow + o_d, mask=m_d, other=0.).to(tl.float32)
            tl.store(p_o, (b_o * b_o_rstd * b_ow).to(p_o.dtype.element_ty), boundary_check=(0,))
