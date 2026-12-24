# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

# Extracted from TritonAscendTest/flash-linear-attention at 5752e83ce7e469cfc0a3145bf20d3c902b716d48
# fla/ops/rwkv7/fused_k_update.py (definition line 123)
# Standalone F1 adapter with benchmark-specific imports and dependencies.
# External decorators adapted for the frozen launch. See upstream/kernel.py.

import triton
import triton.language as tl

@triton.jit
def k_update_bwd_kernel_short(
    grad_out, k, a, ka,
    dk, da, dka,
    cu_seqlens,
    T, D,
    BT: tl.constexpr,
    BD: tl.constexpr,
    IS_VARLEN: tl.constexpr,
):
    i_b, i_t_base = tl.program_id(0), tl.program_id(1) * BT

    if IS_VARLEN:
        bos = tl.load(cu_seqlens + i_b).to(tl.int32)
        eos = tl.load(cu_seqlens + i_b + 1).to(tl.int32)
        seq_len = eos - bos
    else:
        bos = i_b * T
        eos = (i_b + 1) * T
        seq_len = T

    t_vec = i_t_base + tl.arange(0, BT)
    mask_t = t_vec < seq_len
    global_t_vec = bos + t_vec

    o_d = tl.arange(0, BD)[None, :]
    m_d = o_d < D
    off = global_t_vec[:, None] * D + o_d

    b_go = tl.load(grad_out + off, mask=mask_t[:, None] & m_d, other=0.).to(tl.float32)
    b_k = tl.load(k + off, mask=mask_t[:, None] & m_d, other=0.).to(tl.float32)
    b_a = tl.load(a + off, mask=mask_t[:, None] & m_d, other=0.).to(tl.float32)
    b_ka = tl.load(ka + o_d, mask=m_d, eviction_policy='evict_last').to(tl.float32)  # [1, BD]

    dk_vec = b_go * (1 + (b_a - 1) * b_ka)
    da_vec = b_go * b_k * b_ka
    dka_vec = b_go * b_k * (b_a - 1)
    tl.store(dk + off, dk_vec.to(dk.dtype.element_ty), mask=mask_t[:, None] & m_d)
    tl.store(da + off, da_vec.to(da.dtype.element_ty), mask=mask_t[:, None] & m_d)
    tl.store(dka + off, dka_vec.to(dka.dtype.element_ty), mask=mask_t[:, None] & m_d)


import inspect
from fla_pinned_cache import fla_cache_autotune
autotune_cache_kwargs={'cache_results':True} if 'cache_results' in inspect.signature(triton.autotune).parameters else {}
USE_CUDA_GRAPH=False
NUM_WARPS_AUTOTUNE=[1,2,4,8,16,32]
BS_LIST=[16,32]
tune=triton.autotune(configs=[triton.Config({'BT': BT}, num_warps=w, num_stages=s) for w in [2,4,8,16,32] for s in [1, 2, 3] for BT in [2, 4, 8]], key=['BD'], **autotune_cache_kwargs)(k_update_bwd_kernel_short)
