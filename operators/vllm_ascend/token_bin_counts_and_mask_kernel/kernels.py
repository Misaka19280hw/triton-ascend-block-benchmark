# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
# Triton-Ascend implementation of get_token_bin_counts_and_mask.
# Migrated from model_executor/layers/utils.get_token_bin_counts_and_mask.
# Reference: https://github.com/vllm-project/vllm-ascend/pull/6979

# Extracted from TritonAscendTest/vllm-ascend at 30d4b84c7da4c27d6a1b3c257896c12de8f8280b
# vllm_ascend/ops/triton/bincount.py (definition line 31)
# Standalone F1 adapter with benchmark-specific imports and dependencies.

import triton
import triton.language as tl
@triton.jit
def token_bin_counts_and_mask_kernel(
    tokens_ptr,
    tokens_batch_stride,
    tokens_seq_stride,
    batch_size,
    seq_len,
    vocab_size,
    bin_counts_ptr,
    tp_rank,
    counts_batch_stride,
    counts_vocab_stride,
    SEQ_BLOCK: tl.constexpr,
):
    """Count token occurrences per batch row.

    2D tiling:
      - axis=0: core/program group dimension
      - axis=1: block id dimension

    We linearize (batch_idx, seq_block_id) into a single global block id and
    distribute blocks across all programs to improve utilization when
    batch_size is small but seq_len is large (typical prefill).

    Tokens with value >= vocab_size (e.g. padding) are skipped.
    """
    pid0 = tl.program_id(axis=0)
    pid1 = tl.program_id(axis=1)
    progs = tl.num_programs(axis=0)

    vocab_start_idx = tp_rank * vocab_size
    n_seq_blocks = tl.cdiv(seq_len, SEQ_BLOCK)
    linear_block = pid1 * progs + pid0
    total_blocks = batch_size * n_seq_blocks
    if linear_block >= total_blocks:
        return

    batch_idx = linear_block // n_seq_blocks
    seq_block_id = linear_block - batch_idx * n_seq_blocks
    seq_start = seq_block_id * SEQ_BLOCK

    batch_tokens_start = tokens_ptr + batch_idx * tokens_batch_stride
    batch_counts_start = bin_counts_ptr + batch_idx * counts_batch_stride

    pos_offsets = seq_start + tl.arange(0, SEQ_BLOCK)
    pos_mask = pos_offsets < seq_len
    token = tl.load(
        batch_tokens_start + pos_offsets * tokens_seq_stride,
        mask=pos_mask,
        other=vocab_size + vocab_start_idx,
    )

    local_token = token - vocab_start_idx

    token_in_range = pos_mask & (token >= vocab_start_idx) & (local_token < vocab_size)

    count_ptr = batch_counts_start + local_token * counts_vocab_stride
    tl.atomic_add(count_ptr, 1, mask=token_in_range)
