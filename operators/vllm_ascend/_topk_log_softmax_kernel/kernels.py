# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/sample/logprob.py.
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

# Extracted from TritonAscendTest/vllm-ascend at 30d4b84c7da4c27d6a1b3c257896c12de8f8280b
# vllm_ascend/worker/v2/sample/logprob.py (definition line 28)
# Standalone F1 adapter with benchmark-specific imports and dependencies.

import torch
import triton
import triton.language as tl

@triton.jit
def _topk_log_softmax_kernel(
    output_ptr,
    logits_ptr,
    logits_stride,
    topk_ids_ptr,
    topk,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
    PADDED_TOPK: tl.constexpr,
):
    req_idx = tl.program_id(0)
    row_ptr = logits_ptr + req_idx * logits_stride

    max_val = float("-inf")
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        logits = tl.load(row_ptr + block, mask=block < vocab_size, other=float("-inf"))
        max_val = tl.max(tl.maximum(logits, max_val, propagate_nan=tl.PropagateNan.ALL))
    max_val = max_val.to(tl.float32)  # type: ignore

    se = 0.0
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        logits = tl.load(row_ptr + block, mask=block < vocab_size, other=float("-inf"))
        logits = logits.to(tl.float32)
        e = tl.exp(logits - max_val)
        se += tl.sum(e)
    lse = tl.log(se)

    k_offset = tl.arange(0, PADDED_TOPK)
    k_mask = k_offset < topk
    topk_ids = tl.load(topk_ids_ptr + req_idx * topk + k_offset, mask=k_mask, other=0)

    logits = tl.load(row_ptr + topk_ids, mask=k_mask)
    logits = logits.to(tl.float32)
    o = logits - lse - max_val
    tl.store(output_ptr + req_idx * topk + k_offset, o, mask=k_mask)

ORIGINAL_NAME = '_topk_log_softmax_kernel'
CONFIG = {'V53-02': {'test': 'vllm-ascend/tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_compute_topk_logprobs.py',
            'case': 'test_compute_topk_logprobs(batch_size=96, vocab_size=1024, num_logprobs=0)',
            'scope': '原测',
            'status': '通过',
            'shapes': {'output_ptr': [[96, 1], 'float32', [1, 1]],
                       'logits_ptr': [[96, 1024], 'float32', [1024, 1]],
                       'topk_ids_ptr': [[96, 1], 'int64', [1, 1]]},
            'params': {'logits_stride': 1024,
                       'topk': 1,
                       'vocab_size': 1024,
                       'BLOCK_SIZE': 12944,
                       'PADDED_TOPK': 2},
            'grid': (96,),
            'merged_grid': (48,),
            'changes': {},
            'options': {'multibuffer': False}}}
