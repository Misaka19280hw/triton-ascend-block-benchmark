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
# vllm_ascend/worker/v2/sample/logprob.py (definition line 87)
# Source excerpt only. Imports and enclosing module are omitted.

@triton.jit(do_not_specialize=["batch_size", "rows_per_core"])
def _ranks_kernel(
    output_ptr,
    logits_ptr,
    logits_stride,
    token_ids_ptr,
    vocab_size,
    batch_size,
    rows_per_core,
    BLOCK_SIZE: tl.constexpr,
):
    core_id = tl.program_id(0)

    start_row = core_id * rows_per_core
    end_row = start_row + rows_per_core

    for req_idx in range(start_row, end_row):
        if req_idx < batch_size:
            row_ptr = logits_ptr + req_idx * logits_stride

            token_id = tl.load(token_ids_ptr + req_idx)
            x = tl.load(row_ptr + token_id)

            n_vec = tl.zeros([BLOCK_SIZE], dtype=tl.int32)
            for i in range(0, vocab_size, BLOCK_SIZE):
                block = i + tl.arange(0, BLOCK_SIZE)
                logits = tl.load(row_ptr + block, mask=block < vocab_size, other=float("-inf"))
                n_vec += (logits > x).to(tl.int32)
            n = tl.sum(n_vec)
            tl.store(output_ptr + req_idx, n)
