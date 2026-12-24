#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#

# Extracted from TritonAscendTest/vllm-ascend at 30d4b84c7da4c27d6a1b3c257896c12de8f8280b
# vllm_ascend/ops/triton/linearnorm/split_qkv_tp_rmsnorm_rope.py (definition line 37)
# Source excerpt only. Imports and enclosing module are omitted.

@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 64}),
        triton.Config({"BLOCK": 128}),
        triton.Config({"BLOCK": 256}),
    ],
    key=["q_cols", "k_cols"],
)
@triton.jit
def _split_qkv_and_compute_local_qk_var_kernel(
    input_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    qk_var_ptr,
    num_tokens,
    q_cols: tl.constexpr,
    k_cols: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    num_programs = tl.num_programs(0)
    tokens_per_program = tl.cdiv(num_tokens, num_programs)
    iter_num_per_program = tokens_per_program
    program_token_offset = pid * tokens_per_program
    program_token_end = min(program_token_offset + tokens_per_program, num_tokens)
    input_row_stride = q_cols + 2 * k_cols

    for iter in tl.range(iter_num_per_program):
        idx = program_token_offset + iter
        token_mask = idx < program_token_end
        input_base = input_ptr + idx * input_row_stride

        q_in_base = input_base
        q_out_base = q_out_ptr + idx * q_cols
        q_sum = tl.zeros((), dtype=tl.float32)
        q_comp = tl.zeros((), dtype=tl.float32)
        for q_off in tl.static_range(0, q_cols, BLOCK):
            q_offsets = q_off + tl.arange(0, BLOCK)
            q_mask = token_mask & (q_offsets < q_cols)
            q_vals = tl.load(q_in_base + q_offsets, mask=q_mask, other=0.0)
            q_vals_f32 = q_vals.to(tl.float32)
            q_chunk = tl.sum(q_vals_f32 * q_vals_f32, axis=0)
            y = q_chunk - q_comp
            t = q_sum + y
            q_comp = (t - q_sum) - y
            q_sum = t
            tl.store(q_out_base + q_offsets, q_vals, mask=q_mask)
        q_var = q_sum / q_cols

        k_in_base = input_base + q_cols
        k_out_base = k_out_ptr + idx * k_cols
        k_sum = tl.zeros((), dtype=tl.float32)
        k_comp = tl.zeros((), dtype=tl.float32)
        for k_off in tl.static_range(0, k_cols, BLOCK):
            k_offsets = k_off + tl.arange(0, BLOCK)
            k_mask = token_mask & (k_offsets < k_cols)
            k_vals = tl.load(k_in_base + k_offsets, mask=k_mask, other=0.0)
            k_vals_f32 = k_vals.to(tl.float32)
            k_chunk = tl.sum(k_vals_f32 * k_vals_f32, axis=0)
            y = k_chunk - k_comp
            t = k_sum + y
            k_comp = (t - k_sum) - y
            k_sum = t
            tl.store(k_out_base + k_offsets, k_vals, mask=k_mask)
        k_var = k_sum / k_cols

        v_in_base = input_base + q_cols + k_cols
        v_out_base = v_out_ptr + idx * k_cols
        for v_off in tl.static_range(0, k_cols, BLOCK):
            v_offsets = v_off + tl.arange(0, BLOCK)
            v_mask = token_mask & (v_offsets < k_cols)
            v_vals = tl.load(v_in_base + v_offsets, mask=v_mask, other=0.0)
            tl.store(v_out_base + v_offsets, v_vals, mask=v_mask)

        tl.store(qk_var_ptr + idx * 2, q_var, mask=token_mask)
        tl.store(qk_var_ptr + idx * 2 + 1, k_var, mask=token_mask)
