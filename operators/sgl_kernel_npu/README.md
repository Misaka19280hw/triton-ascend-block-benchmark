# sgl-kernel-npu

48 个定义，其中 19 项可执行。[来源许可](LICENSE)

在根目录执行 `python tools/run.py plan --operator {slug}` 查看规格。

| ID | 原始内核 | 类别 | 历史中位数 |
|---|---|---|---:|
| SRC0367 | [swiglu_oai_kernel](swiglu_oai_kernel/) | VV | 仅归档 |
| SRC0368 | [_swiglu_quant_kernel](_swiglu_quant_kernel/) | VV | 仅归档 |
| sg002 | [_paged_mla_fwd_kernel](_paged_mla_fwd_kernel/) | CV | 2.178× |
| SRC0370 | [_paged_gqa_fwd_kernel](_paged_gqa_fwd_kernel/) | CV | 仅归档 |
| SRC0371 | [_paged_gqa_fwd_kernel_high_performance](_paged_gqa_fwd_kernel_high_performance/) | UNKNOWN | 仅归档 |
| SRC0372 | [attention_sinks_kernel](attention_sinks_kernel/) | CV | 仅归档 |
| SRC0373 | [attention_sinks_prefill_kernel](attention_sinks_prefill_kernel/) | CV | 仅归档 |
| SRC0374 | [chunk_gated_delta_rule_fwd_kernel_h_blockdim64_npu_kernel](chunk_gated_delta_rule_fwd_kernel_h_blockdim64_npu_kernel/) | CV | 仅归档 |
| SRC0375 | [chunk_fwd_kernel_o_npu_kernel](chunk_fwd_kernel_o_npu_kernel/) | CV | 仅归档 |
| SRC0376 | [chunk_scaled_dot_kkt_fwd_trans_kernel](chunk_scaled_dot_kkt_fwd_trans_kernel/) | CV | 仅归档 |
| sg010 | [chunk_local_cumsum_scalar_kernel](chunk_local_cumsum_scalar_kernel/) | VV | 3.343× |
| sg011 | [fused_gdn_gating_kernel](fused_gdn_gating_kernel/) | VV | 1.763× |
| K13-02 | [fused_gdn_gating_kernel_without_sigmoid_kernel](fused_gdn_gating_kernel_without_sigmoid_kernel/) | VV | 1.719× |
| sg013_32_8_512_8 | [fused_sigmoid_gating_delta_rule_update_npu_kernel](fused_sigmoid_gating_delta_rule_update_npu_kernel/) | VV | 2.355× |
| l2 | [l2norm_fwd_kernel1](l2norm_fwd_kernel1/) | VV | 3.711× |
| SRC0382 | [l2norm_fwd_kernel_opt](l2norm_fwd_kernel_opt/) | VV | 仅归档 |
| sg016 | [_layer_norm_fwd_1pass_kernel_npu_simd](_layer_norm_fwd_1pass_kernel_npu_simd/) | VV | 2.069× |
| SRC0384 | [_layer_norm_fwd_1pass_kernel_npu](_layer_norm_fwd_1pass_kernel_npu/) | VV | 仅归档 |
| SRC0385 | [solve_tril_16x16_kernel_paral_v3](solve_tril_16x16_kernel_paral_v3/) | VV | 仅归档 |
| SRC0386 | [merge_16x16_to_32x32_inverse_kernel](merge_16x16_to_32x32_inverse_kernel/) | CV | 仅归档 |
| SRC0387 | [merge_16x16_to_64x64_inverse_kernel](merge_16x16_to_64x64_inverse_kernel/) | CV | 仅归档 |
| SRC0388 | [fused_qkvzba_split_reshape_cat_kernel](fused_qkvzba_split_reshape_cat_kernel/) | VV | 仅归档 |
| SRC0389 | [fused_qkvzba_split_reshape_cat_contiguous_kernel](fused_qkvzba_split_reshape_cat_contiguous_kernel/) | VV | 仅归档 |
| SRC0390 | [recompute_w_u_fwd_kernel_npu_kernel](recompute_w_u_fwd_kernel_npu_kernel/) | CV | 仅归档 |
| sg024 | [_causal_conv1d_update_kernel_npu_tiled](_causal_conv1d_update_kernel_npu_tiled/) | VV | 1.506×（复测未全部过线） |
| sg025 | [_causal_conv1d_update_kernel](_causal_conv1d_update_kernel/) | VV | 2.593× |
| SRC0393 | [move_cache_dynamic_last_kernel_h_block](move_cache_dynamic_last_kernel_h_block/) | VV | 仅归档 |
| sg027_1024_64_2_8 | [_conv_state_rollback_kernel](_conv_state_rollback_kernel/) | VV | 1.619× |
| SRC0395 | [alloc_extend_kernel](alloc_extend_kernel/) | VV | 仅归档 |
| sg029 | [mul_add_kernel](mul_add_kernel/) | VV | 1.932× |
| sg030_2048_128_8 | [experts_compute_identity_kernel](experts_compute_identity_kernel/) | VV | 4.031× |
| sg031 | [add_rmsnorm_bias_kernel](add_rmsnorm_bias_kernel/) | VV | 1.670× |
| K33-04 | [add_gemma_rms_norm_kernel](add_gemma_rms_norm_kernel/) | VV | 1.933× |
| sg033 | [fused_rope_qk_mqa_kernel](fused_rope_qk_mqa_kernel/) | VV | 1.508× |
| qk4096 | [fused_split_qk_norm_kernel](fused_split_qk_norm_kernel/) | VV | 5.456× |
| sg035_56_8_8 | [l1_norm_kernel](l1_norm_kernel/) | VV | 1.681× |
| sg036 | [rmsnorm_bias_kernel](rmsnorm_bias_kernel/) | VV | 1.615× |
| SRC0404 | [fused_rsqrt_mul_kernel](fused_rsqrt_mul_kernel/) | VV | 仅归档 |
| SRC0405 | [fused_variance_kernel](fused_variance_kernel/) | VV | 仅归档 |
| SRC0406 | [fused_rmsnorm_without_weight_kernel](fused_rmsnorm_without_weight_kernel/) | VV | 仅归档 |
| SRC0407 | [fused_scale_shift_kernel](fused_scale_shift_kernel/) | VV | 仅归档 |
| SRC0408 | [fused_scale_shift_kernel_2](fused_scale_shift_kernel_2/) | VV | 仅归档 |
| SRC0409 | [split_qkv_rmsnorm_rope_kernel](split_qkv_rmsnorm_rope_kernel/) | VV | 仅归档 |
| SRC0410 | [split_qkvgate_gemma_rmsnorm_rope_kernel](split_qkvgate_gemma_rmsnorm_rope_kernel/) | VV | 仅归档 |
| SRC0411 | [split_qkv_rmsnorm_rope_half_pos_cache_kernel](split_qkv_rmsnorm_rope_half_pos_cache_kernel/) | VV | 仅归档 |
| sg045_56_128_4 | [_split_qkv_and_compute_local_qk_var_kernel](_split_qkv_and_compute_local_qk_var_kernel/) | VV | 3.006× |
| SRC0413 | [_apply_global_rmsnorm_kernel](_apply_global_rmsnorm_kernel/) | VV | 仅归档 |
| SRC0414 | [verify_tree_greedy_kernel](verify_tree_greedy_kernel/) | VV | 仅归档 |
