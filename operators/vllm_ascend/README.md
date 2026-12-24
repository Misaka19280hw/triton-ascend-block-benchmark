# vllm-ascend

60 个定义，其中 10 项可执行。[来源许可](LICENSE)

在根目录执行 `python tools/run.py plan --operator {slug}` 查看规格。

| ID | 原始内核 | 类别 | 历史中位数 |
|---|---|---|---:|
| SRC0415 | [_swiglu_quant_kernel](_swiglu_quant_kernel/) | VV | 仅归档 |
| SRC0416 | [matmul_bias_persistent_kernel](matmul_bias_persistent_kernel/) | CV | 仅归档 |
| SRC0417 | [linear_persistent_kernel](linear_persistent_kernel/) | CV | 仅归档 |
| V04-04 | [mean_kernel](mean_kernel/) | VV | 7.939× |
| SRC0419 | [_rms_norm_kernel](_rms_norm_kernel/) | VV | 仅归档 |
| SRC0420 | [batch_memcpy_kernel](batch_memcpy_kernel/) | VV | 仅归档 |
| vl006_56_4096_8 | [token_bin_counts_and_mask_kernel](token_bin_counts_and_mask_kernel/) | VV | 2.552× |
| SRC0422 | [chunk_gated_delta_rule_fwd_kernel_h_blockdim64](chunk_gated_delta_rule_fwd_kernel_h_blockdim64/) | CV | 仅归档 |
| SRC0423 | [chunk_gated_delta_rule_fwd_kernel_hupdate_blockdim64](chunk_gated_delta_rule_fwd_kernel_hupdate_blockdim64/) | CV | 仅归档 |
| SRC0424 | [chunk_fwd_kernel_o](chunk_fwd_kernel_o/) | CV | 仅归档 |
| SRC0425 | [chunk_fwd_kernel_o_update](chunk_fwd_kernel_o_update/) | CV | 仅归档 |
| SRC0426 | [chunk_scaled_dot_kkt_fwd_kernel](chunk_scaled_dot_kkt_fwd_kernel/) | CV | 仅归档 |
| vl012 | [chunk_local_cumsum_scalar_kernel](chunk_local_cumsum_scalar_kernel/) | VV | 3.345× |
| SRC0428 | [fused_qkvzba_split_reshape_cat_kernel](fused_qkvzba_split_reshape_cat_kernel/) | VV | 仅归档 |
| SRC0429 | [l2norm_fwd_kernel2_loop](l2norm_fwd_kernel2_loop/) | VV | 仅归档 |
| vl015 | [layer_norm_fwd_kernel](layer_norm_fwd_kernel/) | VV | 5.119×（复测未全部过线） |
| vl016_32_8_512_8 | [fused_sigmoid_gating_delta_rule_update_kernel](fused_sigmoid_gating_delta_rule_update_kernel/) | VV | 2.971× |
| SRC0432 | [solve_tril_16x16_kernel](solve_tril_16x16_kernel/) | VV | 仅归档 |
| SRC0433 | [merge_16x16_to_32x32_inverse_kernel](merge_16x16_to_32x32_inverse_kernel/) | CV | 仅归档 |
| SRC0434 | [merge_16x16_to_64x64_inverse_kernel](merge_16x16_to_64x64_inverse_kernel/) | CV | 仅归档 |
| SRC0435 | [_clear_ssm_states_kernel](_clear_ssm_states_kernel/) | VV | 仅归档 |
| SRC0436 | [recompute_w_u_fwd_kernel](recompute_w_u_fwd_kernel/) | CV | 仅归档 |
| SRC0437 | [fused_gdn_gating_kernel](fused_gdn_gating_kernel/) | VV | 仅归档 |
| vl023_14336_8 | [_build_final_chunk_indices_kernel](_build_final_chunk_indices_kernel/) | VV | 1.648× |
| vl024 | [_layer_norm_fwd_1pass_kernel_npu](_layer_norm_fwd_1pass_kernel_npu/) | VV | 1.570× |
| SRC0440 | [split_qkv_rmsnorm_mrope_kernel](split_qkv_rmsnorm_mrope_kernel/) | VV | 仅归档 |
| SRC0441 | [split_qkv_rmsnorm_rope_kernel](split_qkv_rmsnorm_rope_kernel/) | VV | 仅归档 |
| SRC0442 | [_split_qkv_and_compute_local_qk_var_kernel](_split_qkv_and_compute_local_qk_var_kernel/) | VV | 仅归档 |
| SRC0443 | [_apply_global_rmsnorm_kernel](_apply_global_rmsnorm_kernel/) | VV | 仅归档 |
| SRC0444 | [_causal_conv1d_update_kernel_npu_tiled](_causal_conv1d_update_kernel_npu_tiled/) | VV | 仅归档 |
| SRC0445 | [_fwd_diag_kernel](_fwd_diag_kernel/) | CV | 仅归档 |
| SRC0446 | [_fwd_kv_parallel](_fwd_kv_parallel/) | CV | 仅归档 |
| SRC0447 | [_fwd_kv_reduce](_fwd_kv_reduce/) | VV | 仅归档 |
| SRC0448 | [_fwd_none_diag_kernel](_fwd_none_diag_kernel/) | CV | 仅归档 |
| SRC0449 | [muls_add_kernel](muls_add_kernel__0449/) | VV | 仅归档 |
| SRC0450 | [muls_add_kernel](muls_add_kernel__0450/) | VV | 仅归档 |
| SRC0451 | [apply_all_penalties_kernel](apply_all_penalties_kernel/) | VV | 仅归档 |
| SRC0452 | [rejection_greedy_sample_spec_len_1_triton](rejection_greedy_sample_spec_len_1_triton/) | VV | 仅归档 |
| SRC0453 | [rejection_greedy_sample_triton](rejection_greedy_sample_triton/) | VV | 仅归档 |
| SRC0454 | [rejection_random_sample_kernel](rejection_random_sample_kernel/) | VV | 仅归档 |
| SRC0455 | [expand_kernel](expand_kernel/) | VV | 仅归档 |
| SRC0456 | [sample_recovered_tokens_kernel](sample_recovered_tokens_kernel/) | VV | 仅归档 |
| SRC0457 | [rejection_random_sample_block_verify_kernel](rejection_random_sample_block_verify_kernel/) | VV | 仅归档 |
| vl043_1x64_16_8_pid | [triton_rms_kernel](triton_rms_kernel/) | VV | 1.925× |
| SRC0459 | [_triton_rope](_triton_rope/) | VV | 仅归档 |
| SRC0460 | [_triton_rope_siso](_triton_rope_siso/) | VV | 仅归档 |
| vl046_217_8 | [prepare_inputs_padded_kernel](prepare_inputs_padded_kernel/) | VV | 1.699× |
| SRC0462 | [copy_and_expand_dflash_inputs_kernel_single_grid](copy_and_expand_dflash_inputs_kernel_single_grid/) | VV | 仅归档 |
| SRC0463 | [_compute_slot_mappings_kernel](_compute_slot_mappings_kernel/) | VV | 仅归档 |
| SRC0464 | [_post_update_kernel](_post_update_kernel/) | VV | 仅归档 |
| SRC0465 | [_bad_words_kernel](_bad_words_kernel/) | VV | 仅归档 |
| SRC0466 | [_temperature_kernel](_temperature_kernel/) | VV | 仅归档 |
| SRC0467 | [_gumbel_sample_kernel](_gumbel_sample_kernel/) | VV | 仅归档 |
| V53-02 | [_topk_log_softmax_kernel](_topk_log_softmax_kernel/) | VV | 1.556× |
| SRC0469 | [_ranks_kernel](_ranks_kernel/) | VV | 仅归档 |
| SRC0470 | [_min_p_kernel](_min_p_kernel/) | VV | 仅归档 |
| SRC0471 | [_penalties_kernel](_penalties_kernel/) | VV | 仅归档 |
| SRC0472 | [_bincount_kernel](_bincount_kernel/) | UNKNOWN | 仅归档 |
| SRC0473 | [_resample_kernel](_resample_kernel/) | VV | 仅归档 |
| SRC0474 | [_probabilistic_rejection_kernel](_probabilistic_rejection_kernel/) | VV | 仅归档 |
