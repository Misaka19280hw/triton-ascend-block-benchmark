# 新入口验证与历史数据

## 2026-12-24 · Ascend950PR_9579

独立运行入口在 A5 上完成了 104 个定义的有效验证，其中 100 个完成配对计时。其余可执行样本的设备数据来自原始实验批次。 [设备记录](device-validation.json)保留全部 116 次入口运行，其中 8 次未通过完整性、负载或正确性检查，均未参与加速比计算。

[自动调优与合并方向](autotune-axes.json)按本次 A5 环境核对源码装饰器。107 个定义未使用自动调优装饰器，44 个没有可调块大小，34 个已在合并方向选取原生候选中的最大块，5 个调节其他方向，2 个在合并方向还可以选更大的块。这项静态检查不涵盖上层对形状的选择，也不能证明当前配置最快。

- [RWKV 门控重新调优](gate-retune.json)使用相同形状，gc121 前向重新枚举 9 项，gc120 反向枚举 27 项。两者的 BT 候选均为 2、4、8，重新选择的 BT 都是 4。F1 和合并 8 块的二进制分别与归档相同。直接 F1 的配对中位加速比分别为 5.503× 和 3.240×。前向 1 份输出和反向 6 份输出均逐位一致。
- [gc064 自动调优对照](autotune-controls.json)保留相同规格下两次自动调优。采用 64 行基线时合并 4 块的加速比为 1.966×，空闲卡上重新调优选出 128 行，合并 2 块后为 1.295×。两次最终合并版的二进制相同。该规格未计入达标。
- SimpleGLA 前向 fl147 取 K=32、V=384，沿 V 合并 3 个 64 列块。QK 点积、因果掩码和时间次序不变。原始调优只枚举并行度和流水级数。独立入口复测为 3.079×。合并 6 块时片上缓冲区容量不足。
- vl024 的 114688 行独立复测丢弃了一轮高负载采样。重测计时前后设备利用率分别为 0% 和 16%，10 组加速比落在 1.555× 到 1.582× 之间，中位数为 1.566×。
- gc071 把 16 个头沿 Z 轴并行处理。B=28、T=16、H=16、K=V=8 时，分组 2、4、8、16 的速度比分别约 0.31×、0.60×、1.03×、2.72×。五个梯度输出、两段循环之间的同步和 FP16 中间写回都保留。复测固定为 16 个头。
- [Liger 列宽对照](liger-width-controls.json)包含 Ascend embedding 和 RMSNorm 的同规格复测、不同列宽和未过线方案。embedding 使用 28672 列的直接内核测试。lk001_4 处理两个 token，lk002_4 处理一个 token。不能由此推断大量重复索引的写冲突性能。双 token、7168 列反向三轮分别为 1.529×、1.547×、1.444×，不计该规格。
- fl056 和 fl058 在 V=256 上把 4 个相邻的 64 列块合并。保留 16 行子块和因果掩码，分别核对 o、dv2 和 dg。fl056 的 o 是原地累加缓冲区，每次启动前单独恢复。
- ABC 的 gc055、gc052、gc049 共用 [7,4,128,256] 槽位张量形状。原始网格 [4,8,28]，沿 X 合并为 [1,8,28]。保留每次点积的收缩维 16 和所有因果掩码。三个内核使用合成中间张量，CPU FP64 参考分别核对 o、dv 和 dq/dk。收益对应独立内核，不代表完整模型。
- [归一化尾组对照](norm-tail-controls.json)在同一次 A5 测量中比较 112×64 和 109×64，每个逻辑 PID 分配两行。两种形状各自的 F1 二进制相同，合并后二进制也相同。完整的 7 组变成 6 个完整组和一个逐块执行的尾组，lk034 从 1.728× 降至 0.812×，lk061 从 0.999× 降至 0.607×，lk053 从 1.947× 降至 0.555×。56×64 的结果只适用于相应规格。
- fl104 在 [1,3584,32,1] 上把 32 个 head 的逻辑块合到一起。F1 每条时间行只处理一个标量，合并后处理相邻的 32 个标量，仍使用各自的 A_log 和偏置。列数改成 2 后，保持同样的 BT=128 和 32 倍分组，只达到 0.482×。四列的对照也未过线。
- gc086 和 fl103 在 B=56、T=4、H=4、K=8、V=256 上合并同一头的 V 块。前者先跑原仓 36 个调优配置选出 BV=64，后者使用原仓 BV=32。还原 PID 映射和列宽后，两份 TTIR 都与各自的 F1 相同。
- gc047 沿 Y 合并 4 个状态块。gc054 沿 X 合并 4 个槽位块，计时前逐次恢复 doo，性能只计内核。lk015_0 为 224 行、640 列，合并四个双行块。每行的 1024 列归约仍使用原始掩码。
- sg045_56_128_4 将 56 个逻辑 PID 合成 14 组，保留逐行的两次独立归约。两个种子均实际读取到 56 个向量核。最初未记录向量核数的探索批次未计入。
- [DyT 反向全规格对照](dyt-controls.json)按原仓行数和列宽分别保留 m4 结果。56×64、112×64 两组逐位一致且过线。128×1536 和 224×2048 两组逐位一致但变慢。其余八个规格与各自的 F1 有末位差异，均排除。只计 lk029_0 一个定义。
- fl025 的上层 Simple GLA 在 T=16 时选择 BT=16，原仓调优选择 BK=128、BV=128。3 个逻辑块处理同一组 Q 和 K、不同的 V 列。合并后仍沿 K 迭代两次，输出覆盖全部 384 列。
- lk010_0、lk034_0、lk053_2、lk061_1 在完整的 8 块组中使用共同的行循环长度，尾组按原始循环逐块执行。每个 PID 有独立的参数梯度槽。仅计内核时间，不含调用方对所有槽位的求和。lk010_0 和 lk053_2 分别来自 Ascend 与通用路径，算法相同，按两个源码定义计数。

### 本轮配对复核

[独立复测数据](seed-validation.json)覆盖 89 个定义，共 184 条记录。下表按原始 F1 的配对中位数汇总。各次测量分别计算，多个种子不合并求均值。表中包括暂缓计入的样本。

| 定义 | 类型 | 复测加速范围 | 独立入口实测 | 计入 |
|---|---|---:|---:|---|
| [fl023](../operators/flash_linear_attention/chunk_fwd_kernel_h_reduction__0158/) | VV | 1.513–1.521× | 1.546× | 是 |
| [fl025](../operators/flash_linear_attention/chunk_fwd_kernel_o__0165/) | CV | 2.793–2.824× | 2.855× | 是 |
| [fl031](../operators/flash_linear_attention/fused_recurrent_fwd_kernel__0172/) | VV | 2.575–2.652× | 2.670× | 是 |
| [fl036](../operators/flash_linear_attention/save_intra_chunk_attn/) | VV | 1.712–1.735× | 1.711× | 是 |
| [fl052](../operators/flash_linear_attention/chunk_scaled_dot_kkt_fwd_kernel_intra_sub_inter/) | CV | 2.022–2.026× | 1.963× | 暂缓 |
| [fl056](../operators/flash_linear_attention/chunk_oja_fwd_intra/) | CV | 2.297–2.305× | 2.302× | 是 |
| [fl058](../operators/flash_linear_attention/chunk_oja_bwd_kernel_dv_o/) | CV | 2.419–2.421× | 2.427× | 是 |
| [fl083](../operators/flash_linear_attention/chunk_gla_bwd_kernel_intra/) | CV | 2.409–2.409× | 2.407× | 是 |
| [fl087](../operators/flash_linear_attention/chunk_gsa_fwd_k_kernel_inter/) | CV | 2.718–2.782× | 2.638× | 是 |
| [fl088](../operators/flash_linear_attention/chunk_gsa_fwd_k_kernel_intra/) | CV | 2.112–2.113× | 2.117× | 是 |
| [fl091](../operators/flash_linear_attention/chunk_gsa_bwd_k_kernel_intra_dvg/) | CV | 2.223–2.228× | 2.229× | 是 |
| [fl093](../operators/flash_linear_attention/chunk_hgrn_fwd_kernel_o/) | VV | 1.769–1.784× | 1.773× | 是 |
| [fl095](../operators/flash_linear_attention/chunk_hgrn_bwd_kernel_o/) | VV | 8.529–8.546× | 8.934× | 是 |
| [fl103](../operators/flash_linear_attention/fused_recurrent_kda_fwd_kernel/) | VV | 3.889–3.893× | 3.892× | 是 |
| [fl104](../operators/flash_linear_attention/kda_gate_fwd_kernel/) | VV | 6.148–6.306× | 5.901× | 是 |
| [fl124](../operators/flash_linear_attention/parallel_nsa_kernel_topk/) | CV | 2.373–2.374× | 2.371× | 是 |
| [fl143](../operators/flash_linear_attention/chunk_rwkv6_bwd_kernel_intra/) | CV | 2.404–2.406× | 2.405× | 是 |
| [fl147](../operators/flash_linear_attention/parallel_simple_gla_fwd_kernel/) | CV | 3.057–3.078× | 3.079× | 是 |
| [gc018](../operators/flash_linear_attention/cross_entropy_bwd_kernel/) | VV | 1.866–1.925× | 2.037× | 是 |
| [gc019](../operators/flash_linear_attention/cross_entropy_fwd_kernel/) | VV | 1.658–1.720× | 1.754× | 是 |
| [gc020](../operators/flash_linear_attention/kl_div_kernel/) | VV | 8.927–9.037× | 8.874× | 是 |
| [gc023](../operators/flash_linear_attention/cross_entropy_kernel/) | VV | 1.599–1.637× | 1.628× | 是 |
| [gc028](../operators/flash_linear_attention/grpo_bwd_kernel/) | VV | 2.298–2.306× | 2.311× | 是 |
| [gc029](../operators/flash_linear_attention/grpo_fwd_kernel/) | VV | 1.728–1.735× | 1.740× | 是 |
| [gc038](../operators/flash_linear_attention/rotary_embedding_kernel/) | VV | 6.962–7.017× | 6.929× | 是 |
| [gc039](../operators/flash_linear_attention/token_shift_fwd_kernel_long/) | VV | 3.684–3.693× | 3.685× | 是 |
| [gc041](../operators/flash_linear_attention/token_shift_bwd_kernel_long/) | VV | 3.653–3.658× | 3.638× | 是 |
| [gc044](../operators/flash_linear_attention/chunk_abc_fwd_kernel_h/) | CV | 2.286–2.292× | 2.296×、2.282× | 是 |
| [gc046](../operators/flash_linear_attention/chunk_abc_fwd_kernel_V/) | CV | 2.038–2.042× | 2.060×、2.047× | 是 |
| [gc047](../operators/flash_linear_attention/chunk_abc_bwd_kernel_dh/) | CV | 2.732–2.748× | 2.726× | 是 |
| [gc049](../operators/flash_linear_attention/chunk_abc_bwd_kernel_intra_V/) | CV | 3.380–3.385× | 3.375× | 是 |
| [gc052](../operators/flash_linear_attention/chunk_abc_bwd_kernel_intra_KV/) | CV | 2.485–2.495× | 2.502× | 是 |
| [gc054](../operators/flash_linear_attention/chunk_abc_bwd_kernel_rcum_intra/) | CV | 2.088–2.092× | 2.089× | 是 |
| [gc055](../operators/flash_linear_attention/chunk_abc_fwd_kernel_intra_K/) | CV | 3.666–3.679× | 3.664× | 是 |
| [gc064](../operators/flash_linear_attention/chunk_bwd_kernel_dh_reduction__0160/) | VV | 1.509–1.511× | 1.532× | 是 |
| [gc066](../operators/flash_linear_attention/chunk_fwd_kernel_h_reduction__0162/) | VV | 1.778–1.792× | 1.794× | 是 |
| [gc068](../operators/flash_linear_attention/chunk_bwd_kernel_dh_reduction__0164/) | VV | 1.779–1.780× | 1.782× | 是 |
| [gc071](../operators/flash_linear_attention/fused_recurrent_delta_rule_bwd_kernel/) | VV | 2.699–2.723× | 2.694× | 是 |
| [gc080](../operators/flash_linear_attention/fused_recurrent_oja_fwd_kernel/) | VV | 1.941–1.956× | 1.888× | 是 |
| [gc086](../operators/flash_linear_attention/fused_recurrent_dplr_delta_rule_fwd_kernel/) | VV | 2.726–2.742× | 2.742× | 是 |
| [gc087](../operators/flash_linear_attention/prepare_wy_repr_fwd_kernel_chunk32__0226/) | VV | 1.672–1.672× | 1.672× | 是 |
| [gc088](../operators/flash_linear_attention/fused_recurrent_bwd_kernel__0233/) | VV | 2.358–2.365× | 2.368× | 是 |
| [gc091](../operators/flash_linear_attention/fused_recurrent_gsa_inference_kernel/) | VV | 1.540–1.554× | 1.555× | 是 |
| [gc092](../operators/flash_linear_attention/chunk_kda_fwd_kernel_intra_token_parallel/) | VV | 2.941–3.064× | 3.221× | 是 |
| [gc096](../operators/flash_linear_attention/copy_last_chunk_kernel/) | VV | 1.964–1.974× | 1.954× | 是 |
| [gc098](../operators/flash_linear_attention/parallel_nsa_compression_fwd_kernel/) | CV | 2.336–2.352× | 2.366× | 是 |
| [gc100](../operators/flash_linear_attention/parallel_nsa_kernel_mask/) | VV | 5.877–6.951× | 6.957× | 是 |
| [gc101](../operators/flash_linear_attention/fused_recurrent_rwkv4_backward_kernel/) | VV | 2.257–2.260× | 2.253× | 是 |
| [gc102](../operators/flash_linear_attention/fused_recurrent_rwkv4_forward_kernel/) | VV | 2.358–2.365× | 2.365× | 是 |
| [gc113](../operators/flash_linear_attention/addcmul_bwd_kernel1/) | VV | 1.696–1.701× | 1.699× | 是 |
| [gc114](../operators/flash_linear_attention/fused_addcmul_fwd_kernel/) | VV | 2.398–2.403× | 2.383× | 是 |
| [gc119](../operators/flash_linear_attention/fused_recurrent_rwkv7_fwd_kernel/) | VV | 2.249–2.262× | 2.158× | 是 |
| [gc129](../operators/flash_linear_attention/prepare_position_ids_kernel/) | VV | 1.611–1.644× | 1.649× | 是 |
| [gc133](../operators/flash_linear_attention/packunpack_sequence_kernel/) | VV | 1.513–1.613× | 1.679× | 是 |
| [gc140](../operators/flash_linear_attention/solve_tril_16x16_kernel/) | VV | 1.588–1.588× | 1.588× | 是 |
| [lk001_4](../operators/liger_kernel/embedding_forward_kernel__0001/) | VV | 1.929–2.020× | 2.016× | 是 |
| [lk002_4](../operators/liger_kernel/embedding_backward_kernel__0002/) | VV | 1.878–1.885× | 1.868× | 是 |
| [lk003_4](../operators/liger_kernel/_fused_add_rms_norm_forward_kernel_no_tiling/) | VV | 1.752–1.773× | 1.745× | 是 |
| [lk010_0](../operators/liger_kernel/_layer_norm_backward_kernel__0010/) | VV | 1.973–2.127× | 2.193× | 是 |
| [lk015_0](../operators/liger_kernel/_rms_norm_forward_kernel_no_tiling/) | VV | 1.530–1.564× | 1.526× | 是 |
| [lk019_6](../operators/liger_kernel/_triton_rope_npu/) | VV | 1.528–1.544× | 1.488× | 暂缓 |
| [lk020_9](../operators/liger_kernel/_softmax_single_block_forward_kernel__0020/) | VV | 1.638–1.661× | 1.585× | 是 |
| [lk022_0](../operators/liger_kernel/_softmax_single_block_backward_kernel__0022/) | VV | 1.801–1.832× | 1.811× | 是 |
| [lk026_9](../operators/liger_kernel/_tv_distance_kernel__0026/) | VV | 2.031–2.115× | 2.070× | 是 |
| [lk027_0](../operators/liger_kernel/liger_cross_entropy_kernel/) | VV | 1.711–1.750× | 1.709× | 是 |
| [lk029_0](../operators/liger_kernel/_dyt_bwd_kernel/) | VV | 2.001–2.015× | 2.004× | 是 |
| [lk030_0](../operators/liger_kernel/embedding_forward_kernel__0030/) | VV | 2.704–2.883× | 2.874× | 是 |
| [lk031_0](../operators/liger_kernel/embedding_backward_kernel__0031/) | VV | 3.545–4.519× | 4.523× | 是 |
| [lk034_0](../operators/liger_kernel/_fused_add_rms_norm_backward_kernel/) | VV | 2.030–2.083× | 2.050× | 是 |
| [lk037_1](../operators/liger_kernel/_fused_neighborhood_attention_av_kernel/) | CV | 3.186–3.223× | 3.215× | 是 |
| [lk038_2](../operators/liger_kernel/_fused_neighborhood_attention_grad_qk_kernel/) | CV | 2.792–2.823× | 2.804× | 暂缓 |
| [lk039_3](../operators/liger_kernel/_fused_neighborhood_attention_grad_k_kernel/) | CV | 2.784–2.807× | 2.818× | 暂缓 |
| [lk040_4](../operators/liger_kernel/_fused_neighborhood_attention_grad_v_kernel/) | CV | 3.176–3.229× | 3.132× | 暂缓 |
| [lk053_2](../operators/liger_kernel/_layer_norm_backward_kernel__0053/) | VV | 2.097–2.136× | 2.121× | 是 |
| [lk061_1](../operators/liger_kernel/_rms_norm_backward_kernel/) | VV | 2.039–2.079× | 1.995× | 是 |
| [sg010](../operators/sgl_kernel_npu/chunk_local_cumsum_scalar_kernel/) | VV | 3.343–3.344× | 3.338× | 是 |
| [sg013_32_8_512_8](../operators/sgl_kernel_npu/fused_sigmoid_gating_delta_rule_update_npu_kernel/) | VV | 2.355–2.375× | 2.365× | 是 |
| [sg024](../operators/sgl_kernel_npu/_causal_conv1d_update_kernel_npu_tiled/) | VV | 1.506–1.532× | 1.497× | 暂缓 |
| [sg027_1024_64_2_8](../operators/sgl_kernel_npu/_conv_state_rollback_kernel/) | VV | 1.619–1.623× | 1.615× | 是 |
| [sg030_2048_128_8](../operators/sgl_kernel_npu/experts_compute_identity_kernel/) | VV | 4.031–4.050× | 3.737× | 是 |
| [sg035_56_8_8](../operators/sgl_kernel_npu/l1_norm_kernel/) | VV | 1.681–1.776× | 1.662× | 是 |
| [sg045_56_128_4](../operators/sgl_kernel_npu/_split_qkv_and_compute_local_qk_var_kernel/) | VV | 2.741–3.006× | 2.768× | 是 |
| [vl006_56_4096_8](../operators/vllm_ascend/token_bin_counts_and_mask_kernel/) | VV | 2.552–3.024× | 2.659× | 是 |
| [vl012](../operators/vllm_ascend/chunk_local_cumsum_scalar_kernel/) | VV | 3.345–3.351× | 3.327× | 是 |
| [vl016_32_8_512_8](../operators/vllm_ascend/fused_sigmoid_gating_delta_rule_update_kernel/) | VV | 2.955–2.971× | 2.970× | 是 |
| [vl023_14336_8](../operators/vllm_ascend/_build_final_chunk_indices_kernel/) | VV | 1.596–1.663× | 1.575× | 是 |
| [vl024](../operators/vllm_ascend/_layer_norm_fwd_1pass_kernel_npu/) | VV | 1.570–1.571× | 1.566× | 是 |
| [vl043_1x64_16_8_pid](../operators/vllm_ascend/triton_rms_kernel/) | VV | 1.925–1.985× | 1.550× | 是 |
| [vl046_217_8](../operators/vllm_ascend/prepare_inputs_padded_kernel/) | VV | 1.674–1.699× | 1.644× | 是 |

**计数与适用范围**

- 在 192 个达标定义各自入选的原始 A5 批次中，161 个与 F1 逐位一致（CV 40 个，VV 121 个），31 个有数值差异，按当次容差通过。[输出检查记录](original-output-checks.json)逐项绑定实际计时的合并方案、A5 报告与校验脚本摘要。逐位一致指在该批次中比较输出字节或其摘要一致。单次通过无法证明其他输入、分块或重编结果相同。
- 原始测量有输出差异的定义为 FLA046、FLA244、FLA268、V53-02、fl001、fl006、gc024、gc031、gc035、gc060、gc093、gc127、gc131、gc136、gc137、l2、lk016、lk033、lk044、lk046、lk047、lk052、lk057、lk060、lk065、lk067、lk069、lk070、qk4096、sg016、sg031。差异记录中列出了输出名、与 F1 不同的元素数和最大绝对差。
- [状态归约重新调优](state-retune.json)记录 fl023 和 gc064 在 7×512×8×8×512 规格上各两次完整的 72 项原仓调优。BK=32、BV=128 时两个方向只改 Y 轴 PID 和列宽，独立入口测得 1.546×、1.532×。前向另一轮选中 BK=64，合并四块超出片上缓冲区容量，两块为 0.932×。该轮的 F1 耗时 21.41 μs，高于入选分块的 17.43 μs。
- fl052 在 T=128、K=64 时沿 Y 合并四个逻辑列块，两组原始测量分别为 2.026× 和 2.022×，独立入口复测只有 1.963×。这个规格不计入达标数。
- lk027_0 原来按 8 行合并时，两次测量的 loss_ptr 分别有 61、60 个值与 F1 不同，最大绝对差为 4.66×10⁻¹⁰。[旧记录](previous-seeds.json)已单列。新版本合并 16 行后保留原始标量收尾，两次复测与旧版使用相同的 F1 二进制和相同的 F1 输出，均逐位一致。
- [TTIR 算术检查](../tests/test_merge_math.py)核对点积 K 维、归约和扫描的轴长、组合函数、浮点类型与常量。对展开和分组回退路径分别检查静态副本数。此检查无法证明地址映射等价，也无法保证后端采用相同的浮点加法顺序。
- 计数单位为内核定义。一个定义满足一组合法规格即可入选，不能据此推出其它规格或整个模型都会加速。三种版本沿用同一原始分块、输入形状、数据布局和编译配置。物理网格按合并因子缩小，逻辑 PID 集合保持不变。
- gc039、gc041 已替换为保留原始标量分支的版本。旧版同时转换了分支，[旧记录](superseded-validation.json)单独保存。复测表和第二批表中的这两项指向同一组定义。
- gc100 增加因果索引和变长稀疏索引。gc133 原先一次合并 16 行，在另一组长度上两次未过线，保留[输入反例](input-sensitivity.json)。现版遇到不满 16 行的组时再按 4 行分组，三组长度分别复测，最低约 1.51×。独立入口为 1.679×。
- gc129 沿用上游 NPU 测试的直接启动入口，普通 Python 接口未调用它。Liger 实验版 embedding 和厂商实现按不同定义统计。vl023 的两次单块序列验证使用相同整数偏移。补测变长序列后，14,337 个偏移中有 4,779 个不同，复测 1.596×。
- 设备入口中 lk038_2、lk039_3 各出现一次直接 F1 对 FP64 超差，lk040_4 有一次原样重编 F1 重复运行不一致。随后同配置复跑通过，未放宽容差。lk027_0 一次设备链路告警导致的无效测量已重跑。

- gc080 沿 Y 合并八个独立的头，保留 4 次递推和每头各自的两个归约。gc087 沿 Y 合并 32 个头，保留 15 次递推和两个归约。每个头仍独立求 16×16 三角矩阵的逆。
- vl024 在 57344×8 的两组种子上超过 1.5×，但独立入口复跑为 1.487×，该规格不达标。[原设备记录](superseded-validation.json)和[旧规格及种子](previous-seeds.json)单独保留。当前对照规格为 114688×8，两个版本都用原来的 BF16 输入和每程序 64 行分块，沿行合并 16 块。

- [RWKV6 与 GLA 块内反向对照](gradient-controls.json)使用原入口选择的每块 64 个特征列。K=256 时合并四块，保留两个点积各自 16 项的收缩维。GLA 按 X 除以 4 的商合并，余数仍标识原时间子块。两个输出各 917504 个值，分别逐位对照 F1 并与 CPU FP64 参考核验。更宽规格和其他因子仅作对照。参考数据为合成输入，计时只覆盖单个内核。
- gc140 对应 FLA 的 16 行三角求逆。14×128×32×16 规格下沿 Y 合并 32 个头，保留 14 轮循环和每个头的独立归约。原始 8×448 个程序映射到 8×14 个程序。

- [分段前缀和对照](prefix-controls.json)保留两仓同形状的结果。输入 8×14336×4 时，长度 64 对应原块 1024 行，合并两块后 SGL 为 1.004×、vLLM 为 1.006×。长度 256 对应原块 256 行，合并两块为 1.497×、1.501×，合并八块为 3.344×、3.351×。每个加速比都以同一长度的 F1 为基准。两仓的上层调用使用长度 64。长度 256 只代表公开接口可用的另一种规格。

[正确性待复核清单](under-review.json)逐项记录原因。

[合并方案与规格对照](shape-controls.json)保留同一内核不同合并方向、形状及输入下的计时，包含未过线方案。gc092 合并 16 个头的规格实测低于 1.5×，增至 64 个头并按 8 个原块合并才有约 3×。gc119 同一规格沿 X 合并 4 个 V 块约 2.25×，沿 Y 合并 2 个块约 0.24×。

[Liger 正确性复核](liger-recheck.json)每项单独做 24 次输出检查，记录是否与归档逐位一致。包含忙卡下的数值诊断，全部排除在性能统计之外。

[vl043 原规格](rms-controls.json) 的直接 F1 复测为 1.49737×，10 组中 5 组过线。原样重编对照为 1.51563×。以直接 F1 判定，原规格仍未过线。表内该定义使用独立的新规格 [1,64,16]，不代表源码注释中的 [1,64,512]。独立入口第一次计时后设备利用率为 55%，程序丢弃该轮。重新计时前后均为 0%，中位数为 1.55027×，10 组中 9 组过线。

- fl093 和 fl095 沿 batch 维合并，使用 F1 的动态步长 s_b。fl095 只在 [896,256,1] 的单列输入上归档，两个种子的直接 F1 加速比分别约 8.53× 和 8.55×。双列和四列的测试未过线。旧版固定步长的成绩不计入。
- lk020_9 和 lk022_0 直接调用原仓 Ascend 源文件定义的 softmax，分别使用 56×32 和 56×64。反向输入概率由 CPU 生成。该包的顶层接口未导出这两个 Ascend 实现。正向原规格 56×64 独立复跑 1.486×，保留[旧设备结果](superseded-validation.json)及[原规格与种子](previous-seeds.json)。
- gc018、gc019 和 gc023 均为单个内核。gc018、gc023 的输入 LSE 由 CPU FP64 logsumexp 转成 FP32。gc023 的 1088 行含 64 个忽略标签，另外两组规格中出现末位差异的结果未计入。还原输入的拷贝不计入 Duration。

### 第二批 8 个新增用例

每个内核固定一组规格。表中两列加速比分别由各自的 10 组配对中位数计算。原样重编只作为控制组。新入口的 9 批有效配对均核对过三份二进制。每批直接 JIT 与原样重编的 F1 二进制完全一致，F1 和合并版也各自匹配归档摘要。

| ID | 类型 | 合并轴、因子 | 归档加速比 | 新入口加速比 | 新入口过线组数 | 计入 |
|---|---|---|---:|---:|---:|---|
| lk011 | VV | X × 8 | 1.672× | 1.683× | 10/10 | 是 |
| lk054 | VV | X × 32 | 2.293× | 2.384× | 10/10 | 是 |
| gc039 | VV | Y × 8 | 3.693× | 3.685× | 10/10 | 是 |
| gc041 | VV | Y × 8 | 3.653× | 3.638× | 10/10 | 是 |
| fl029 | CV | X × 2 | 2.143× | 2.003× | 6/10 | 是，临界 |
| fl072 | CV | X × 4 | 2.262× | 2.266× | 10/10 | 是 |
| sg029 | VV | X × 8 | 1.932× | 1.598× | 10/10 | 是 |
| vl015 | VV | X × 64 | 5.119× | 0.946×、4.991× | 0/10、10/10 | 否，存在退化 |

7 项计入的用例在计时前均核对了 F1 位级输出、独立 CPU 参考和保护区。两项 RoPE 逐行检查边界，两个 token shift 保留原始标量分支并沿 Y 合并通道块，sg029 仍按每行 32 列检查。两个 CV 内核仅在 V 轴拼接相邻输出块。撤回 PID 映射、列维度以及配套的零初值后，TTIR 均逐行还原为 F1，见 [回归测试](../tests/test_bench.py)。

- fl029 用 B=7、T=512、H=4、K=32、V=256，使用已预处理语义的门控输入。新入口原样重编对照为 1.973×。另一个种子曾测得直接 F1 为 2.017×、原样重编为 1.943×。按照原 F1 的配对中位数计入，收益余量很小。
- fl072 用 B=14、T=128、H=4、K=256、V=512。排除上层不支持的 K=512 旧记录。另一个输入种子复测为 2.241×。
- vl015 的 4096×64 BF16 规格通过现有数值容差检查，部分输出与 F1 有 1 ULP 差异。物理卡 3 和 0 的新入口结果分别为 0.946× 和 4.991×。两批都通过设备负载检查，无法仅凭这些数据归因。4096×128 在另一个种子出现 2 ULP 差异，未收录。

### 第一批 9 个用例

| 用例 | 模式 | 新入口结果 | 历史配对中位数 |
|---|---|---:|---:|
| K33-04 | F1 和手改配对 | 1.853× | 1.933× |
| fl019 | F1 和手改配对 | 3.887× | 3.871× |
| V04-04 | F1 和手改配对 | 7.859× | 7.939× |
| L09-05 | F1 和手改配对 | 1.599× | 1.666× |
| sg033 | F1 和手改配对 | 1.571× | 1.508× |
| K13-02 | 仅 F1 | 2.215 µs | 未做新配对 |
| V53-02、lk012、fl027 | 仅正确性 | 通过 | 未做新配对 |

L09-05 另有一次独立正确性验证通过。两次较早的尝试分别在正确性后、计时前发现设备高负载，被判无效。保留两条失败记录，未用其计算倍率。

fl019 的直接 F1 二进制摘要与历史存档不同。新批次的 F1 TTIR 正文核对通过，直接 JIT 和原样重编的二进制相同，两种对照的配对中位数分别为 3.887× 和 3.894×。当前证据无法确定跨批二进制变化的具体原因。其他 8 项的 F1 二进制与历史记录一致。

PAIRED_VALIDATED 表示有效配对均达标。PAIRED_MIXED 表示有效配对有过线也有未过线，PAIRED_BELOW_THRESHOLD 表示有效配对均未过线。后两者不计入 `retained`。BASELINE_VALIDATED 和 CORRECTNESS_VALIDATED 只代表执行过对应模式。HISTORICAL_ONLY 有历史数据和本地可构建的运行包，未用新入口完成上卡验证。SOURCE_ONLY 仅有原始函数。 UNDER_REVIEW 的样本可执行，复核结束前从达标统计中扣除。

## 既有数据

- 归档的 199 对样本共有 1,990 组配对，其中 193 项含原样重编计时，合计 94,560 条设备 Duration。6 项仅核验重编二进制。fl020、fl042、sg002 在历史批次内的直接与重编 F1 二进制不同，使用两套基线都过线。
- 18 项因 TTIR 变化触发编译器自动切换执行模式。[历史成绩](../data/results.csv) 的 mode_change 列逐项记录。sg033 有 5/10 组过线，V53-02 在一次筛查中曾测得 1.497×，应关注临界波动。
- [五项额外 F1 复核](../data/f1-audit.json)执行了从原仓提取的直接启动函数，使用相同提交未打实验隔离补丁的编译器。这 5 项的二进制和此前计时的 F1 一致。V04-04 对应单测的 dtype=None，保留 BF16，外层默认路径可能转换为 FP16。
- [前一版复跑记录](../data/replay-smoke.json)来自原先依赖私有运行包的入口，未与本次测量混算。

## 解释范围

记录的是单个内核的耗时，测量中使用的 Triton-Ascend 为 3b73949b04ac 的隔离构建，关闭额外的 StridedAxis 和 Chunk 自动合并，固定 rule_mask=262647、factor=1、axis=-1。设备运行时逐项复核配置、原 TTIR 正文、输出或数值容差和保护区。部分适配器另有独立 CPU 参考。未执行四个上游仓库的完整测试套件。
