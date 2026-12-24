# gc086 · fused_recurrent_dplr_delta_rule_fwd_kernel

定义 224 · flash-linear-attention · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/generalized_delta_rule/dplr/fused_recurrent.py` 第 33 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [4, 224, 1] → [1, 224, 1]。沿 X 合并同一个头的 4 个 V 块。原仓 36 个配置中选定 BV=64，合并后每组覆盖 256 列。保持 K=8 上的两次归约、4 步递推和最终状态写回。

[历史配对中位数](results/20261224/summary.json) **2.742×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator gc086
~~~
