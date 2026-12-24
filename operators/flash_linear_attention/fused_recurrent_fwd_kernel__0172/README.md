# fl031 · fused_recurrent_fwd_kernel

定义 172 · flash-linear-attention · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/common/fused_recurrent.py` 第 30 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [4, 1, 224] → [1, 1, 224]。沿 X 合并 4 个相邻的 64 列 V 块。保留原时间循环、每列独立的递推状态、K 维归约和原输出地址。原仓调优从 4 和 8 个 warps 中选择 8。

[历史配对中位数](results/20261224/summary.json) **2.575×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator fl031
~~~
