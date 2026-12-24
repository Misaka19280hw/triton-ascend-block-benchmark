# L09-05 · _layer_norm_forward_kernel_npu

定义 9 · LigerKernel · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `4f3092a0d783e9536a546b5271749484443fc0b5`，源文件 `src/liger_kernel/ops/backends/_ascend/ops/layer_norm.py` 第 18 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [16, 1, 1] → [4, 1, 1]。相邻四个 PID 的行槽交错排列。保留每 PID 的 4 个槽位与局部、全局比较，组内各 PID 使用 X 和 Y 原有的动态行距。

[历史配对中位数](results/20261224/summary.json) **1.666×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator L09-05
~~~
