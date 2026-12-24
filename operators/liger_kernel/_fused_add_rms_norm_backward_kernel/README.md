# lk034_0 · _fused_add_rms_norm_backward_kernel

定义 34 · LigerKernel · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `4f3092a0d783e9536a546b5271749484443fc0b5`，源文件 `src/liger_kernel/ops/fused_add_rms_norm.py` 第 120 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [56, 1, 1] → [7, 1, 1]。沿 X 合并 8 个逻辑 PID，以组末行是否越界选择路径。完整组并行执行原循环，尾组逐块运行原始循环。保留原列掩码、归约宽度和 56 份参数梯度的原始下标。

[历史配对中位数](results/20261224/summary.json) **2.030×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator lk034_0
~~~
