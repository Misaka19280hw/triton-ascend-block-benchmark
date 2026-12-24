# lk029_0 · _dyt_bwd_kernel

定义 29 · LigerKernel · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `4f3092a0d783e9536a546b5271749484443fc0b5`，源文件 `src/liger_kernel/ops/dyt.py` 第 59 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [1, 56, 1] → [1, 14, 1]。沿 Y 合并 4 个逻辑 PID。保留 56 个原始部分梯度的槽位和行间步长，逐行检查边界。独立验证 DX、DA、DG 和 DB。

[历史配对中位数](results/20261224/summary.json) **2.015×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator lk029_0
~~~
