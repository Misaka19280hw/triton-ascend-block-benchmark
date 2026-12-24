# lk003_4 · _fused_add_rms_norm_forward_kernel_no_tiling

定义 3 · LigerKernel · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `4f3092a0d783e9536a546b5271749484443fc0b5`，源文件 `src/liger_kernel/ops/backends/_ascend/ops/fused_add_rms_norm.py` 第 31 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [112, 1, 1] → [28, 1, 1]。原仓 112 行、1280 列，单块保留 1×2048。沿 X 合并四个逻辑 PID，以物理块数乘 4 还原行步长。每行保留各自的掩码、归约和 S、RSTD、Y 三个输出。

[历史配对中位数](results/20261224/summary.json) **1.752×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator lk003_4
~~~
