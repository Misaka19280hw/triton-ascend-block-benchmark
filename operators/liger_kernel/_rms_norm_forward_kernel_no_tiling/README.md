# lk015_0 · _rms_norm_forward_kernel_no_tiling

定义 15 · LigerKernel · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `4f3092a0d783e9536a546b5271749484443fc0b5`，源文件 `src/liger_kernel/ops/backends/_ascend/ops/rms_norm.py` 第 31 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [112, 1, 1] → [28, 1, 1]。沿 X 分组处理 4 个连续的双行逻辑块。用原网格计算下一轮的行步长，保留每行 640 个有效列的掩码、1024 列归约和均方根倒数写回。

[历史配对中位数](results/20261224/summary.json) **1.530×**，8/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator lk015_0
~~~
