# DyT_1024_beta1 · _dyt_fwd_kernel

定义 28 · LigerKernel · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `4f3092a0d783e9536a546b5271749484443fc0b5`，源文件 `src/liger_kernel/ops/dyt.py` 第 31 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [1, 4096, 1] → [1, 1024, 1]。Y 轴四行展开，原行长 1024。Alpha、Gamma、Beta 无行索引，原列掩码广播。保留原外部逐元素函数。

[历史配对中位数](results/20261224/summary.json) **3.469×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator DyT_1024_beta1
~~~
