# lk027_0 · liger_cross_entropy_kernel

定义 27 · LigerKernel · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `4f3092a0d783e9536a546b5271749484443fc0b5`，源文件 `src/liger_kernel/ops/cross_entropy.py` 第 28 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [1024, 1, 1] → [64, 1, 1]。交叉熵前向按 16 行合并，各行独立保留 64 列归约。拆回标量后按原顺序执行对数、除法与写回。忽略标签时原样清零对应输入行并保留原 loss。仅验证不求梯度的路径。

[历史配对中位数](results/20261224/summary.json) **1.711×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

编译器自动切换模式 simd → mix_simd_simt。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator lk027_0
~~~
