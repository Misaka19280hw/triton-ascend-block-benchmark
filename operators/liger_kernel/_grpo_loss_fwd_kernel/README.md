# lk047 · _grpo_loss_fwd_kernel

定义 47 · LigerKernel · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `4f3092a0d783e9536a546b5271749484443fc0b5`，源文件 `src/liger_kernel/ops/grpo_loss.py` 第 86 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [8, 224, 1] → [8, 28, 1]。按 Y 轴相邻 8 个位置独立计算，advantage 取决于 X 轴 batch，自然广播。两路裁剪比较和四次写回保留。

[历史配对中位数](results/20261224/summary.json) **2.001×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

编译器自动切换模式 simd → mix_simd_simt。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator lk047
~~~
