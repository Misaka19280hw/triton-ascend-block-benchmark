# lk022_0 · _softmax_single_block_backward_kernel

定义 22 · LigerKernel · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `4f3092a0d783e9536a546b5271749484443fc0b5`，源文件 `src/liger_kernel/ops/backends/_ascend/ops/softmax.py` 第 81 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [56, 1, 1] → [7, 1, 1]。沿 X 合并 8 个相邻行的 softmax 反向计算。保留原仓 Ascend 实现选择的 256 列分块和 64 个有效列的掩码。56 个原始逻辑 PID 分成 7 组，每行独立归约。直接调用 Ascend 源文件中的内核定义。

[历史配对中位数](results/20261224/summary.json) **1.801×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator lk022_0
~~~
