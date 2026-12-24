# lk011 · _triton_llama4_rope_npu

定义 11 · LigerKernel · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `4f3092a0d783e9536a546b5271749484443fc0b5`，源文件 `src/liger_kernel/ops/backends/_ascend/ops/llama4_rope.py` 第 22 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [256, 1, 1] → [32, 1, 1]。X 轴合并 8 行，逐个逻辑 PID 计算 batch 边界。全有效组并行执行，其他组逐个按原判断执行，两条路径互斥。

[历史配对中位数](results/20261224/summary.json) **1.672×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator lk011
~~~
