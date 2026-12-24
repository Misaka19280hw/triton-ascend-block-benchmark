# lk037_1 · _fused_neighborhood_attention_av_kernel

定义 37 · LigerKernel · CV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `4f3092a0d783e9536a546b5271749484443fc0b5`，源文件 `src/liger_kernel/ops/fused_neighborhood_attention.py` 第 199 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [512, 1, 4] → [512, 1, 1]。Z 轴合并 4 个相邻的输出列块，保留原 16 行邻域和点积归约宽度，按原步长写出。

[历史配对中位数](results/20261224/summary.json) **3.223×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator lk037_1
~~~
