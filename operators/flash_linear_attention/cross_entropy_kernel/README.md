# gc023 · cross_entropy_kernel

定义 95 · flash-linear-attention · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/modules/fused_linear_cross_entropy.py` 第 95 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [1088, 1, 1] → [272, 1, 1]。沿 X 合并 4 行，保留逐行交叉熵和原地梯度。遇到忽略标签时按原逻辑逐行处理，该行清零梯度并保留原 loss。并行和逐行路径各保留两处同步，计时前逐次恢复 logits 和 loss。

[历史配对中位数](results/20261224/summary.json) **1.599×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

编译器自动切换模式 simd → mix_simd_simt。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator gc023
~~~
