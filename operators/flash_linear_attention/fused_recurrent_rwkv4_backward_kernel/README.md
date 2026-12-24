# gc101 · fused_recurrent_rwkv4_backward_kernel

定义 313 · flash-linear-attention · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/rwkv4/fused_recurrent.py` 第 180 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [256, 1, 1] → [32, 1, 1]。沿 X 合并 8 个 batch，保持 RWKV4 反向递推、梯度及状态步长。初始状态和正向轨迹由 CPU 按原算子生成，gw 和 gu 逐 batch 写回。

[历史配对中位数](results/20261224/summary.json) **2.260×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator gc101
~~~
