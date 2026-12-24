# gc087 · prepare_wy_repr_fwd_kernel_chunk32

定义 226 · flash-linear-attention · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/generalized_delta_rule/dplr/wy_fast_fwd.py` 第 30 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [8, 448, 1] → [8, 14, 1]。DPLR 三角求逆。沿 Y 一次合并 32 个头，保持每头独立的 16×16 矩阵、15 轮循环、两个归约和原有 FP32 精度。输入 14×128×32×16。

[历史配对中位数](results/20261224/summary.json) **1.672×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator gc087
~~~
