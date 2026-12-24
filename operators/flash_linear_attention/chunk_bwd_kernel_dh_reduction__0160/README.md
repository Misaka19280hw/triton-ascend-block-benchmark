# gc064 · chunk_bwd_kernel_dh_reduction

定义 160 · flash-linear-attention · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/common/chunk_h_parallel.py` 第 344 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [1, 4, 56] → [1, 1, 56]。沿 Y 合并四个连续的 128 列状态梯度块，保持每块 32 行与原边界检查。按原时间逆序执行标量门控及梯度更新，每次测量前还原 dh。

[历史配对中位数](results/20261224/summary.json) **1.511×**，7/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator gc064
~~~
