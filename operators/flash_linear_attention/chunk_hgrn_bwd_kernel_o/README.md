# fl095 · chunk_hgrn_bwd_kernel_o

定义 258 · flash-linear-attention · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/hgrn/chunk.py` 第 179 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [1, 896, 1] → [1, 56, 1]。沿 Y 合并 16 个 batch，使用原始 s_b 计算各自的状态地址。保留每个 batch 的两个时间块、首行分支和 dx、dg 写回。每次启动前还原 dx。仅验证特征维为 1 的规格。

[历史配对中位数](results/20261224/summary.json) **8.529×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator fl095
~~~
