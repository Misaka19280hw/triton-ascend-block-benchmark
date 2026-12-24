# gc054 · chunk_abc_bwd_kernel_rcum_intra

定义 134 · flash-linear-attention · CV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/abc/chunk.py` 第 785 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [4, 8, 28] → [1, 8, 28]。沿 X 合并相邻四个槽位块。每组保留原因果掩码、时间方向和分块内反向累加，仍然对 doo 原地读写。每次调用前单独恢复跨块累积值。

[历史配对中位数](results/20261224/summary.json) **2.092×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator gc054
~~~
