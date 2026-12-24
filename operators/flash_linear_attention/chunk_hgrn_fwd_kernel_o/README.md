# fl093 · chunk_hgrn_fwd_kernel_o

定义 256 · flash-linear-attention · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/hgrn/chunk.py` 第 95 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [1, 896, 1] → [1, 112, 1]。沿 Y 合并 8 个 batch。沿用原始 s_b 步长、各自的时间块、前一块末行索引、特征掩码与回写。每次启动前还原原地更新的 o。

[历史配对中位数](results/20261224/summary.json) **1.769×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator fl093
~~~
