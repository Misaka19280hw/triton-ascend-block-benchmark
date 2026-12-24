# gc049 · chunk_abc_bwd_kernel_intra_V

定义 129 · flash-linear-attention · CV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/abc/chunk.py` 第 454 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [4, 8, 28] → [1, 8, 28]。将 4 个相邻的 64 列槽位块沿 X 合并，保留时间方向的 16 行子块、64 行分块、原因果掩码和点积收缩维 16。每个槽位独立写出 dq 和 dk，每个输出元素恰好写一次。

[历史配对中位数](results/20261224/summary.json) **3.385×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator gc049
~~~
