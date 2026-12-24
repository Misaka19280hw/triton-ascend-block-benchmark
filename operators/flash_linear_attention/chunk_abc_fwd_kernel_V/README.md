# gc046 · chunk_abc_fwd_kernel_V

定义 126 · flash-linear-attention · CV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/abc/chunk.py` 第 249 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [6, 4, 56] → [1, 4, 56]。沿 X 合并相邻的 6 个 64 元素分块，覆盖 384 个独立位置，生成输出 o。保持每段 64 个时间步、16 个槽位和原始点积收缩维。

[历史配对中位数](results/20261224/summary.json) **2.042×**，9/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator gc046
~~~
