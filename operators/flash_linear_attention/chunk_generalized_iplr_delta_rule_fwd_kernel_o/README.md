# fl072 · chunk_generalized_iplr_delta_rule_fwd_kernel_o

定义 231 · flash-linear-attention · CV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/generalized_delta_rule/iplr/chunk.py` 第 209 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [8, 2, 56] → [2, 2, 56]。X 轴合并 4 个相邻 V 块。每个块保留原来的 64 列，按列拼接累加器，保持 K=256、归约顺序、掩码和动态地址。

[历史配对中位数](results/20261224/summary.json) **2.262×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator fl072
~~~
