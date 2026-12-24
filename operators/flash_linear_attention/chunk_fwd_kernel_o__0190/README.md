# fl044 · chunk_fwd_kernel_o

定义 190 · flash-linear-attention · CV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/gated_delta_product/chunk_deltaproduct_o.py` 第 36 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [4, 1, 28] → [2, 1, 28]。V 64→128。保留完整 64×64 注意力乘积，只给加宽的输出累加器增补同值零张量。

[历史配对中位数](results/20261224/summary.json) **2.990×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator fl044
~~~
