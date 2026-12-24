# fl147 · parallel_simple_gla_fwd_kernel

定义 340 · flash-linear-attention · CV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/simple_gla/parallel.py` 第 47 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [6, 1, 28] → [2, 1, 28]。SimpleGLA 前向，沿 V 合并三个 64 列块，原网格 6×1×28 变为 2×1×28。K=32、BT=128、BS=32、全部四个点积的收缩维和因果掩码不变。

[历史配对中位数](results/20261224/summary.json) **3.078×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator fl147
~~~
