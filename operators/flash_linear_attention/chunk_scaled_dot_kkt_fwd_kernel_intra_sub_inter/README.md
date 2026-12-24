# fl052 · chunk_scaled_dot_kkt_fwd_kernel_intra_sub_inter

定义 202 · flash-linear-attention · CV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/gated_oja_rule/chunk_kkt.py` 第 91 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [2, 16, 28] → [2, 4, 28]。Gated Oja 块间计算，沿 Y 合并同一行的四个逻辑列块。保留原始下三角写入范围，每行分别处理 0、16、32、48 列。点积收缩维保持 64。

[历史配对中位数](results/20261224/summary.json) **2.026×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_BELOW_THRESHOLD

有有效的设备复测低于门槛。可单独复现，未计入 retained。

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator fl052
~~~
