# fl087 · chunk_gsa_fwd_k_kernel_inter

定义 249 · flash-linear-attention · CV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/gsa/chunk.py` 第 38 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [12, 2, 56] → [2, 2, 56]。沿 X 合并 6 个 V 块，保留原 K 循环、门控和点积顺序。原来只有 i_v 为零的 PID 写出 A，合并后仍恰好写一次。

[历史配对中位数](results/20261224/summary.json) **2.782×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator fl087
~~~
