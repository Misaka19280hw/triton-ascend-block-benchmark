# gc091 · fused_recurrent_gsa_inference_kernel

定义 254 · flash-linear-attention · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/gsa/fused_recurrent.py` 第 18 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [896, 1, 1] → [56, 1, 1]。按连续的 16 个 batch/head 合并，对每个原 PID 独立执行两个状态更新、softmax 和输出写回。保持 NG=1 时输入输出状态共享存储，每次启动前恢复两个初态。

[历史配对中位数](results/20261224/summary.json) **1.540×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator gc091
~~~
