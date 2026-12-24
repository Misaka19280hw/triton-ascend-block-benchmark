# K13-02 · fused_gdn_gating_kernel_without_sigmoid_kernel

定义 379 · sgl-kernel-npu · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `9b71a11897bc29322a1effd87c5d97eeac1eaa38`，源文件 `python/sgl_kernel_npu/sgl_kernel_npu/fla/fused_gdn_gating.py` 第 132 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [48, 1, 1] → [6, 1, 1]。沿行合并，逐个逻辑 PID 比较 batch 边界，保留头掩码。

[历史配对中位数](results/20261224/summary.json) **1.719×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · BASELINE_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator K13-02
~~~
