# fl104 · kda_gate_fwd_kernel

定义 268 · flash-linear-attention · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/kda/gate.py` 第 88 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [28, 32, 1] → [28, 1, 1]。按 Y 轴并行合并 32 个 head 的原始 PID。保持原 BT=128、D=1 和时间步长，每个 head 各自读 A_log 和偏置，逐元素保留原分支、指数、对数与乘法。仅确认单列规格。

[历史配对中位数](results/20261224/summary.json) **6.148×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator fl104
~~~
