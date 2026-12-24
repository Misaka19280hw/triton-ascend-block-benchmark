# gc039 · token_shift_fwd_kernel_long

定义 119 · flash-linear-attention · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/modules/token_shift.py` 第 160 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [128, 8, 1] → [128, 1, 1]。Y 轴并行合并 8 个序列。每个逻辑 PID 独立判断首行，分支按行掩码执行，保留原列掩码、两支减法和时间循环。

[历史配对中位数](results/20261224/summary.json) **3.591×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator gc039
~~~
