# gc093 · kda_gate_bwd_kernel

定义 269 · flash-linear-attention · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/kda/gate.py` 第 144 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [512, 16, 1] → [512, 2, 1]。Y 轴 F8。八头独立计算，每头步长 16，归约与边界轴随首维顺移。每个逻辑块独立归约。保留原计算和全部逻辑写回

[历史配对中位数](results/20261224/summary.json) **3.386×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator gc093
~~~
