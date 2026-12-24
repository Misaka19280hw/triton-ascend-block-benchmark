# gc060 · chunk_comba_cumsum_scalar_bwd_kernel

定义 149 · flash-linear-attention · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/comba/utils.py` 第 108 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [32, 256, 1] → [32, 32, 1]。Y 轴 F8。相邻头各占一个新列，列步长为 1，原时间维逻辑保留。每个逻辑块独立归约。扫描轴与方向未变。保留原计算和全部逻辑写回

[历史配对中位数](results/20261224/summary.json) **5.504×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

编译器自动切换模式 mix_simd_simt → simd。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator gc060
~~~
