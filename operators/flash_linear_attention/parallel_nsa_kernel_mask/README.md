# gc100 · parallel_nsa_kernel_mask

定义 296 · flash-linear-attention · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/nsa/parallel.py` 第 272 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [512, 1, 32] → [512, 1, 1]。沿 Z 轴并行合并 32 个逻辑 PID，逐项保留块号上下界和因果判断。仅在组内存在有效写入时进入原写回分支，并按每个 PID 的原条件写入。

[历史配对中位数](results/20261224/summary.json) **6.461×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

编译器自动切换模式 simd → mix_simd_simt。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator gc100
~~~
