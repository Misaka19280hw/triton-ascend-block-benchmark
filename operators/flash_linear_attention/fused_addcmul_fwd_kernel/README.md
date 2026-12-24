# gc114 · fused_addcmul_fwd_kernel

定义 331 · flash-linear-attention · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/rwkv7/fused_addcmul.py` 第 55 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [8, 128, 1] → [8, 32, 1]。沿 Y 轴合并 4 个相邻时间块。保留原始 BT=8 和全部特征列，物理 PID 映射至首个逻辑 PID，将 4 组时间索引并排，保留各路计算与边界判断。

[历史配对中位数](results/20261224/summary.json) **2.403×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator gc114
~~~
