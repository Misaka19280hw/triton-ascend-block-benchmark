# lk033 · _fused_add_rms_norm_forward_kernel

定义 33 · LigerKernel · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `4f3092a0d783e9536a546b5271749484443fc0b5`，源文件 `src/liger_kernel/ops/fused_add_rms_norm.py` 第 33 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [512, 1, 1] → [128, 1, 1]。残差加法、平方和、倒均方根和三次写回均保留，权重按列读取后广播。

[历史配对中位数](results/20261224/summary.json) **2.323×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator lk033
~~~
