# lk031_0 · embedding_backward_kernel

定义 31 · LigerKernel · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `4f3092a0d783e9536a546b5271749484443fc0b5`，源文件 `src/liger_kernel/ops/experimental/embedding.py` 第 41 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [2048, 1, 1] → [128, 1, 1]。沿 X 合并 16 个原始 M 块，每块 4 行。保留每个元素的原子加法、索引和掩码，启动前还原梯度表。直接调用原仓 experimental/embedding.py，与厂商版定义分开计数。

[历史配对中位数](results/20261224/summary.json) **4.519×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator lk031_0
~~~
