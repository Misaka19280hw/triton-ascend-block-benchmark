# sg030_2048_128_8 · experts_compute_identity_kernel

定义 397 · sgl-kernel-npu · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `9b71a11897bc29322a1effd87c5d97eeac1eaa38`，源文件 `python/sgl_kernel_npu/sgl_kernel_npu/moe/zero_experts_compute_identity.py` 第 7 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [2048, 1, 1] → [256, 1, 1]。沿 X 合并 8 个 token，每行独立按原索引计算权重并清零。两份原地修改的输入每次启动前还原。

[历史配对中位数](results/20261224/summary.json) **4.031×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator sg030_2048_128_8
~~~
