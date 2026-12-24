# qk4096 · fused_split_qk_norm_kernel

定义 401 · sgl-kernel-npu · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `9b71a11897bc29322a1effd87c5d97eeac1eaa38`，源文件 `python/sgl_kernel_npu/sgl_kernel_npu/norm/fused_split_qk_norm.py` 第 7 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [4096, 1, 1] → [512, 1, 1]。八行并行，输入、归一化输出、位置分量分别按 1088、512、64 偏移。两路归约与三次写回均保留，权重偏置按列广播。

[历史配对中位数](results/20261224/summary.json) **5.456×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator qk4096
~~~
