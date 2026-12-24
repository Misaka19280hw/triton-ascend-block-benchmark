# sg025 · _causal_conv1d_update_kernel

定义 392 · sgl-kernel-npu · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `9b71a11897bc29322a1effd87c5d97eeac1eaa38`，源文件 `python/sgl_kernel_npu/sgl_kernel_npu/mamba/causal_conv1d.py` 第 975 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [16, 8, 1] → [16, 1, 1]。只合并 Y 轴的 8 个 128 特征块，范围扩至 1024，保留特征上界和所有状态写回。两处分支依赖序列或状态槽，与特征轴无关。

[历史配对中位数](results/20261224/summary.json) **2.593×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

编译器自动切换模式 simd → mix_simd_simt。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator sg025
~~~
