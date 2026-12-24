# sg024 · _causal_conv1d_update_kernel_npu_tiled

定义 391 · sgl-kernel-npu · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `9b71a11897bc29322a1effd87c5d97eeac1eaa38`，源文件 `python/sgl_kernel_npu/sgl_kernel_npu/mamba/causal_conv1d.py` 第 32 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [10, 8, 1] → [10, 4, 1]。SGLang 因果卷积更新，沿 Y 合并相邻两个 512 通道块。原仓每个批次块处理两个序列，每序列四个 token，保留输入与输出的地址别名，每次调用前恢复输入及卷积缓存。

[历史配对中位数](results/20261224/summary.json) **1.506×**，7/10 组过线。[设备计时](results/20261224/timings.json)

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_BELOW_THRESHOLD

有有效的设备复测低于门槛。可单独复现，未计入 retained。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator sg024
~~~
