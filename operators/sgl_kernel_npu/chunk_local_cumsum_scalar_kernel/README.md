# sg010 · chunk_local_cumsum_scalar_kernel

定义 377 · sgl-kernel-npu · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `9b71a11897bc29322a1effd87c5d97eeac1eaa38`，源文件 `python/sgl_kernel_npu/sgl_kernel_npu/fla/cumsum.py` 第 27 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [56, 8, 1] → [7, 8, 1]。SGL 分段前缀和，公开入口 chunk_size=256，形状 8×14336×4。沿 X 合并 8 个完整程序，8 个分段各自沿 256 项扫描。上层调用当前固定使用 64，不能外推为默认路径收益。

[历史配对中位数](results/20261224/summary.json) **3.343×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator sg010
~~~
