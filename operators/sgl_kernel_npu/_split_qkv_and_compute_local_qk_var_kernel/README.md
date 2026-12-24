# sg045_56_128_4 · _split_qkv_and_compute_local_qk_var_kernel

定义 412 · sgl-kernel-npu · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `9b71a11897bc29322a1effd87c5d97eeac1eaa38`，源文件 `python/sgl_kernel_npu/sgl_kernel_npu/norm/split_qkv_tp_rmsnorm_rope.py` 第 9 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [56, 1, 1] → [14, 1, 1]。沿 X 合并 4 个相邻行，原来 56 个逻辑 PID 由 14 组处理。按原始 PID 总数迭代，Q 和 K 各自沿 128 列归约。Q、K、V 和两列局部方差对应原行写回。

[历史配对中位数](results/20261224/summary.json) **3.006×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator sg045_56_128_4
~~~
