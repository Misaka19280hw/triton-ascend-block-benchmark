# sg002 · _paged_mla_fwd_kernel

定义 369 · sgl-kernel-npu · CV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `9b71a11897bc29322a1effd87c5d97eeac1eaa38`，源文件 `python/sgl_kernel_npu/sgl_kernel_npu/attention/decode_attention.py` 第 6 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [28, 8, 1] → [28, 2, 1]。Q头 16→64。同一 KV 头内合并 Q 头，保留 K/V 读取、三个点积及两次长度 128 的逐头归约。

[历史配对中位数](results/20261224/summary.json) **2.178×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator sg002
~~~
