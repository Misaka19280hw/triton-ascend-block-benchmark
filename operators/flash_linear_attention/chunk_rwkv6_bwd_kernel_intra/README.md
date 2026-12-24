# fl143 · chunk_rwkv6_bwd_kernel_intra

定义 320 · flash-linear-attention · CV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/rwkv6/chunk.py` 第 501 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [4, 8, 28] → [1, 8, 28]。RWKV6 块内反向，沿特征列合并 4 个 64 列的输出块。保留 16 个时间步的点积收缩维及每个子块内的门控和掩码，分别核对 dq 和 dk。

[历史配对中位数](results/20261224/summary.json) **2.404×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator fl143
~~~
