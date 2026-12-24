# gc105 · chunk_rwkv6_fwd_A_kernel_intra_sub_intra_merge

定义 318 · flash-linear-attention · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/rwkv6/chunk.py` 第 367 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [32, 4, 64] → [32, 4, 4]。Z 轴 F16。按原头编号增设首维，输入及输出跨头步长 16 和 64，原边界轴顺移。分支控制不依赖合并轴。逐元素或原同一条件比较保留。保留原计算和全部逻辑写回

[历史配对中位数](results/20261224/summary.json) **2.537×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator gc105
~~~
