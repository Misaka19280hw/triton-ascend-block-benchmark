# fl097 · fused_recurrent_hgrn_bwd_kernel

定义 260 · flash-linear-attention · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/hgrn/fused_recurrent.py` 第 93 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [4, 56, 1] → [1, 56, 1]。X 轴 F4。%o_d_2 相邻范围由 128 扩为 512，沿用原逻辑块偏移。分支控制不依赖合并轴。逐元素或原同一条件比较保留。保留原计算和全部逻辑写回

[历史配对中位数](results/20261224/summary.json) **2.269×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator fl097
~~~
