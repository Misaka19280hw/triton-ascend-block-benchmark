# fl025 · chunk_fwd_kernel_o

定义 165 · flash-linear-attention · CV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/common/chunk_o.py` 第 37 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [3, 1, 56] → [1, 1, 56]。按 Simple GLA 上层 T=16 的规则确定 BT=16。原仓调优选中 BK=128、BV=128。沿 X 合并 3 个连续 V 块，共享相同的 QK 点积和因果门控，保留两个 K 分块、全部加法顺序和输出精度。

[历史配对中位数](results/20261224/summary.json) **2.793×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator fl025
~~~
