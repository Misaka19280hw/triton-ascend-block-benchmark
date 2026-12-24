# vl006_56_4096_8 · token_bin_counts_and_mask_kernel

定义 421 · vllm-ascend · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `30d4b84c7da4c27d6a1b3c257896c12de8f8280b`，源文件 `vllm_ascend/ops/triton/bincount.py` 第 31 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [56, 16, 1] → [7, 16, 1]。沿 X 将同一行相邻的 8 个逻辑 PID 合在一起，每个原块处理 256 个 token。保持原顺序、词表边界、填充判断和逐元素原子加。每次启动前清零直方图。

[历史配对中位数](results/20261224/summary.json) **2.552×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator vl006_56_4096_8
~~~
