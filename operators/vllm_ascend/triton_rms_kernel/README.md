# vl043_1x64_16_8_pid · triton_rms_kernel

定义 458 · vllm-ascend · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `30d4b84c7da4c27d6a1b3c257896c12de8f8280b`，源文件 `vllm_ascend/ops/triton/rms_norm.py` 第 6 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [56, 1, 1] → [7, 1, 1]。沿 X 合并 8 个行块。保留原来的 56 个逻辑 PID，每个负责 2 行，原有循环上界、行掩码和 16 列 RMS 归约不变。测试输入为 [1,64,16]。

[历史配对中位数](results/20261224/summary.json) **1.925×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator vl043_1x64_16_8_pid
~~~
