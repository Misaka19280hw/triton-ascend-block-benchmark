# vl046_217_8 · prepare_inputs_padded_kernel

定义 461 · vllm-ascend · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `30d4b84c7da4c27d6a1b3c257896c12de8f8280b`，源文件 `vllm_ascend/ops/triton/spec_decode/utils.py` 第 22 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [55, 1, 1] → [7, 1, 1]。沿 X 合并 8 个请求块，每个原块 4 行。原来的 55 个逻辑 PID 映射到 7 个物理 PID，最后一组用原掩码保护 7 个越界元素，首项仍单独判断前缀。

[历史配对中位数](results/20261224/summary.json) **1.699×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator vl046_217_8
~~~
