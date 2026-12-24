# vl024 · _layer_norm_fwd_1pass_kernel_npu

定义 439 · vllm-ascend · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `30d4b84c7da4c27d6a1b3c257896c12de8f8280b`，源文件 `vllm_ascend/ops/triton/layernorm_gated.py` 第 16 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [1792, 1, 1] → [112, 1, 1]。沿 X 合并 16 个连续的 64 行块，1792 个逻辑块映射到 112 个物理块。每行仍按 8 列计算并分别写回 Y、Mean、Rstd。当前规格为 114688 行。57344 行的独立复测未达标，旧记录单独保存。

[历史配对中位数](results/20261224/summary.json) **1.570×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator vl024
~~~
