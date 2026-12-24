# V53-02 · _topk_log_softmax_kernel

定义 468 · vllm-ascend · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `30d4b84c7da4c27d6a1b3c257896c12de8f8280b`，源文件 `vllm_ascend/worker/v2/sample/logprob.py` 第 28 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [96, 1, 1] → [48, 1, 1]。相邻两行并行执行，保留先 maximumf 再 maxnumf 归约的顺序和两轮循环。

[历史配对中位数](results/20261224/summary.json) **1.556×**，9/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · CORRECTNESS_VALIDATED

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator V53-02
~~~
