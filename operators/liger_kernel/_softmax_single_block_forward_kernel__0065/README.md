# lk065 · _softmax_single_block_forward_kernel

定义 65 · LigerKernel · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `4f3092a0d783e9536a546b5271749484443fc0b5`，源文件 `src/liger_kernel/ops/softmax.py` 第 12 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [3584, 1, 1] → [224, 1, 1]。相邻 16 行共用行循环，原步长 3584 未改，3584 行均执行一次，最大值和指数和按行独立。

[历史配对中位数](results/20261224/summary.json) **3.162×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator lk065
~~~
