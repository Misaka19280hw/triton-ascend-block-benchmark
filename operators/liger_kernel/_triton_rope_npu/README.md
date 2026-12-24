# lk019_6 · _triton_rope_npu

定义 19 · LigerKernel · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `4f3092a0d783e9536a546b5271749484443fc0b5`，源文件 `src/liger_kernel/ops/backends/_ascend/ops/rope.py` 第 10 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [56, 1, 1] → [7, 1, 1]。沿 X 合并八个旋转位置编码逻辑块，保留两头各自的左右半列、旋转公式和原地写回。该规格固定 56 行、56 个逻辑 PID，所有块均执行一行。物理程序数乘八后用于恢复原网格。

[历史配对中位数](results/20261224/summary.json) **1.528×**，7/10 组过线。[设备计时](results/20261224/timings.json)

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_BELOW_THRESHOLD

有有效的设备复测低于门槛。可单独复现，未计入 retained。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator lk019_6
~~~
