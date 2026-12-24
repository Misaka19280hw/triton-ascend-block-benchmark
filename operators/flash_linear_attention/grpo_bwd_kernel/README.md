# gc028 · grpo_bwd_kernel

定义 102 · flash-linear-attention · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/modules/grpo.py` 第 156 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [14336, 1, 1] → [896, 1, 1]。GRPO 反向，合并 X 轴相邻 16 个完成位置。组内全部激活时并行，含跳过位置时逐行执行原分支。保留每行的词表掩码、屏障、原地 logits 写回和跳过行的清零，每次调用前恢复输入。

[历史配对中位数](results/20261224/summary.json) **2.306×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

编译器自动切换模式 simd → mix_simd_simt。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator gc028
~~~
