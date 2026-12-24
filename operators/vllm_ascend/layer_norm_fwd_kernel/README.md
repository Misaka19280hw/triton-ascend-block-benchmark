# vl015 · layer_norm_fwd_kernel

定义 430 · vllm-ascend · VV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `30d4b84c7da4c27d6a1b3c257896c12de8f8280b`，源文件 `vllm_ascend/ops/triton/fla/layernorm_guard.py` 第 22 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [4096, 1, 1] → [64, 1, 1]。X 轴合并 64 行。逐行恢复原循环次数，用有效行及原列掩码保护访存。保留动态步长和原来两次行内归约，未手动指定执行模式。

[历史配对中位数](results/20261224/summary.json) **5.119×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_MIXED

有有效的设备复测低于门槛。可单独复现，未计入 retained。

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

编译器自动切换模式 simd → mix_simd_simt。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator vl015
~~~
