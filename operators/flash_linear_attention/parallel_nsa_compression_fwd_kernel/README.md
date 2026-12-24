# gc098 · parallel_nsa_compression_fwd_kernel

定义 291 · flash-linear-attention · CV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `5752e83ce7e469cfc0a3145bf20d3c902b716d48`，源文件 `fla/ops/nsa/compression.py` 第 30 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [1023, 1, 2] → [78, 1, 2]。前 15 个时间位置逐个执行，其余 1008 个沿 X 每 16 个一组。单个 KV 头、每个位置 16 个查询头，组内 (t+1)//64 相等。保留原有因果判断、归约和空前缀写回。

[历史配对中位数](results/20261224/summary.json) **2.336×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[合并版 Triton Python](merged_kernel.py) · [反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。

[新入口验证](../../../docs/VALIDATION.md) · PAIRED_VALIDATED

外层装饰器按固定分块实验调整。函数参数和函数体保留原样。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator gc098
~~~
