# lk040_4 · _fused_neighborhood_attention_grad_v_kernel

定义 40 · LigerKernel · CV

[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)

版本 `4f3092a0d783e9536a546b5271749484443fc0b5`，源文件 `src/liger_kernel/ops/fused_neighborhood_attention.py` 第 525 行。

[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · [F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)

逻辑网格 [512, 1, 4] → [512, 1, 1]。Z 轴合并 4 个相邻的 V 梯度输出列块，使用原有点积及邻域，逐块的归约长度不变。

[历史配对中位数](results/20261224/summary.json) **3.209×**，10/10 组过线。[设备计时](results/20261224/timings.json)

[新入口验证](../../../docs/VALIDATION.md) · UNDER_REVIEW

暂不计入 retained。原样重编的 F1 在一次新入口回放中重复执行结果不一致。

在仓库根目录查看本例的执行计划。

~~~bash
python tools/run.py plan --operator lk040_4
~~~
