# 从合并 TTIR 生成的 Triton 内核

本批覆盖 192 个达标定义，含 40 个 CV、152 个 VV。每个 `merged_kernel.py` 都是可读的 `@triton.jit` 源码。生成器用 `kernels.py` 恢复调用签名及 JIT 装饰器，用 `merged.ttir` 还原函数体。函数名与原始定义相同，请分模块导入。运行反抽函数无需读取 TTIR。

- [Liger 残差 RMSNorm](../operators/liger_kernel/_fused_add_rms_norm_forward_kernel_no_tiling/merged_kernel.py) 将 112 个逻辑块分给 28 个物理块，每组 4 行独立归约。
- [FLA GRPO 前向](../operators/flash_linear_attention/grpo_fwd_kernel/merged_kernel.py) 将 8 行分为一组，包含跳过行的组仍逐行判断。
- [FLA IPLR 反向](../operators/flash_linear_attention/fused_recurrent_bwd_kernel__0233/merged_kernel.py) 同时处理 32 个逻辑头，保留两个时间循环。
- [完整源码索引](reconstructed-index.md)列出各版本源码、网格和校验结果。

## 使用范围

TTIR 已经固化形状、编译期参数以及本次输入选择的分支。反抽保留了原始参数顺序，所有参数都应按同目录的 `spec.json` 显式传入。使用 `cases.json` 的 `manual.grid` 启动反抽版，沿用原始精度、分块和指针别名。不能直接替换任意形状的上游函数。生成器只支持本归档中出现的 TTIR 子集，遇到未处理的指令会报错。

## 验证

- 在 Ascend 950PR 编译环境中，192 份反抽源码全部编译成功。两轮独立编译分别有 190 和 189 份二进制与归档一致。188 份两轮都一致。至少一轮不同的定义为 `fl019`、`fl020`、`fl042`、`sg002`。详见[源码和二进制摘要](reconstructed-binaries.json)。
- [A5 输出对照](reconstructed-device.json)仅涵盖实际回放的条目。每项分别编译原始 Triton F1、F1 TTIR 原样重编和反抽版 Triton，沿用已有的对应正确性检查。运行包不使用原合并 TTIR 编译内核。无效的设备记录单独保留。
- 本轮没有给反抽版计时。仓库的加速比来自手改 TTIR 的原始 A5 实验。二进制不同本身无法说明两个实现的输出或性能是否有差异。

在仓库根目录重新生成或只读核对源码。

```bash
python -I tools/extract_merged.py --check
python -I tools/extract_merged.py
```

在配置好的 Triton-Ascend 环境中，仅编译和比较二进制。可将 `--operator` 设为逗号分隔的 ID。编译脚本直接使用当前 Python 环境。

```bash
python -B tools/check_merged_jit.py --operator retained --output runs/compiled.json
```

按[运行指南](TESTING.md)配置设备后执行独立正确性对照。运行时会核对源码、输入规格和网格。输出目录须为新路径。

```bash
python -I tools/run.py plan --operator lk003_4,gc029 --variants reconstructed
python -I tools/run.py run --operator lk003_4,gc029 --variants reconstructed \
  --physical-card 0 --environment environment.local.json --output runs/check-python
```

使用 `--operator retained` 可依次验证本批全部定义。请查看输出目录中的 `summary.json` 及逐项的 `trace/report.json`。
