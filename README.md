# Triton-Ascend Block 合并 Benchmark

按来源和内核独立保存 Triton 原始函数、冻结规格、F1 与手改合并 TTIR、正确性检查及 Ascend 950PR 实测结果。目录和命令行参考 [triton-operator-benchmarks](https://github.com/elstainniles/triton-operator-benchmarks/tree/e6cf7c979f4b09968c59f25a15a542d282c9c7f2)。

[算子目录](catalog.json) · [按规格查成绩](data/results.csv) · [A5 运行指南](docs/TESTING.md) · [新入口验证](docs/VALIDATION.md) · [来源与许可](NOTICE)

## 算子库

2026-12-24 归档 474 个按代码位置和符号区分的定义。**199 项可执行，192 项计入达标**。另外 7 项有正确性异常、未过线记录或仍待复核，保留复现入口。其余 275 项仅保存原函数。

在 192 个达标定义各自入选的原始 A5 批次中，161 个与 F1 逐位一致（CV 40 个，VV 121 个），31 个有数值差异，按当次容差通过。[逐项结果](docs/original-output-checks.json)只涵盖对应输入和编译结果。

F1 从 `kernels.py` 中抽出的 Triton 函数直接编译，校验生成的 TTIR 与 `f1.ttir` 正文相同。原样重编对照使用 F1 TTIR，合并版直接编译 `merged.ttir`。两端共用同一份输入、编译选项和原始分块，合并后按物理 PID 覆盖原有逻辑网格。

| 来源目录 | 全部定义 | 可执行 | 计入 CV ≥ 2× | 计入 VV ≥ 1.5× | 仅归档 |
|---|---:|---:|---:|---:|---:|
| [LigerKernel](operators/liger_kernel/) | 74 | 50 | 1 | 45 | 24 |
| [flash-linear-attention](operators/flash_linear_attention/) | 292 | 120 | 38 | 81 | 172 |
| [sgl-kernel-npu](operators/sgl_kernel_npu/) | 48 | 19 | 1 | 17 | 29 |
| [vllm-ascend](operators/vllm_ascend/) | 60 | 10 | 0 | 9 | 50 |
| **合计** | 474 | 199 | 40 | 152 | 275 |

当前计入达标的比例是 **192/474（40.51%）**。用 `--operator retained` 选择这些样本。fl029 复测为 2.003×，处于 CV 门槛附近。[vl015](operators/vllm_ascend/layer_norm_fwd_kernel/) 在两批有效复测中分别得到 0.946× 和 4.991×，可单独运行。只用达标样本评估入口门槛会产生选择偏差。单内核的结果不能保证其它规格或完整模型同样加速。

192 个达标源码定义对应 189 对不同的 F1 与合并版二进制。以下定义在各自测试规格上生成了相同的二进制对，分析跨实现泛化时应合并计算。

gc021 / gc022、lk010_0 / lk053_2、sg010 / vl012

## 达标规格的加速比

每个定义选取归档中的一个规格，按定义等权汇总。每组分别取 F1 和合并版 16 次设备耗时的中位数，相除后再取 10 组比值的中位数。最后一列为各定义耗时降幅的算术平均。只统计入选规格，无法推算整库或端到端收益。

| 类别 | 定义数 | 算术平均 | 几何平均 | 中位数 | 平均耗时降幅 |
|---|---:|---:|---:|---:|---:|
| CV | 40 | 3.10× | 2.86× | 2.57× | 63.4% |
| VV | 152 | 3.09× | 2.64× | 2.28× | 57.9% |
| 合计 | 192 | 3.09× | 2.68× | 2.38× | 59.0% |

## 从合并 TTIR 反抽的 Triton 内核

[反抽内核与验证结果](docs/RECONSTRUCTED.md)涵盖全部 192 个达标定义。每个目录的 `merged_kernel.py` 都提供独立的 `@triton.jit` 函数。以 Liger 残差 RMSNorm 为例，可对照 [F1](operators/liger_kernel/_fused_add_rms_norm_forward_kernel_no_tiling/kernels.py)、[手改 TTIR](operators/liger_kernel/_fused_add_rms_norm_forward_kernel_no_tiling/merged.ttir) 和 [反抽版](operators/liger_kernel/_fused_add_rms_norm_forward_kernel_no_tiling/merged_kernel.py)。

反抽版只适用于随附的 `spec.json` 与物理网格。下列命令从 Python 源码重新编译并核对输出。表中性能来自原始 TTIR 配对实验。

```bash
python -I tools/run.py run --operator lk003_4 --variants reconstructed \
  --physical-card 0 --environment environment.local.json --output runs/python-check
```

## 快速上手

离线命令只用 Python 3.10+ 标准库。在仓库根目录运行。

```bash
python tools/run.py list --operator sgl
python tools/run.py plan --operator K33-04 --variants all
python tools/verify_repository.py
python -m unittest discover -s tests -v
```

上卡所需的输入构造与校验代码已经随仓保存，无需旧实验目录。需要另行配置匹配的编译器、CANN、Torch 和设备运行环境。详见[运行指南](docs/TESTING.md)。

```bash
python -I tools/run.py run --operator K33-04,fl019 --variants all \
  --physical-card 1 --environment environment.local.json --output runs/first
python bench.py compare runs/first/summary.json
```

每次运行会新建目录并写入汇总和逐项日志。仅测基线可传 `--variants baseline`，只查正确性可加 `--correctness-only`。使用 `--operator executable` 串行运行全部 199 项。

独立运行入口在 A5 上完成了 104 个定义的有效验证，其中 100 个完成配对计时。其余可执行样本的设备数据来自原始实验批次。[验证范围与失败记录](docs/VALIDATION.md)

## 一个算子存什么

以 [K33-04](operators/sgl_kernel_npu/add_gemma_rms_norm_kernel/) 为例，1×256 的输入按仓库逻辑启动 56 个 PID。合并版按 7 组执行，每组依次处理 8 个原始 PID。

| 文件 | 用途 |
|---|---|
| `upstream/kernel.py`、`operator.json` | 原始函数、提交、路径、行号、许可和 SHA-256 |
| `kernels.py`、`cases.json`、`spec.json` | 执行入口、规格、布局、参数、分块与种子 |
| `merged_kernel.py` | 从达标规格的合并 TTIR 生成的 Triton 程序 |
| `f1.ttir`、`merged.ttir` | 同规格的原始和手改 TTIR，源位置已去除绝对路径 |
| `results/20261224/` | 历史实测摘要和逐组设备 Duration |

每项的输入与校验由 [opbench/runtime_data](opbench/runtime_data/) 的共享适配器提供。199 项函数签名与函数体均核对原仓源码。110 项为固定配置运行调整了外层装饰器，未复现上游所有自动调优过程。仅归档项会在计划中显示 `not_executable`。

## 历史计时

每组各取 16 个设备耗时的中位数，再对 10 组 F1 与合并版的比值取中位数。CV 门槛 2×，VV 门槛 1.5×。仅接受 Block 合并引起的逻辑 PID、维度、地址和掩码映射变化。固定原始分块与数学语义，拒绝额外去重、删掉边界保护或将动态行距替换成测试常量。

[完整索引](data/inventory.csv) · [历史归档清单](data/manifest.json) · [五项独立基线复核](data/f1-audit.json) · [维护说明](CONTRIBUTING.md)

保留 `python bench.py verify`、`python bench.py list --kind CV` 和 `python bench.py show K33-04`。原始实验目录的导入及复跑工具见 [replay](replay/README.md)。
