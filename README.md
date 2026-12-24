# Triton-Ascend Block 合并 Benchmark

按来源和内核独立保存 Triton 原始函数、冻结规格、F1 与手改合并 TTIR、正确性检查及 Ascend 950PR 实测结果。目录和命令行参考 [triton-operator-benchmarks](https://github.com/elstainniles/triton-operator-benchmarks/tree/e6cf7c979f4b09968c59f25a15a542d282c9c7f2)。

[算子目录](catalog.json) · [按规格查成绩](data/results.csv) · [A5 运行指南](docs/TESTING.md) · [新入口验证](docs/VALIDATION.md) · [来源与许可](NOTICE)

## 算子库

2026-12-24 归档 474 个按代码位置和符号区分的定义。104 项有独立输入构造、输出检查和手改 TTIR，另外 370 项仅保存原函数。相同名称在不同文件中可对应多个定义。

| 来源目录 | 全部定义 | 可执行 | CV ≥ 2× | VV ≥ 1.5× | 仅归档 |
|---|---:|---:|---:|---:|---:|
| [LigerKernel](operators/liger_kernel/) | 74 | 28 | 0 | 28 | 46 |
| [flash-linear-attention](operators/flash_linear_attention/) | 292 | 63 | 18 | 45 | 229 |
| [sgl-kernel-npu](operators/sgl_kernel_npu/) | 48 | 11 | 1 | 10 | 37 |
| [vllm-ascend](operators/vllm_ascend/) | 60 | 2 | 0 | 2 | 58 |
| **合计** | **474** | **104** | **19** | **85** | **370** |

历史达标覆盖率为 **21.94%**。每项仅保留一个通过范围审核、在该规格达标的方案。只用这 104 项评估门槛会产生选择偏差。其余 370 项未入选的原因各不相同，不能据此判断性能。单内核的结果不保证其它规格或完整模型同样加速。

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

每次运行会新建目录并写入汇总和逐项日志。仅测基线可传 `--variants baseline`，只查正确性可加 `--correctness-only`。使用 `--operator executable` 串行运行全部 104 项。

新入口已在 A5 上抽查 9 个定义，其中 5 个完成配对计时，1 个仅测 F1，3 个只做正确性检查。其余 95 个可执行条目完成了离线运行包构建，性能沿用历史记录。[验证范围与失败记录](docs/VALIDATION.md)

## 一个算子存什么

以 [K33-04](operators/sgl_kernel_npu/add_gemma_rms_norm_kernel/) 为例，1×256 的输入按仓库逻辑启动 56 个 PID。合并版按 7 组执行，每组依次处理 8 个原始 PID。

| 文件 | 用途 |
|---|---|
| `upstream/kernel.py`、`operator.json` | 原始函数、提交、路径、行号、许可和 SHA-256 |
| `kernels.py`、`cases.json`、`spec.json` | 执行入口、规格、布局、参数、分块与种子 |
| `f1.ttir`、`merged.ttir` | 同规格的原始和手改 TTIR，源位置已去除绝对路径 |
| `results/20261224/` | 历史实测摘要和逐组设备 Duration |

每项的输入与校验由 [opbench/runtime_data](opbench/runtime_data/) 的共享适配器提供。104 项函数签名与函数体均核对原仓源码。61 项为固定配置运行调整了外层装饰器，未复现上游所有自动调优过程。仅归档项会在计划中显示 `not_executable`。

## 历史计时

每组各取 16 个设备耗时的中位数，再对 10 组 F1 与合并版的比值取中位数。CV 门槛 2×，VV 门槛 1.5×。仅接受 Block 合并引起的逻辑 PID、维度、地址和掩码映射变化。固定原始分块与数学语义，拒绝额外去重、删掉边界保护或将动态行距替换成测试常量。

[完整索引](data/inventory.csv) · [历史归档清单](data/manifest.json) · [五项独立基线复核](data/f1-audit.json) · [维护说明](CONTRIBUTING.md)

保留 `python bench.py verify`、`python bench.py list --kind CV` 和 `python bench.py show K33-04`。原始实验目录的导入及复跑工具见 [replay](replay/README.md)。
