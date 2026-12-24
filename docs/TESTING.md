# 测试与复跑

## 浏览和选择

在根目录运行。查看与校验只需 Python 3.10+ 标准库。命令在隔离模式下也会定位当前仓库。

```bash
python -I tools/run.py list --operator fla
python -I tools/run.py plan --operator V04-04,K33-04 --variants all
python -I tools/run.py plan --operator 399 --case-id K33-04
python -I tools/run.py plan --operator sgl --suite fp16
python -I tools/verify_repository.py
python -m unittest discover -s tests -v
```

- 可按清单 ID、数字定义号、唯一内核名、算子目录或别名选择。多个选择用逗号分隔。重名时使用清单 ID。
- `liger`、`fla`、`sgl`、`vllm` 选择来源。这里的 vllm 指 vllm-ascend。`cv`、`vv` 和 `executable` 只选可运行项。`all` 遍历全部定义，仅归档条目记为 `not_executable`。
- `retained` 选择本次统计计入的用例。新入口存在有效配对未达到门槛的用例仍在 `executable` 中。历史结果和当前统计分别见 `data/results.csv` 中的 `passed` 和 `retained`。
- 每个可执行条目目前有一个已审核规格。`--suite smoke` 与 `all` 使用相同登记尺寸，不缩小输入。精度筛选支持 fp32、bf16、fp16、other。混合类型优先按输入中的 BF16、FP16、FP32 顺序归类，实际输入及输出类型见每项 spec.json。
- `baseline` 只执行原始 F1。`manual` 和 `all` 均包含作为精度和性能对照的 F1。候选仅使用冻结的 merged.ttir，原始分块、数学运算和逻辑任务保持不变。

## 在设备上运行

使用 [环境示例](environment.example.json) 创建本地 `environment.local.json`，填入实际的 Python 解释器路径和包含 triton 的 site 目录。也可以在当前 Python 和 PYTHONPATH 均已配置时省略环境文件。不要将本地文件提交到仓库。

需要 Ascend950PR_9579、CANN、torch、torch_npu、Triton-Ascend、部分 FLA 用例依赖的 packaging，以及对应的隔离编译库。编译库的 SHA-256 和提交见 [manifest](../data/manifest.json)。运行器核验库和卡型。仓库已内置内核和输入生成逻辑，未打包二进制和工具链。

```bash
source /usr/local/Ascend/cann/set_env.sh
export TRITON_BACKENDS_IN_TREE=1
python -I tools/run.py run --operator K33-04 --variants baseline \
  --environment environment.local.json --physical-card 1 --output runs/k33-f1
python -I tools/run.py run --operator K33-04 --correctness-only \
  --environment environment.local.json --physical-card 1 --output runs/k33-check
python -I tools/run.py run --operator K33-04,fl019,V04-04 --variants all \
  --environment environment.local.json --physical-card 1 --output runs/paired
python bench.py compare runs/paired/summary.json
```

上例卡号仅为示例。使用可用的物理卡号。先检查单个规格，再按来源、类型或 ID 批量执行。整批会为每个条目新建进程和编译缓存，串行运行。目标目录必须不存在。若设备繁忙，保留记录并换空闲批次验证。

## 输出与判定

每次写入独立目录，包含 `plan.json`、`performance.csv`、`summary.json`。逐项写入 `result.json`、`run.log` 和 `trace/report.json`。计时模式还保存 profiler 的 `trace/kernel_details.csv`。正确性模式不生成性能结论。

各适配器按原始分配顺序和种子生成输入，保留别名、索引和必要的缓冲区恢复。逐项执行已配套的输出及保护区检查，部分样本还有独立 CPU 数值参考。未通过检查、设备忙或计时不完整的记录为 invalid。数据来自设备 Duration，编译和主机启动不计入。

每个方案每组 16 条 Duration 取中位数。对 10 组 F1 与合并版的配对比值再取中位数，CV ≥ 2×、VV ≥ 1.5×。重编 F1 与直接 JIT 的二进制若不同，重编对照也要过线。状态 below_threshold 表示测量有效但未达门槛。退出码 0 表示完成且所测项通过，1 表示有未达标项，2 表示输入或执行异常、测量无效或没有可执行项。
