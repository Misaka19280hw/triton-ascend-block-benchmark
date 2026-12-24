# A5 运行适配器

`opbench.runtime.prepare` 从本目录组装设备脚本。无需在开发机导入 Torch、Triton 或访问 NPU。运行时读取算子目录中的 `kernels.py`、`spec.json` 以及已审核的 TTIR，核对文件摘要后写入单独的运行目录。

| 文件 | 作用 |
| --- | --- |
| `recipes.json` | 记录各样本的适配器、输入分配顺序、计时顺序和归档中的候选名称。部分样本的分配顺序与形参顺序不同，改变分配顺序会改变随机输入。 |
| `header.py`、`driver.py` | 检查设备和编译库，执行正确性检查，按需采集和解析设备计时。 |
| `compile_jit.py` | 按给定的输入张量编译 F1。配对模式还编译原样 TTIR 和指定的合并 TTIR。 |
| `compile_fla.py` | 保留 11 项 FLA 样本的直接 launch 及 JIT 特化。6 项仅校验 F1 重编二进制，不独立采样重编耗时。 |
| `fixture_*.py` | 为各类入口生成输入，检查输出、缓冲区和重复执行结果。部分入口另有 CPU 参考。 |
| `extra_reference.py` | 补充 FLA 的位置索引、KL 散度、旋转位置编码、KDA 和递推等 CPU 对照。RWKV4 反向使用正向生成的中间状态，逐 batch 检查梯度。 |
| `domain.py`、`*_reference.py` | 数值域构造以及选定算子的独立数值检查。 |
| `fla_pinned_cache.py` | 部分 FLA 内核依赖的上游辅助代码，保留上游 MIT 声明。 |

以上脚本片段在单个设备进程的同一命名空间执行，脱离组装流程直接导入单一片段不会完成测试。仅基线模式不写入合并版 TTIR。仅正确性模式不启动 profiler，也不生成计时成绩。
