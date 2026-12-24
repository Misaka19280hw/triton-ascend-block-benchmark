"""Regenerate operator indexes from the source inventory and the measured files."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from opbench.catalog import build, load, retained, SLUGS
from tools.import_kernels import LICENSES


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def function(path, name):
    tree = ast.parse(path.read_bytes(), filename=str(path))
    return next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == name)


def suite(data):
    args = data["args"]
    tensors = {k: t for k, t in args.items() if isinstance(t, dict) and "shape" in t}
    types = {v["dtype"] for k, v in tensors.items() if k not in data["writes"]}
    if not types:
        types = {v["dtype"] for v in tensors.values()}
    for key, name in [("torch.bfloat16", "bf16"), ("torch.float16", "fp16"), ("torch.float32", "fp32")]:
        if key in types:
            return name, tensors
    return "other", tensors


def generate(check=False):
    def put(path, content):
        if not isinstance(content, str):
            content = json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False)
        content = content.rstrip() + "\n"
        if check:
            if path.read_bytes() != content.encode():
                raise ValueError(f"Stale operator metadata: {path.relative_to(ROOT)}")
        else:
            path.write_bytes(content.encode())

    with (ROOT / "data/inventory.csv").open(encoding="utf8") as f:
        sources = {int(r["id"]): r for r in csv.DictReader(f)}
    metadata = load(ROOT / "data/manifest.json")
    measurements = {c["case"]: c for c in metadata["cases"]}
    entries = build()
    if len({e["path"].casefold() for e in entries}) != len(entries):
        raise ValueError("Conflicting operator names")
    put(ROOT / "catalog.json", dict(schema_version=1, operators=entries))
    tables = {repo: [] for repo in SLUGS}
    for entry in entries:
        name, symbol, repo = entry["id"], entry["kernel_symbol"], entry["repo"]
        loc = ROOT / entry["path"]
        src = sources[entry["definition_id"]]
        original = loc / "upstream/kernel.py"
        node = function(original, symbol)
        rev = metadata["source_revisions"][repo]
        source = dict(repository="TritonAscendTest/" + repo, revision=rev, path=src["path"],
                      line=int(src["line"]), symbol=symbol, snapshot="upstream/kernel.py",
                      sha256=sha(original), repository_license=LICENSES[repo])
        op = dict(**entry, source=source, case_count=int(bool(entry["runner"])))
        description = [
            f"# {name} · {symbol}", "",
            f"定义 {entry['definition_id']} · {repo} · {entry['type'].upper()}",
            "", f"[原始函数](upstream/kernel.py) · [来源与元数据](operator.json) · [仓库许可](../LICENSE)",
            "", f"版本 `{rev}`，源文件 `{src['path']}` 第 {src['line']} 行。", ""]
        cases = []
        metric = "仅归档"
        if not entry["runner"]:
            op["reason"] = "No reviewed F1 and manual TTIR pair in this snapshot."
            description.append("本批只收录原始函数。没有登记通过范围复核的配对规格，运行入口返回 " +
                               "`not_executable`。未据此判定性能。")
        else:
            code = loc / "kernels.py"
            frozen = function(code, symbol)
            same = ast.dump(frozen) == ast.dump(node)
            frozen.decorator_list, node.decorator_list = [], []
            if ast.dump(frozen) != ast.dump(node):
                raise ValueError(f"{name}: executable function changed")
            pair = measurements[name]
            spec = load(loc / "spec.json")
            dtype, tensors = suite(spec)
            op.update(baseline_id="baseline", required_input_file=None,
                      execution=dict(kernel="kernels.py", kernel_sha256=sha(code),
                                     preserve_decorators=same, fixed_launch=True, precision_suite=dtype),
                      correctness=dict(mode="generated_inputs", runner="opbench/runtime.py",
                                       checked_before_profiling=True),
                      historical_result="results/20261224/summary.json")
            cases.append(dict(id=name, suite=dtype, spec="spec.json", seed=spec["seed"],
                              tensors=tensors, outputs=spec["writes"], options=spec["options"],
                              baseline=dict(grid=pair["grid"], ttir="f1.ttir"),
                              manual=dict(grid=pair["merged_grid"], ttir="merged.ttir")))
            if "mapping" in pair:
                cases[-1]["manual"]["mapping"] = pair["mapping"]
            result = dict(case=name, source="historical", device=metadata["device"], unit="us",
                          timing_file="timings.json", batches=10, samples_per_batch=16,
                          speedup=pair["speedup"], passed_pairs=pair["passed_pairs"],
                          threshold={"CV": 2, "VV": 1.5}[src["kind"]], review=pair["review"],
                          mode_change=pair["mode_change"])
            put(loc / op["historical_result"], result)
            metric = f"{pair['speedup']:.3f}×"
            description.extend(["[固定配置的 Triton 函数](kernels.py) · [输入与分块](spec.json) · "
                                "[F1 TTIR](f1.ttir) · [手改 TTIR](merged.ttir)", "",
                                f"逻辑网格 {pair['grid']} → {pair['merged_grid']}。{pair['review']}", "",
                                f"[历史配对中位数](results/20261224/summary.json) **{metric}**，"
                                f"{pair['passed_pairs']}/10 组过线。[设备计时](results/20261224/timings.json)", ""])
            if retained(entry):
                description.extend(["[合并版 Triton Python](merged_kernel.py) · "
                                    "[反抽与验证说明](../../../docs/RECONSTRUCTED.md)。上面的计时来自手改 TTIR。", ""])
            if entry["validation"] != "HISTORICAL_ONLY":
                description.extend([f"[新入口验证](../../../docs/VALIDATION.md) · {entry['validation']}", ""])
            if entry["validation"] in ("PAIRED_MIXED", "PAIRED_BELOW_THRESHOLD"):
                description.extend(["有有效的设备复测低于门槛。可单独复现，未计入 retained。", ""])
                metric += "（复测未全部过线）"
            if entry["validation"] == "UNDER_REVIEW":
                reason = load(ROOT / "docs/under-review.json")[name]
                description.extend([f"暂不计入 retained。{reason}", ""])
                metric += "（复核中）"
            if not same:
                description.extend(["外层装饰器按固定分块实验调整。函数参数和函数体保留原样。", ""])
            if pair["mode_change"]:
                description.extend([f"编译器自动切换模式 {pair['mode_change']}。", ""])
            description.extend(["在仓库根目录查看本例的执行计划。", "",
                                "~~~bash", f"python tools/run.py plan --operator {name}", "~~~"])
        put(loc / "README.md", "\n".join(description))
        put(loc / "operator.json", op)
        put(loc / "cases.json", {"external_input_required": False if cases else None, "cases": cases})
        tables[repo].append(f"| {name} | [{symbol}]({entry['name']}/) | {entry['type'].upper()} | {metric} |")
    for repo, slug in SLUGS.items():
        count = sum(e["repo"] == repo and bool(e["runner"]) for e in entries)
        directory = ROOT / "operators" / slug
        put(directory / "README.md", "\n".join([
            f"# {repo}", "", f"{len(tables[repo])} 个定义，其中 {count} 项可执行。[来源许可](LICENSE)", "",
            f"在根目录执行 " + "`python tools/run.py plan --operator {slug}` 查看规格。", "",
            "| ID | 原始内核 | 类别 | 历史中位数 |", "|---|---|---|---:|", *tables[repo]]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    generate(parser.parse_args().check)
