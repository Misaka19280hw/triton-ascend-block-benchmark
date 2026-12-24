"""Check recorded compiler and device evidence and index the extracted kernels."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from opbench.catalog import select
from tools.extract_merged import generate


def read(path):
    return json.loads((ROOT / path).read_bytes())


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def grid(dims):
    return "×".join(map(str, dims))


def index():
    entries = select("retained")
    pairs = {r["case"]: r for r in read("data/manifest.json")["cases"]}
    compiled = read("docs/reconstructed-binaries.json")["cases"]
    device = read("docs/reconstructed-device.json")
    check(set(compiled) == {entry["id"] for entry in entries}, "mismatched compile evidence")
    check(device["correctness_only"] and device["mode"] == "reconstructed", "not a validation run")
    verified = set()
    for attempt in device["attempts"]:
        if attempt["status"] != "correct":
            continue
        name = attempt["case"]
        check(attempt["complete"] and attempt["quiet"] and not attempt["error"], name)
        check(attempt["source_sha256"] == compiled[name]["source_sha256"], name)
        check(set(attempt["binaries"]) == {"f1", "noop", "reconstructed"}, name)
        check(attempt["grids"]["reconstructed"] == pairs[name]["merged_grid"], name)
        check(attempt["grids"]["f1"] == attempt["grids"]["noop"] == pairs[name]["grid"], name)
        verified.add(name)
    lines = ["# 合并版 Triton 源码索引", "",
             f"共 {len(entries)} 个达标定义，全部通过编译。{len(verified)} 个有反抽版 A5 输出对照。",
             "二进制列显示两轮编译中与归档一致的次数。设备列只标记实际通过输出对照的定义。"
             "[验证方法](RECONSTRUCTED.md)", ""]
    last = None
    for entry in entries:
        name, path = entry["id"], entry["path"]
        record, proof = pairs[name], compiled[name]
        source = ROOT / path / "merged_kernel.py"
        check(source.read_bytes() == generate(source.parent, record).encode(), f"{name}: stale source")
        check(proof["path"] == path + "/merged_kernel.py", name)
        check(proof["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest(), name)
        check(proof["ttir_sha256"] == record["merged"]["sha256"], name)
        check(proof["archived_binary_sha256"] == record["merged"]["binary_sha256"], name)
        for prefix in ("initial_", ""):
            match = proof[prefix + "binary_sha256"] == proof["archived_binary_sha256"]
            check(match == proof[prefix + "identical"], name)
        same = int(proof["initial_identical"]) + int(proof["identical"])
        if entry["repo"] != last:
            if last is not None:
                lines.append("")
            last = entry["repo"]
            lines += [f"## {last}", "", "| ID | 合并版 Python | 原始版本 | 合并 TTIR | 网格变化 | 二进制 | A5 |",
                      "|---|---|---|---|---|---:|---|"]
        test = "通过" if name in verified else "—"
        lines.append(f"| {name} | [{entry['kernel_symbol']}](../{path}/merged_kernel.py) | "
                     f"[F1](../{path}/kernels.py) | [TTIR](../{path}/merged.ttir) | "
                     f"{grid(record['grid'])} → {grid(record['merged_grid'])} | {same}/2 | {test} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    dest = ROOT / "docs/reconstructed-index.md"
    text = index().encode("utf8")
    if args.check:
        check(dest.read_bytes() == text, "stale reconstruction index")
    else:
        dest.write_bytes(text)


if __name__ == "__main__":
    main()
