"""Build the portable snapshot from the original four-repo archive (no network)."""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
from functools import lru_cache
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from opbench.catalog import build, catalog


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check(condition, label):
    if not condition:
        raise ValueError(label)


def clean_ir(path, target, expected):
    raw = path.read_bytes()
    check(digest(raw) == expected, path.name)
    text = raw.decode("utf-8").replace("\r\n", "\n")
    redacted = re.sub(r'loc\("([^"]+)":(\d+):(\d+)\)',
                      lambda m: 'loc("{}":{}:{})'.format(Path(m[1]).name, m[2], m[3]), text)
    check(not re.search(r'(/home/|/tmp/|/usr/|[a-zA-Z]:[\\/]|://|@gitcode)', redacted), target)
    data = redacted.encode()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return {"sha256": digest(data), "original_sha256": expected}


@lru_cache(None)
def profile(folder):
    report = read(folder / "report.json")
    path = folder / "kernel_details.csv"
    check(report["complete"] and report["quiet"], "Invalid profiling run")
    check(digest(path.read_bytes()) == report["csv"], "Profiler checksum")
    check(digest((folder / "device.py").read_bytes()) == report["script"], "Runner checksum")
    samples = {}
    data = (item for item in rows(path) if item["Name"] not in report.get("reset_kinds", []))
    for (tag, arm, batch), row in zip(report["order"], data, strict=True):
        symbol = report["cases"][tag]["symbol"]
        check(row["Name"] in (symbol, symbol[-49:]), "Unexpected profiler entry")
        check(row["Device_id"] == str(report["card"]), "Unexpected device")
        if (tag, symbol) in {
            ("lk031_0", "embedding_backward_kernel"),
            ("vl006_56_4096_8", "token_bin_counts_and_mask_kernel"),
        }:
            expected = math.prod(report["cases"][tag]["compiled"][arm]["grid"])
            check(int(row["Block Num"]) == expected, "Scatter grid changed")
        samples.setdefault((tag, arm, batch), []).append(float(row["Duration(us)"]))
    return report, samples


def inputs(folder, tag, entry):
    if tag == "V53-02":
        cfg = entry["config"]
        args = {k: {"shape": s, "dtype": "torch." + t, "stride": st}
                for k, (s, t, st) in cfg["shapes"].items()}
        args.update(cfg["params"])
        order = ["output_ptr", "logits_ptr", "logits_stride", "topk_ids_ptr", "topk",
                 "vocab_size", "BLOCK_SIZE", "PADDED_TOPK"]
        cfg = {"args": args, "order": order, "opt": cfg["options"], "writes": ["output_ptr"]}
    else:
        cfg = read(folder / (tag + ".json"))
    if tag == "V04-04":
        cfg["args"].update(
            input_ptr={"shape": [8192, 512, 1], "dtype": "torch.bfloat16", "stride": [512, 1, 1]},
            output_ptr={"shape": [8192, 1], "dtype": "torch.bfloat16", "stride": [1, 1]})
        cfg["writes"] = ["output_ptr"]
    options = {k: v for k, v in cfg["opt"].items() if k in
               ("num_warps", "num_stages", "multibuffer", "num_ctas")}
    args = {k: cfg["args"][k] for k in cfg["order"]}
    if not cfg.get("writes"):
        cfg["writes"] = list(entry["outputs"])
    resets = {"gc054": ["doo"], "fl056": ["o"], "fl088": ["o"], "fl091": ["dv", "dg"]}
    if tag in resets:
        # These in-place kernels record the reset in the batch configuration.
        restore = read(folder / "config.json")["restore"][tag]
        check(restore == entry["restore"] == resets[tag] and set(restore) <= set(cfg["writes"]), tag)
        cfg["restore"] = restore
    check(set(cfg["writes"]).issubset(args), tag)
    return {"order": cfg["order"], "args": args, "options": options,
            **{k: cfg[k] for k in ["index_values", "aliases", "writes", "restore"] if cfg.get(k)}}


def run(archive, dest):
    review = archive / "native18"
    approved = read(review / "reviewed.json")
    selected = rows(review / "retained.csv")
    inventory = rows(archive / "scope_474.csv")
    types = {int(r["id"]): r for r in rows(archive / "merge_only/target_474.csv")}
    check(len(inventory) == 474 and len(selected) == 104 and not rows(review / "pending.csv"), "Wrong snapshot")
    for batch in ("native19", "native20"):
        additions = archive / batch
        extra = read(additions / "reviewed.json")
        for key in approved.keys() & extra.keys():
            old, new = approved[key], extra[key]
            check(new.get("supersedes") == old["hashes"] and old["name"] == new["name"],
                  "Unapproved replacement " + key)
            previous, = (r for r in selected if r["定义ID"] == key)
            current, = (r for r in rows(additions / "retained.csv") if r["定义ID"] == key)
            def baseline(row):
                path = archive / row["原始TTIR"]
                case = profile(path.parent)[0]["cases"][path.name[:-8]]
                # Repackaging the same function changes source paths and line numbers.
                ir = re.sub(rb'loc\("[^"]+":\d+:\d+\)', b'loc(unknown)', path.read_bytes())
                return ir, case["grid"], case["compiled"]["f1"]["binary"]
            check(baseline(previous) == baseline(current), "Replacement changes F1 " + key)
            selected.remove(previous)
        approved.update(extra)
        selected.extend(rows(additions / "retained.csv"))
    check(set(approved) == {r["定义ID"] for r in selected}, "Review mismatch")
    source_revs = {r["repo"]: r["revision"] for r in inventory}
    names = {int(z["定义ID"]): z["编号"] for z in selected}
    check(len(names) == len(selected), "Duplicate definition")
    (dest / "data").mkdir(exist_ok=True, parents=True)
    with (dest / "data/inventory.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["id", "repo", "path", "line", "kernel", "kind", "case"])
        for i, source in enumerate(inventory, 1):
            check(all(source[k] == types[i][k] for k in ["repo", "kernel", "path"]), i)
            writer.writerow([i, source["repo"], source["path"], source["line"], source["kernel"],
                             types[i]["kind"], names.get(i, "")])
    records = []
    paths = {names[e["definition_id"]]: e["path"] for e in catalog() if e["definition_id"] in names}
    save(dest / "docs/device-validation.json", read(ROOT / "docs/device-validation.json"))
    for row in sorted(selected, key=lambda z: int(z["定义ID"])):
        name, i = row["编号"], int(row["定义ID"])
        check(re.fullmatch(r"[a-zA-Z0-9_.-]+", name) and not name.startswith("."), name)
        src = inventory[i - 1]
        check((row["仓库"], row["内核"]) == (src["repo"], src["kernel"]), name)
        base, merged = (archive / row[key] for key in ("原始TTIR", "合并TTIR"))
        tag, arm = base.name[:-8], merged.stem.rsplit(".", 1)[1]
        folder, case = base.parent, dest / paths[name]
        history = case / "results/20261224"
        lock = approved[str(i)]
        check(lock["review"] == "keep" and lock["name"] == name, name)
        check(digest((folder / "report.json").read_bytes()) == lock["hashes"][2], name)
        report, samples = profile(folder)
        entry = report["cases"][tag]
        check(entry["symbol"] == src["kernel"] and arm in entry["arms"] and arm not in entry["failures"], name)
        check(entry.get("outputs") or entry.get("checks") or entry.get("validation"), name)
        compiled = entry["compiled"]
        pair = {"f1": "f1", "merged": arm}
        if "noop" in entry["arms"]:
            pair["noop"] = "noop"
        times = {}
        for key, action in pair.items():
            series = [samples[tag, action, j] for j in range(10)]
            check(all(len(s) == 16 for s in series), name)
            check(list(map(median, series)) == entry["times"][action], name)
            check(compiled[action]["mask"] == 262647, name)
            times[key] = series
        rec = dict(case=name, id=i, repo=src["repo"], kernel=src["kernel"], kind=row["类型"],
                   grid=compiled["f1"]["grid"], merged_grid=compiled[arm]["grid"],
                   review=lock["reason"], mode_change=row["编译器自动切换模式"] or None)
        if "mapping" in lock:
            rec["mapping"] = lock["mapping"]
        for j, (key, path) in enumerate([("f1", base), ("merged", merged)]):
            check(compiled[pair[key]]["input"] == lock["hashes"][j], name)
            rec[key] = clean_ir(path, case / (key + ".ttir"), lock["hashes"][j])
            rec[key]["binary_sha256"] = compiled[pair[key]]["binary"]
        rec["recompiled_binary_sha256"] = compiled["noop"]["binary"] if "noop" in pair else entry["replay_f1"]
        spec = inputs(folder, tag, entry)
        spec["seed"] = report.get("seed")
        if spec["seed"] is None and (folder / "manifest.json").is_file():
            spec["seed"] = read(folder / "manifest.json").get("seed")
        save(case / "spec.json", spec)
        save(history / "timings.json", times)
        for key, directory in [("spec", case), ("timings", history)]:
            rec[key + "_sha256"] = digest((directory / (key + ".json")).read_bytes())
        rec["speedup"] = float(row["配对中位数"])
        rec["passed_pairs"] = int(row["过线组数"])
        records.append(rec)
    env = read(archive.parent / "dec22_ttir/isolated.json")
    # Export only the launch metadata relevant to the two independent F1 checks.
    check_path = review / "f1_check"
    pinned = rows(check_path / "f1_comparison.csv")
    stock = read(check_path / pinned[0]["设备复核"] / "report.json")
    check(stock["complete"] and stock["lib"] == env["base_native_sha256"], "F1 audit compiler")
    by_name = {r["case"]: r for r in records}
    audit = {}
    for ref in pinned:
        name = ref["编号"]
        evidence = stock["cases"][name]
        check(evidence["executed"] and all(evidence["matches"].values()), name)
        check(evidence["binary"] == by_name[name]["f1"]["binary_sha256"], name)
        audit[name] = dict(caller=ref["原仓入口"], line=int(ref["源码行"]),
                           grid=evidence["grid"], binary_sha256=evidence["binary"],
                           launch=ref["原仓运行"], matches=evidence["matches"])
    save(dest / "data/f1-audit.json", dict(compiler_commit=env["head"], library_sha256=stock["lib"],
         device=stock["arch"], cores=stock["cores"], cases=audit))
    save(dest / "data/manifest.json", dict(schema=1, date="2026-12-24", device="Ascend950PR_9579",
         compiler_commit=env["head"], measurement_library_sha256=env["native_sha256"],
         rule_mask=262647, source_revisions=source_revs, cases=records))
    save(dest / "catalog.json", {"schema_version": 1, "operators": build(dest)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Local gitcode_four folder")
    parser.add_argument("--dest", type=Path, default=ROOT)
    opts = parser.parse_args()
    run(opts.archive, opts.dest)
