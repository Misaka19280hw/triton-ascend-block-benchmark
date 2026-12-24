"""Verify or browse the four-repository TTIR benchmark, using only the standard library."""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median
from opbench.catalog import build, catalog, case_path, retained

ROOT = Path(__file__).resolve().parent
LIMIT = {"CV": 2.0, "VV": 1.5}


def require(condition, context):
    if not condition:
        raise ValueError(context)


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def batch_medians(groups):
    require(len(groups) == 10, "Expected 10 paired batches")
    for group in groups:
        require(len(group) == 16, "Expected 16 device durations per batch")
        require(all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in group),
                "Invalid device duration")
    return [median(group) for group in groups]


def score(groups, kind, same_binary):
    require(set(groups) in ({"f1", "merged"}, {"f1", "merged", "noop"}), "Invalid arms")
    times = {k: batch_medians(v) for k, v in groups.items()}
    ratios = [x / y for x, y in zip(times["f1"], times["merged"])]
    speed = median(ratios)
    control = None
    if "noop" in times:
        control = median(x / y for x, y in zip(times["noop"], times["merged"]))
    require(same_binary or control is not None, "Missing control for changed binary")
    threshold = LIMIT[kind]
    return dict(f1_us=median(times["f1"]), merged_us=median(times["merged"]),
                speedup=speed, control_speedup=control, threshold=threshold,
                passed_pairs=sum(x >= threshold for x in ratios),
                passed=speed >= threshold and (same_binary or control >= threshold))


def verify_grid(rec):
    a, b = rec["grid"], rec["merged_grid"]
    name = rec["case"]
    require(len(a) == len(b) == 3 and all(type(x) is int and x > 0 for x in a + b)
            and math.prod(a) > math.prod(b), f"{name}: invalid grid")
    if "mapping" not in rec:
        require(all(x % y == 0 for x, y in zip(a, b)), f"{name}: missing partial group map")
        return
    layout = rec["mapping"]
    if "masked_tail" in layout:
        require(set(layout) == {"axis", "width", "elements", "block_size", "masked_tail"}
                and all(type(v) is int for v in layout.values()), f"{name}: malformed partial group")
        axis, width, elements, tile, tail = (layout[k] for k in
                                            ("axis", "width", "elements", "block_size", "masked_tail"))
        require(0 <= axis < 3 and width > 1 and tile > 0 and elements > 0
                and 0 < tail < tile * width, f"{name}: invalid masked tail")
        require(a[axis] == (elements + tile - 1) // tile and b[axis] * width * tile == elements + tail
                and all(a[i] == b[i] for i in range(3) if i != axis), f"{name}: partial grid mismatch")
        return
    # A prefix of unmerged PIDs aligns the remaining groups with causal boundaries.
    axis, single, width = layout["axis"], layout["single_prefix"], layout["width"]
    require(all(type(i) is int for i in (axis, single, width)) and 0 <= axis < 3
            and width > 1 and 0 < single < b[axis], f"{name}: invalid grouped axis")
    restored = b.copy()
    restored[axis] = single + (b[axis] - single) * width
    require(restored == a, f"{name}: incomplete logical PID coverage")


def verify(root=ROOT):
    manifest = read(root / "data/manifest.json")
    with (root / "data/inventory.csv").open(encoding="utf-8", newline="") as stream:
        inv = list(csv.DictReader(stream))
    records = manifest["cases"]
    require(len(inv) == 474 and len(records) == 199 and manifest["schema"] == 1, "Snapshot size or schema")
    require([int(x["id"]) for x in inv] == list(range(1, 475)), "Invalid inventory IDs")
    require(len({c["case"].casefold() for c in records}) == len(records), "Duplicate case")
    eligible = {int(x["id"]): x for x in inv if x["case"]}
    require(len(records) == len(eligible) and {c["id"] for c in records} == set(eligible),
            "Inventory membership mismatch")
    entries = catalog(root)
    require(entries == build(root), "Catalog does not match pinned inventory")
    paths = {e["id"]: root / e["path"] for e in entries if e["runner"]}
    runnable = {e["id"]: e for e in entries if e["runner"]}
    require(set(paths) == {r["case"] for r in records}, "Unexpected case directories")
    results = []
    for rec in records:
        name = rec["case"]
        require(re.fullmatch(r"[\w-]+", name), "Invalid case name")
        loc = paths[name]
        history = loc / "results/20261224"
        source = eligible[rec["id"]]
        require(all(source[k] == rec[k] for k in ["repo", "kernel", "case", "kind"]), name)
        a, b = rec["grid"], rec["merged_grid"]
        verify_grid(rec)
        for arm in ["f1", "merged"]:
            path = loc / (arm + ".ttir")
            require(fingerprint(path) == rec[arm]["sha256"], f"{name}: modified {arm} TTIR")
            require("tt.func public @" + rec["kernel"] + "(" in path.read_text("utf-8"),
                    f"{name}: wrong kernel")
        for key, folder in [("spec", loc), ("timings", history)]:
            require(fingerprint(folder / (key + ".json")) == rec[key + "_sha256"],
                    f"{name}: modified {key}")
        spec = read(loc / "spec.json")
        require(spec["order"] == list(spec["args"]), f"{name}: invalid argument order")
        same = rec["f1"]["binary_sha256"] == rec["recompiled_binary_sha256"]
        stats = score(read(history / "timings.json"), rec["kind"], same)
        require(stats["speedup"] == rec["speedup"] and stats["passed_pairs"] == rec["passed_pairs"]
                and stats["passed"], f"{name}: paired result mismatch")
        results.append(dict(id=rec["id"], case=name, repo=rec["repo"], kind=rec["kind"],
                            kernel=rec["kernel"], grid="x".join(map(str, a)),
                            merged_grid="x".join(map(str, b)), **stats, same_binary=same,
                            mode_change=rec["mode_change"], review=rec["review"],
                            validation=runnable[name]["validation"], retained=retained(runnable[name])))
    audit = read(root / "data/f1-audit.json")
    require(audit["compiler_commit"] == manifest["compiler_commit"] and
            audit["device"] == manifest["device"], "Unexpected F1 audit environment")
    by_name = {r["case"]: r for r in records}
    for trial in read(root / "docs/device-validation.json"):
        name = trial["case"]
        require(name in by_name, "Unknown validation case")
        if trial["status"] in ("passed", "below_threshold"):
            require(trial["mode"] == "paired" and trial["complete"] and trial["quiet"],
                    f"{name}: unusable paired replay")
            _, verdict = compare_replay(trial["result"], LIMIT[by_name[name]["kind"]])
            expected = "PASS" if trial["status"] == "passed" else "BELOW"
            require(verdict == expected, f"{name}: replay verdict mismatch")
    require(set(audit["cases"]) == {"L09-05", "K13-02", "K33-04", "V04-04", "V53-02"},
            "Missing independent F1 checks")
    for name, stock in audit["cases"].items():
        rec = by_name[name]
        require(stock["binary_sha256"] == rec["f1"]["binary_sha256"] and
                all(stock["matches"].values()) and (stock["grid"] + [1, 1])[:3] == rec["grid"],
                f"{name}: F1 mismatch")
    return inv, results


def compare_replay(fresh, threshold):
    if "error" in fresh:
        return None, "INVALID"
    times = fresh["times_us"]
    other = set(times) - {"f1", "noop"}
    require(len(other) == 1 and all(len(v) == 10 for v in times.values()), "Invalid replay arms")
    require(all(math.isfinite(v) and v > 0 for batch in times.values() for v in batch),
            "Invalid replay timing")
    merged = times[other.pop()]
    pairs = [x / y for x, y in zip(times["f1"], merged)]
    speed = median(pairs)
    require(fresh["pairs"] == pairs and speed == fresh["speedup"] and fresh["threshold"] == threshold,
            "Replay mismatch")
    passed = speed >= threshold
    if "noop" in times:
        control = median(x / y for x, y in zip(times["noop"], merged))
        require(control == fresh["replay_speedup"], "Control mismatch")
        if not fresh.get("same_binary", False):
            passed = passed and control >= threshold
    require(fresh["passed"] == passed, "Replay verdict mismatch")
    return speed, "PASS" if passed else "BELOW"


def export(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=["verify", "list", "show", "compare"], default="verify")
    parser.add_argument("value", nargs="?", help="Case name for show or path to replay summary.json for compare")
    parser.add_argument("--repo", help="Repository name or fragment")
    parser.add_argument("--kind", choices=LIMIT)
    parser.add_argument("--csv", type=Path, help="Export selected rows")
    args = parser.parse_args()
    if bool(args.value) != (args.command in ("show", "compare")):
        parser.error("Supply a value only for show and compare")
    inventory, results = verify()
    table = [r for r in results if (not args.repo or args.repo.lower() in r["repo"].lower())
             and (not args.kind or r["kind"] == args.kind)]
    if not table:
        parser.error("No matching cases")
    if args.command == "verify":
        print(f"Verified {len(results)} pairs / {len(inventory)} definitions, {len(results)*10} paired batches")
        print(f"Retained {sum(r['retained'] for r in results)} after checking paired replays")
        for repo, count in Counter(r["repo"] for r in inventory).items():
            sub = [r for r in table if r["repo"] == repo]
            if sub:
                kept = Counter(r["kind"] for r in sub if r["retained"])
                print(f"{repo:25} executable {len(sub):3}/{count:<3}  "
                      f"retained CV {kept['CV']:2}  VV {kept['VV']:2}")
    elif args.command == "show":
        table = [r for r in table if r["case"] == args.value or str(r["id"]) == args.value]
        if len(table) != 1:
            parser.error("Unknown or ambiguous case")
        print(json.dumps({**table[0], "inputs": read(case_path(table[0]["case"]) / "spec.json")},
                         ensure_ascii=False, indent=2))
    elif args.command == "list":
        for r in table:
            print(f"{r['case']:23} {r['kind']}  {r['speedup']:7.3f}x  {r['passed_pairs']:2}/10  "
                  f"{r['validation']:23} {r['kernel']}")
    else:
        rerun = read(Path(args.value))
        archived = {e["id"] for e in catalog() if not e["runner"]}
        rerun = {name: row for name, row in rerun.items()
                 if not (name in archived and row.get("status") == "not_executable")}
        if any(row.get("baseline_only") or row.get("correctness_only") for row in rerun.values()):
            parser.error("Comparison requires paired measurements, not a baseline or correctness-only run")
        require(rerun and not set(rerun).difference(r["case"] for r in results), "Unknown replay cases")
        table = [r for r in table if r["case"] in rerun]
        require(table, "No matching replay results")
        for r in table:
            fresh = rerun[r["case"]]
            speed, verdict = compare_replay(fresh, r["threshold"])
            r.update(new_speedup=speed, verdict=verdict)
            value = f"{speed:.4f}x" if speed is not None else "n/a"
            print(r["case"], f"archive {r['speedup']:.4f}x", "new", value, verdict)
    if args.csv:
        export(table, args.csv)
    if args.command == "compare":
        return 2 if any(r["verdict"] == "INVALID" for r in table) else int(any(r["verdict"] == "BELOW" for r in table))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
