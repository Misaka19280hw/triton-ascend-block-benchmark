"""Run one or more approved pairs inside a private A5 replay bundle."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile

HOME = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def summarize(root, spec, *, baseline_only=False, correctness_only=False):
    out = root / "trace"
    report = json.loads((out / "report.json").read_bytes())
    tag, arm = spec["tag"], spec["arm"]
    reconstructed = arm == "reconstructed"
    if reconstructed:
        require(not baseline_only and spec.get("correctness_only") and report.get("mode") == arm,
                "Expected a reconstructed correctness run")
        correctness_only = True
        failure = report.get("error") or report.get("cases", {}).get(tag, {}).get("error")
        require(not failure, failure)
    require(report["complete"] and report["quiet"], "Incomplete or busy measurement")
    require(not any(report.get("bundle_calls", {}).values()), "Automatic merge attempted")
    require(report["script"] == sha(root / "device.py"), "Device script changed")
    case = report["cases"][tag]
    arms = set(case["arms"])
    require(arms == {"f1"} if baseline_only else arms in ({"f1", arm}, {"f1", "noop", arm}),
            "Unexpected execution variants")
    require(not case.get("failures") and not case.get("error"), "Device checks failed")
    require(bool(case.get("outputs") or case.get("checks") or case.get("validation")),
            "No correctness record")
    for key, grid in [("f1", spec["grid"])] + ([] if baseline_only else [(arm, spec["merged_grid"])]):
        obj = case["compiled"][key]
        require(obj["grid"] == grid and obj["mask"] == 262647, "Unexpected grid or mask")
    if reconstructed:
        require(arms == {"f1", "noop", arm} and len(case["arms"]) == 3, "Missing reconstructed control")
        require(not report.get("baseline_only") and not case.get("times") and not report.get("csv"),
                "Unexpected reconstructed measurement")
        noop = case["compiled"]["noop"]
        require(noop["grid"] == spec["grid"] and noop["mask"] == 262647, "Bad noop control")
        obj = case["compiled"][arm]
        source = spec["files"]["merged_kernel.py"]
        require(obj["source_sha256"] == source == sha(root / "merged_kernel.py"), "Generated source changed")
        require(obj["input"] == obj["ttir"] == sha(root / (tag + ".reconstructed.ttir")),
                "Generated TTIR changed")
    elif not baseline_only:
        require(case["compiled"][arm]["input"] == spec["merged_sha256"], "Merged IR changed")
    if correctness_only:
        require(report.get("correctness_only") and not report.get("order"), "Unexpected timing")
        if reconstructed:
            return dict(correct=True, correctness_only=True, variant=arm, arms=case["arms"],
                        source_sha256=source, generated_ttir_sha256=obj["ttir"])
        return {"correct": True, "correctness_only": True}
    require(report["csv"] == sha(out / "kernel_details.csv"), "Profiler file changed")
    with (out / "kernel_details.csv").open(encoding="utf-8-sig", newline="") as f:
        data = [row for row in csv.DictReader(f)
                if row["Name"] not in report.get("reset_kinds", [])]
    groups = {key: [[] for _ in range(10)] for key in arms}
    for (name, key, i), row in zip(report["order"], data, strict=True):
        require(name == tag and 0 <= i < 10 and row["Device_id"] == str(report["card"]),
                "Trace attribution mismatch")
        require(row["Name"] in (case["symbol"], case["symbol"][-49:]), "Unexpected kernel")
        value = float(row["Duration(us)"])
        require(0 < value < math.inf, "Invalid duration")
        groups[key][i].append(value)
    require(all(len(g) == 16 for v in groups.values() for g in v), "Expected 10 x 16 per arm")
    times = {k: list(map(median, batches)) for k, batches in groups.items()}
    require(times == case["times"], "Raw durations disagree with report")
    if baseline_only:
        return dict(baseline_only=True, correct=True, times_us=times)
    def ratios(base):
        return [x / y for x, y in zip(times[base], times[arm])]
    speed = median(ratios("f1"))
    control = median(ratios("noop")) if "noop" in arms else None
    if control is None:
        require(case["compiled"]["f1"]["binary"] == case["replay_f1"], "F1 replay mismatch")
        same_binary = True
    else:
        same_binary = case["compiled"]["f1"]["binary"] == case["compiled"]["noop"]["binary"]
    cut = {"CV": 2.0, "VV": 1.5}[spec["kind"]]
    passed = speed >= cut and (same_binary or control >= cut)
    return dict(speedup=speed, replay_speedup=control, pairs=ratios("f1"), threshold=cut,
                passed=passed, same_binary=same_binary, times_us=times)


def run(name, spec, card, session, *, bundle=HOME, python=None, extra_env=None,
        baseline_only=False, correctness_only=False):
    reconstructed = spec["arm"] == "reconstructed"
    if reconstructed:
        require(not baseline_only and spec["correctness_only"] and "approved.merged" not in spec["files"],
                "Invalid reconstructed bundle")
        correctness_only = True
    root = session / name
    root.mkdir()
    for file, expected in spec["files"].items():
        require(Path(file).name == file, "Bad file name")
        src = bundle / "inputs" / name / file
        require(sha(src) == expected, f"Input changed: {name}/{file}")
        shutil.copyfile(src, root / file)
    temp = root / "tmp"
    temp.mkdir()
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=str(card), EXPERIMENT="reconstructed" if reconstructed else "replay",
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               TRITON_CACHE_DIR=str(root / "cache"), TMPDIR=str(temp),
               TORCH_DEVICE_BACKEND_AUTOLOAD="0", PYTHONOPTIMIZE="0")
    if extra_env:
        env.update(extra_env)
    cmd = [python or sys.executable, "-B", "-u", "device.py", "trace", str(spec["seed"]), spec["tag"]]
    with (root / "run.log").open("wb") as log:
        subprocess.run(cmd, env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
    return summarize(root, spec, baseline_only=baseline_only, correctness_only=correctness_only)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true")
    group.add_argument("--case", action="append", metavar="NAME")
    group.add_argument("--all", action="store_true")
    parser.add_argument("--card", type=int)
    parser.add_argument("--out", type=Path, default=HOME / "results")
    args = parser.parse_args()
    if not (HOME / "bundle.json").exists():
        parser.error("Use prepare.py to build a private bundle, then run its run.py")
    cases = json.loads((HOME / "bundle.json").read_bytes())
    if args.list:
        for name, spec in cases.items():
            print(name, spec["kind"], spec["kernel"])
        return
    if args.card is None or args.card < 0:
        parser.error("Supply the physical device ID via --card")
    names = list(cases) if args.all else list(dict.fromkeys(args.case))
    for name in names:
        if name not in cases or Path(name).name != name:
            parser.error(f"Unknown case {name}")
    args.out.mkdir(exist_ok=True, parents=True)
    session = Path(tempfile.mkdtemp(prefix="a5-", dir=args.out.resolve()))
    print(session, flush=True)
    results = {}
    for name in names:
        try:
            verdict = results[name] = run(name, cases[name], args.card, session)
            if verdict.get("variant") == "reconstructed":
                print(name, "reconstructed correct (correctness only)", flush=True)
            else:
                print(name, f"{verdict['speedup']:.4f}x", "PASS" if verdict["passed"] else "BELOW", flush=True)
        except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError) as exc:
            results[name] = {"error": str(exc)}
            print(name, "INVALID", exc, session / name / "run.log", flush=True)
        (session / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    if any("error" in r for r in results.values()):
        return 2
    return 0 if all(r.get("passed", r.get("correct")) for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
