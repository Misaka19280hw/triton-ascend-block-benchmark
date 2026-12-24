"""Unified operator list, plan, correctness and profiling commands."""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

from opbench.catalog import ROOT, load, retained, select


def emit(obj):
    print(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False))


def write(path, obj):
    path.write_bytes((json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())


def plan(entries, suite, variants, case_ids):
    if case_ids and len(entries) != 1:
        raise ValueError("--case-id requires a single operator")
    plans = []
    for entry in entries:
        loc = ROOT / entry["path"]
        if variants == "reconstructed" and not retained(entry):
            raise ValueError(f"{entry['id']}: reconstructed requires a retained operator")
        configs = load(loc / "cases.json")["cases"]
        if not configs:
            if case_ids:
                raise ValueError(f"No executable specification for {entry['id']}")
            plans.append(dict(id=entry["id"], path=entry["path"], status="not_executable",
                              reason="Source archive only. No reviewed TTIR pair in this snapshot."))
            continue
        for spec in configs:
            if case_ids and spec["id"] not in case_ids:
                raise ValueError(f"Unknown case for {entry['id']}: {case_ids}")
            if suite not in ("smoke", "all", spec["suite"]):
                continue
            arms = {"baseline": spec["baseline"]}
            if variants == "reconstructed":
                arms = {
                    "baseline": {"grid": spec["baseline"]["grid"], "source": "kernels.py"},
                    "noop": spec["baseline"],
                    "reconstructed": {"grid": spec["manual"]["grid"], "source": "merged_kernel.py"},
                }
            elif variants != "baseline":
                arms["manual"] = spec["manual"]
            plans.append(dict(id=entry["id"], kernel=entry["kernel_symbol"], type=entry["type"],
                              path=entry["path"], status="ready", case_id=spec["id"],
                              suite=spec["suite"], tensors=spec["tensors"], arguments="spec.json",
                              requested=variants, variants=arms))
            if variants == "reconstructed":
                plans[-1]["correctness_only"] = True
    if not plans:
        raise ValueError("No matching cases for this suite")
    return plans


def result_table(out, results, *, reconstructed=False):
    write(out / "summary.json", results)
    if reconstructed:
        return
    with (out / "performance.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "status", "f1_us", "merged_us", "speedup", "threshold", "passed_pairs"])
        for name, result in results.items():
            times = result.get("times_us", {})
            merged = next((v for k, v in times.items() if k not in ("f1", "noop")), None)
            writer.writerow([name, result["status"], median(times["f1"]) if times else "",
                             median(merged) if merged else "", result.get("speedup", ""),
                             result.get("threshold", ""),
                             sum(p >= result["threshold"] for p in result["pairs"]) if "pairs" in result else ""])


def run(entries, plans, args):
    from opbench.runtime import prepare
    from replay.run import run as launch

    settings = load(args.environment) if args.environment else {}
    if not isinstance(settings, dict) or set(settings) - {"python", "pythonpath", "physical_card"}:
        raise ValueError("Expected a local environment JSON with python, pythonpath and/or physical_card")
    python = settings.get("python") or sys.executable
    card = args.physical_card if args.physical_card is not None else settings.get("physical_card")
    reconstructed = args.variants == "reconstructed"
    options = {"baseline_only": args.variants == "baseline",
               "correctness_only": args.correctness_only or reconstructed}
    ready = {p["id"] for p in plans if p["status"] == "ready"}
    if ready and (type(card) is not int or card < 0):
        raise ValueError("Specify --physical-card or set physical_card in a local environment file")
    if ready and not Path(python).is_file():
        raise ValueError("Python executable does not exist")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    write(out / "plan.json", plans)
    results = {p["id"]: p for p in plans if p["status"] == "not_executable"}
    result_table(out, results, reconstructed=reconstructed)
    if not ready:
        emit(results)
        return 2
    env = {"PYTHONNOUSERSITE": "1", "PYTHONPATH": settings.get("pythonpath") or os.getenv("PYTHONPATH", "")}
    selected = [e for e in entries if e["id"] in ready]
    with tempfile.TemporaryDirectory(dir=out, prefix=".runtime-") as temp:
        bundle = Path(temp)
        specs = prepare(ROOT, selected, bundle, reconstructed=reconstructed, **options)
        for entry in selected:
            name = entry["id"]
            try:
                result = launch(name, specs[name], card, out, bundle=bundle, python=python, extra_env=env, **options)
                result["status"] = ("correct" if options["correctness_only"] else "baseline" if options["baseline_only"]
                                    else "passed" if result["passed"] else "below_threshold")
            except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
                result = dict(status="invalid", error=str(exc))
            if reconstructed:
                result.update(variant="reconstructed", correctness_only=True)
            results[name] = result
            (out / name).mkdir(exist_ok=True)
            write(out / name / "result.json", result)
            result_table(out, results, reconstructed=reconstructed)
            if reconstructed:
                print(name, "reconstructed", result["status"], "(correctness only)", flush=True)
            else:
                print(name, result["status"], result.get("speedup", ""), flush=True)
    if any(row["status"] == "invalid" for row in results.values()):
        return 2
    return int(any(row["status"] == "below_threshold" for row in results.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list").add_argument("--operator", default="all")
    for mode in ("plan", "run"):
        command = sub.add_parser(mode)
        command.add_argument("--operator", required=True)
        command.add_argument("--suite", choices=["smoke", "fp32", "bf16", "fp16", "other", "all"], default="all")
        command.add_argument("--variants", choices=["baseline", "manual", "all", "reconstructed"], default="all",
                             help="reconstructed checks F1, noop and merged_kernel.py on retained operators only. "
                                  "It never measures performance.")
        command.add_argument("--case-id", action="append", default=[])
        if mode == "run":
            command.add_argument("--physical-card", type=int)
            command.add_argument("--environment", type=Path)
            command.add_argument("--correctness-only", action="store_true")
            command.add_argument("--timing", choices=["profiler"], default="profiler")
            command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        entries = select(args.operator)
        if args.command == "list":
            emit(entries)
            return 0
        plans = plan(entries, args.suite, args.variants, args.case_id)
        if args.command == "plan":
            emit(plans)
            return 0
        return run(entries, plans, args)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
