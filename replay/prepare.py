"""Build a local A5 replay bundle from the trusted four-repository archive."""
import argparse
import csv
import json
from pathlib import Path
import re
import shutil
import sys

from run import require, sha

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def read(path):
    return json.loads(path.read_bytes())


def adapt(source, arm, grid):
    """Keep historical input, correctness and profiling logic. Never generate variants."""
    source = source.replace('assert card in tuple("0123456")', "assert card.isdecimal()")
    source = source.replace('assert card in ("0","1","2","3")', "assert card.isdecimal()")
    # Reject any semantic drift of the freshly JIT-compiled F1 before launching a pair.
    check = """
    def body(ir):
        return [row.rstrip() for row in ir.splitlines() if not row.startswith('#loc')]
    assert body(raw)==body(Path('approved.f1').read_text()), 'F1 changed'
"""
    start = source.index("\n", source.index(".asm['ttir']", source.index("    raw=")))
    source = source[:start] + check + source[start:]
    candidate = f"({arm!r},Path('approved.merged').read_text(),{grid!r})"
    if "from edit import variants" in source:
        source = source.replace("from edit import variants", "")
        source = source.replace("Path(tag+'.original')", "Path('approved.f1')")
        source = source.replace("in variants(raw,r):",
                                f"in [('f1',raw,r['grid']),{candidate}]:")
    elif "Path(tag+'.prev')" in source:
        require(arm == 'merged', "Wrong arm")
        source = source.replace("Path(tag+'.prev')", "Path('approved.merged')")
    else:
        source = source.replace("from lift import lift", "")
        source = source.replace("from sg import variants, semantic", "from sg import semantic")
        source = source.replace("from mean_edit import variants", "")
        # Stop after native F1 and the original unmodified TTIR control.
        start = source.index("\n", source.index("    add('noop'"))
        end = source.index("    return jobs", start)
        # Some scripts also record the binary comparison before enumerating variants.
        checks = [line for line in source[start:end].splitlines()
                  if line.startswith(("    info['same_", "    assert info['compiled']"))]
        source = source[:start] + "\n" + "\n".join(checks) + "\n    add" + candidate + "\n" + source[end:]
    require(source.count("Path('approved.merged')") == 1, "Unsupported source layout")
    require("variants(raw" not in source, "Variant search still enabled")
    compile(source, "device.py", "exec")
    return source.encode()


def build(root, row, dest, case):
    f1 = (root / row['原始TTIR']).resolve()
    merged = (root / row['合并TTIR']).resolve()
    base = f1.parent
    require(base.is_relative_to(root) and base == merged.parent, "Unpaired TTIR")
    tag = f1.name.removesuffix(".f1.ttir")
    arm = merged.stem.split(".")[-1]
    require(merged.name == f"{tag}.{arm}.ttir" and arm not in {"noop", "f1"}, "Wrong TTIR")
    require(case["case"] == row['编号'] and case["kind"] == row['类型'], "Case identity")
    rep = read(base / "report.json")
    prior = rep["cases"][tag]
    require(prior["symbol"] == case["kernel"] and rep["complete"] and rep["quiet"], "Bad archive")
    require(rep["script"] == sha(base / "device.py"), "Device script changed")
    for file, key, label, grid in [(f1,"f1","f1","grid"), (merged,"merged",arm,"merged_grid")]:
        rec = prior["compiled"][label]
        require(rec["grid"] == case[grid] and rec["mask"] == 262647, "Invalid launch metadata")
        require(rec["input"] == sha(file) == case[key]["original_sha256"], "Unapproved TTIR")
    if f1.is_relative_to(root / "native20"):
        # These searches tested multiple shapes and candidates in one worker.
        # Materialize just the frozen pair, never the search or the autotuner.
        sys.path.insert(0, str(REPO))
        from opbench.catalog import select
        from opbench.runtime import _prepare_case
        data = REPO / "opbench/runtime_data"
        recipe = read(data / "recipes.json")[tag]
        require(recipe["arm"] == arm, "Unapproved variant")
        library = read(REPO / "data/manifest.json")["measurement_library_sha256"]
        return _prepare_case(REPO, data, select(tag)[0], case, recipe, library,
                             dest, False, False)
    source = (base / "device.py").read_text(encoding="utf8")
    files = ["config.json"]
    if "from vv import" in source:
        require(tag == 'V53-02', "Unexpected vLLM wrapper")
        files.extend(["vv.py", "V53v0x2.py"])
    else:
        files.extend([tag+".json", tag+".py"])
        cfg = read(base / (tag+".json"))
        require(cfg["grid"] == case["grid"], "Different F1 grid")
        if "Path(tag+'.old')" in source:
            if "Path(tag+'.prev')" in source:
                require(cfg["merged_grid"] == case["merged_grid"], "Different merge grid")
            files.append(tag+".old")
        if "fla_pinned_cache" in (base/(tag+".py")).read_text(encoding="utf8"):
            files.append("fla_pinned_cache.py")
        for helper in ["domain","reference","sg"]:
            if f"from {helper} import" in source:
                files.append(helper+".py")
    dest.mkdir(parents=True)
    for name in files:
        path = base / name
        if name.endswith(".py"):
            compile(path.read_bytes(), name, "exec")
        shutil.copyfile(path, dest / name)
    shutil.copyfile(f1, dest / "approved.f1")
    shutil.copyfile(merged, dest / "approved.merged")
    (dest / "device.py").write_bytes(adapt(source, arm, case["merged_grid"]))
    return dict(tag=tag, arm=arm, kind=case["kind"], kernel=case["kernel"],
                seed=rep["seed"], grid=case["grid"], merged_grid=case["merged_grid"],
                merged_sha256=sha(merged), files={f.name:sha(f) for f in sorted(dest.iterdir())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Trusted gitcode_four folder")
    parser.add_argument("destination", type=Path, help="New directory outside this repository")
    parser.add_argument("--case", action="append", metavar="NAME")
    args = parser.parse_args()
    root, out = args.archive.resolve(), args.destination.resolve()
    require(not out.is_relative_to(REPO), "Keep private runtime sources out of the repository")
    cases = {z["case"]:z for z in read(REPO / "data/manifest.json")["cases"]}
    rows = {}
    for batch in ("native18", "native19", "native20"):
        path = root / batch / "retained.csv"
        if path.is_file():
            with path.open(encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    require(row["编号"] not in rows, "Duplicate archive case")
                    rows[row["编号"]] = row
    names = list(dict.fromkeys(args.case)) if args.case else list(cases)
    require(names and all(n in cases and n in rows and re.fullmatch(r"[\w-]+",n)
                          for n in names), "Unknown or missing selection")
    out.mkdir(parents=True, exist_ok=True)
    require(not any(out.iterdir()), "Destination must be empty")
    (out / ".gitignore").write_text("*\n", encoding="utf8")
    bundle = {n:build(root, rows[n], out / "inputs" / n, cases[n]) for n in names}
    (out / "bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf8")
    shutil.copyfile(HERE / "run.py", out / "run.py")
    print("Prepared", len(bundle), "private cases in", out)


if __name__ == "__main__":
    main()
