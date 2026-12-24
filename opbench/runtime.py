"""Materialize a self-contained Ascend replay using reviewed operator files.

Assembly only reads repository files. Device-only imports stay in the launch
script and run in a separate process with a fresh compilation cache.
"""
import hashlib
import json
import re
import shutil
from pathlib import Path


def _require(value, message):
    if not value:
        raise ValueError(message)


def _read(path):
    return json.loads(path.read_bytes())


def _write(path, obj):
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode())


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _assemble(src, output, recipe, reconstructed=False):
    fixture = recipe["fixture"]
    helpers = {
        "standard": ["domain"],
        "cv": ["reference", "cv20_reference", "cv21_reference", "cv24_reference",
               "cv25_reference", "cv27_reference", "oja27_reference", "gsa28_reference", "dqk28_reference",
               "simple31_reference", "tri_reference34"],
        "liger20": [],
        "serving20": [],
        "sg": ["sg_reference"],
        "v53": ["v53_reference"],
        "v04": [],
        "liger": [],
    }[fixture]
    if recipe.get("cache"):
        helpers.append("fla_pinned_cache")
    for name in helpers:
        file = name + ".py"
        shutil.copyfile(src / file, output / file)
    compiler = "compile_fla" if fixture == "cv" else "compile_jit"
    # One Python module keeps the case-specific helpers, profiler, and JIT
    # attributes under a single script digest in the device evidence.
    pieces = ["header", compiler, "fixture_" + fixture, "driver"]
    if recipe.get("extra_reference"):
        _require(fixture == "standard", "Only the standard fixture accepts additional CPU references")
        pieces.insert(2, "extra_reference")
    if reconstructed:
        pieces.insert(1, "compile_reconstructed")
    text = "\n\n".join((src / (name + ".py")).read_text("utf-8") for name in pieces)
    (output / "device.py").write_bytes(text.encode())


def _prepare_case(root, data, entry, record, recipe, lib, output, baseline_only, correctness_only, reconstructed=False):
    name = entry["id"]
    tag = "L09_05" if name == "L09-05" else name
    module = "V53v0x2" if name == "V53-02" else tag
    folder = (root / entry["path"]).resolve()
    _require(folder.is_relative_to(root / "operators"), "Unknown operator path")
    _require(entry["kernel_symbol"] == record["kernel"] and entry["definition_id"] == record["id"],
             f"{name}: mismatched catalog entry")
    operator = _read(folder / "operator.json")
    _require(operator["id"] == name and operator["implementation"] == "manual_ttir_pair",
             f"{name}: wrong operator")
    _require(_sha(folder / "kernels.py") == operator["execution"]["kernel_sha256"],
             f"{name}: executable source changed")
    _require(_sha(folder / "spec.json") == record["spec_sha256"], f"{name}: spec changed")
    spec = _read(folder / "spec.json")
    output.mkdir(parents=True)
    for label in ("f1", "merged"):
        path = folder / (label + ".ttir")
        _require(_sha(path) == record[label]["sha256"], f"{name}: {label} TTIR changed")
        if label == "f1" or not (baseline_only or reconstructed):
            shutil.copyfile(path, output / ("approved." + label))
    if reconstructed:
        from tools.extract_merged import generate
        source = (folder / "merged_kernel.py").read_bytes()
        _require(source == generate(folder, record).encode(), f"{name}: stale or modified merged_kernel.py")
        (output / "merged_kernel.py").write_bytes(source)
    shutil.copyfile(folder / "kernels.py", output / (module + ".py"))
    _assemble(data, output, recipe, reconstructed)
    for file in output.glob("*.py"):
        compile(file.read_bytes(), file.name, "exec")

    # Seeded CPU input generation walks the original allocation order. It can
    # differ from positional JIT argument order even when signatures agree.
    keys = recipe.get("input_order", spec["order"])
    _require(set(keys) == set(spec["args"]) and len(keys) == len(spec["args"]), name)
    cfg = dict(module=module, arm=recipe["arm"], lib=lib, order=recipe["order"],
               extra_reference=bool(recipe.get("extra_reference")),
               domain=recipe.get("domain", False), time_noop=recipe.get("time_noop", True),
               merged_grid=record["merged_grid"], baseline_only=baseline_only,
               correctness_only=correctness_only,
               restore={tag: spec["restore"]} if spec.get("restore") else {})
    if reconstructed:
        # Include the no-op control even for FLA recipes that skip timing it.
        cfg.update(arm="reconstructed", reconstructed_sha256=_sha(output / "merged_kernel.py"), time_noop=True)
    _write(output / "config.json", cfg)
    options = dict(spec["options"], block_compile_context=["Ascend950PR_9579", 28, [False, 28, 56], None])
    payload = dict(symbol=record["kernel"], grid=record["grid"], order=spec["order"],
                   args={k: spec["args"][k] for k in keys}, opt=options,
                   writes=spec["writes"], aliases=spec.get("aliases", []),
                   index_values=spec.get("index_values", {}))
    if name == "V04-04":
        payload["dtype"] = spec["args"]["input_ptr"]["dtype"].split(".")[-1]
    _write(output / (tag + ".json"), payload)
    return dict(tag=tag, arm=cfg["arm"], kind=record["kind"], kernel=record["kernel"],
                seed=spec["seed"], grid=record["grid"], merged_grid=record["merged_grid"],
                merged_sha256=record["merged"]["sha256"], baseline_only=baseline_only,
                correctness_only=correctness_only,
                files={p.name: _sha(p) for p in sorted(output.iterdir())})


def prepare(root: Path, entries: list[dict], dest: Path, *, baseline_only=False, correctness_only=False,
            reconstructed=False):
    """Create a fresh run.py bundle for selected executable catalog entries."""
    root, dest = Path(root).resolve(), Path(dest).resolve()
    data = root / "opbench/runtime_data"
    recipes = _read(data / "recipes.json")
    manifest = _read(root / "data/manifest.json")
    records = {case["case"]: case for case in manifest["cases"]}
    _require(recipes.keys() == records.keys(), "Replay recipe list differs from snapshot")
    names = [e["id"] for e in entries]
    _require(names and len(set(names)) == len(names), "Empty or duplicate selection")
    if reconstructed:
        from opbench.catalog import retained
        _require(not baseline_only and all(retained(e) for e in entries),
                 "reconstructed requires retained operators and all three correctness checks")
        correctness_only = True
    for name in names:
        _require(name in records and re.fullmatch(r"[\w-]+", name), f"Not executable: {name}")
    dest.mkdir(parents=True, exist_ok=True)
    _require(not any(dest.iterdir()), "Destination must be empty")
    bundle = {}
    for entry in entries:
        name = entry["id"]
        bundle[name] = _prepare_case(root, data, entry, records[name], recipes[name],
                                     manifest["measurement_library_sha256"], dest / "inputs" / name,
                                     baseline_only, correctness_only, reconstructed)
    shutil.copyfile(root / "replay/run.py", dest / "run.py")
    _write(dest / "bundle.json", bundle)
    return bundle
