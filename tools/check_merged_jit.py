"""Compile the reconstructed Python kernels for Ascend 950PR without launching them."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from opbench.catalog import select
from tools.extract_merged import generate


def digest(data):
    return hashlib.sha256(data).hexdigest()


def abi(folder, spec):
    """TTIR has already removed the specialized arguments from the function type."""
    header, = [s for s in (folder / "merged.ttir").read_text("utf8").splitlines()
               if s.strip().startswith("tt.func ")]
    types = {"f32": "fp32", "f16": "fp16", "bf16": "bf16", "i64": "i64", "i32": "i32", "i1": "i1"}
    params = {}
    for name, ty in re.findall(r"%([\w$.-]+): ([^ ,)]+)", header):
        params[name] = "*" + types[ty[8:-1]] if ty.startswith("!tt.ptr<") else types[ty]
    if not set(params).issubset(spec["order"]):
        raise ValueError("unexpected parameter in merged TTIR")
    signature = {k: params.get(k, "constexpr") for k in spec["order"]}
    const = {k: v for k, v in spec["args"].items() if k not in params}
    if any(isinstance(v, dict) for v in const.values()):
        raise ValueError("missing tensor parameter")
    return signature, const


def compile_one(folder, record, module_name):
    from triton import language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource, compile as build

    src = folder / "merged_kernel.py"
    if src.read_bytes() != generate(folder, record).encode():
        raise ValueError(f"{src} differs from the generated kernel")
    spec = json.loads((folder / "spec.json").read_bytes())
    signature, const = abi(folder, spec)
    for key, value in const.items():
        if isinstance(value, str) and value.startswith("triton.language."):
            t = value.rsplit(".", 1)[-1]
            const[key] = getattr(tl, {"fp16": "float16", "fp32": "float32", "bf16": "bfloat16"}.get(t, t))
    loader = importlib.util.spec_from_file_location(module_name, src)
    module = importlib.util.module_from_spec(loader)
    sys.modules[module_name] = module
    loader.loader.exec_module(module)
    fn = getattr(module, record["kernel"])
    options = dict(spec["options"], rule_mask=262647, block_batching_factor=1, block_batching_axis=-1,
                   block_compile_context=("Ascend950PR_9579", 28, (False, 28, 56), None))
    ast = ASTSource(fn, signature=signature, constexprs=const, attrs={})
    kernel = build(ast, target=GPUTarget("npu", "Ascend950PR_9579", 0), options=options)
    return digest(kernel.asm["npubin"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", default="retained", help="retained or comma-separated retained IDs")
    parser.add_argument("--output", type=Path, required=True, help="new JSON file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output path")
    for key in ("ASCEND_VISIBLE_DEVICES", "ASCEND_RT_VISIBLE_DEVICES"):
        os.environ[key] = "-1"
    from triton._C import libtriton

    entries = {e["id"]: e for e in select("retained")}
    names = list(entries) if args.operator == "retained" else args.operator.split(",")
    if not set(names).issubset(entries):
        parser.error("expected retained operator IDs")
    manifest = json.loads((ROOT / "data/manifest.json").read_bytes())
    records = {r["case"]: r for r in manifest["cases"]}
    cases = {}
    for name in names:
        entry, record = entries[name], records[name]
        folder = ROOT / entry["path"]
        binary = compile_one(folder, record, "rev" + str(entry["definition_id"]))
        original = record["merged"]["binary_sha256"]
        cases[name] = dict(path=entry["path"] + "/merged_kernel.py",
                           source_sha256=digest((folder / "merged_kernel.py").read_bytes()),
                           ttir_sha256=record["merged"]["sha256"], archived_binary_sha256=original,
                           binary_sha256=binary, identical=binary == original)
        print(name, "identical" if binary == original else "different", flush=True)
    data = dict(target="Ascend950PR_9579", libtriton_sha256=digest(Path(libtriton.__file__).read_bytes()),
                device_executed=False, cases=cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as fp:
        json.dump(data, fp, indent=2)
        fp.write("\n")


if __name__ == "__main__":
    main()
