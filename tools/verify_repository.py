"""Check catalog, provenance, IR, timings and executable packaging without an NPU."""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench import verify, require
from opbench.catalog import catalog, load
from opbench.runtime import prepare
from tools.build_catalog import generate
from tools.reconstructed_index import index


def main():
    inventory, results = verify()
    entries = catalog()
    expected = {x["path"] for x in entries}
    actual = {p.parent.relative_to(ROOT).as_posix() for p in ROOT.glob("operators/*/*/operator.json")}
    require(len(expected) == len(entries) and expected == actual, "Operator tree mismatch")
    require(len({x["id"].casefold() for x in entries}) == len(entries), "Duplicate IDs")
    for entry in entries:
        path = (ROOT / entry["path"]).resolve()
        require(path.is_relative_to(ROOT / "operators"), "Invalid path")
        require((path.parent / "LICENSE").is_file(), "Source license missing")
        require((path / "kernels.py").is_file() == bool(entry["runner"]), "Runner mismatch")
        info = load(path / "operator.json")
        require(info["id"] == entry["id"] and info["source"]["symbol"] == entry["kernel_symbol"],
                "Source mismatch")
    generate(check=True)
    require(index().encode("utf8") == (ROOT / "docs/reconstructed-index.md").read_bytes(),
            "Reconstructed kernel index differs from the checkout")
    active = [e for e in entries if e["runner"]]
    with tempfile.TemporaryDirectory() as folder:
        bundle = prepare(ROOT, active, Path(folder))
        require(set(bundle) == {r["case"] for r in results}, "Incomplete bundle")
    print(json.dumps(dict(definitions=len(inventory), source_only=len(inventory)-len(active),
                          executable=len(active), ttir_files=2*len(results),
                          paired_batches=len(results)*10, device_executed=False)))


if __name__ == "__main__":
    main()
