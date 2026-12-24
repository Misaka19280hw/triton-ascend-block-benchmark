"""Regenerate pinned source extracts without importing or executing upstream code.

Inputs are the four bare local mirrors and a trusted, archived replay bundle.
Only the selected original definitions and their reviewed baseline adapters are
distributed. No repository URLs, credentials or local paths are exported.
"""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import pprint
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LICENSES = {
    "LigerKernel": "BSD-2-Clause",
    "flash-linear-attention": "MIT",
    "sgl-kernel-npu": "MIT",
    "vllm-ascend": "Apache-2.0",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(file):
    return json.loads(file.read_bytes())


def git(mirror, *args, payload=None):
    return subprocess.check_output(["git", "--git-dir=" + str(mirror), *args], input=payload)


def fetch(mirror, revision, paths):
    requests = "".join(f"{revision}:{path}\n" for path in paths).encode()
    stream = git(mirror, "cat-file", "--batch", payload=requests)
    results = {}
    offset = 0
    for path in paths:
        end = stream.index(b"\n", offset)
        header = stream[offset:end].split()
        require(len(header) == 3 and header[1] == b"blob", f"Missing Git blob for {path}")
        size = int(header[2])
        offset = end + 1
        content = stream[offset:offset + size].decode("utf-8-sig").replace("\r\n", "\n")
        results[path] = content
        offset += size + 1
    require(offset == len(stream), "Truncated source archive")
    return results


def find_function(tree, symbol, line=None):
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
             and node.name == symbol and (line is None or node.lineno == line)]
    require(len(nodes) == 1, f"Expected exactly one {symbol} at {line}")
    return nodes[0]


def extract(text, node):
    start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
    return "\n".join(text.splitlines()[start - 1:node.end_lineno])


def file_notices(text):
    lines = []
    for line in text.splitlines():
        if line.strip() and not line.startswith("#"):
            break
        lines.append(line)
    return "\n".join(lines).strip()


def normalize(text):
    return ("\n".join(s.rstrip() for s in text.splitlines()).strip() + "\n").encode()


def only_softmax_f1(text, name, case):
    """The archived V53 module carries multiple configurations. Keep only the timed F1."""
    tree = ast.parse(text)
    cfg = next(n.value for n in tree.body if isinstance(n, ast.Assign)
               and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "CONFIG")
    spec = ast.literal_eval(cfg)[case]
    imports = [extract(text, n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    return ("\n".join(imports) + "\n\n" + extract(text, find_function(tree, name)) + "\n\n"
            + "ORIGINAL_NAME = " + repr(name) + "\n"
            + "CONFIG = " + pprint.pformat({case: spec}, sort_dicts=False, width=110) + "\n")


def executable(bundle_dir, bundle, case, original):
    info = bundle[case]
    file_name = "V53v0x2.py" if case == "V53-02" else info["tag"] + ".py"
    require(Path(file_name).name == file_name, "Bad module name")
    raw = (bundle_dir / "inputs" / case / file_name).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == info["files"][file_name], case)
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    if case == "V53-02":
        text = only_softmax_f1(text, original.name, case)
    actual = find_function(ast.parse(text), original.name)
    require(ast.dump(original.args) == ast.dump(actual.args), f"Signature changed in {case}")
    for comparison in (actual, original):
        require(comparison.name == info["kernel"], f"Wrong symbol for {case}")
    require([ast.dump(n) for n in original.body] == [ast.dump(n) for n in actual.body],
            f"Body changed in {case}")
    changed = [ast.dump(n) for n in original.decorator_list] != [ast.dump(n) for n in actual.decorator_list]
    return text, changed


def emit(path, text, check):
    data = normalize(text)
    require(path.resolve().is_relative_to(ROOT), "Invalid target directory")
    require(not re.search(rb"(?i)/home/|/root/|/opt/|/usr/|/tmp/|[a-z]:\\|https?://[^\s/]+@"
                          rb"|BEGIN .*PRIVATE KEY|github_pat_|gh[pousr]_[A-Za-z0-9]{20}", data),
            f"Possible local metadata in {path.name}")
    if path.suffix == ".py":
        compile(data, path.name, "exec")
    if check:
        require(path.read_bytes() == data, f"Source differs in {path.relative_to(ROOT)}")
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)


def generate(mirrors, bundle_dir, check):
    catalog = read(ROOT / "catalog.json")["operators"]
    manifest = read(ROOT / "data/manifest.json")
    bundle = read(bundle_dir / "bundle.json")
    with (ROOT / "data/inventory.csv").open(encoding="utf-8-sig", newline="") as stream:
        inventory = {int(row["id"]): row for row in csv.DictReader(stream)}
    require(len(inventory) == len(catalog) and set(inventory) == {e["definition_id"] for e in catalog},
            "Definition inventory mismatch")
    total = 0
    active = 0
    adjusted = 0
    attribution = []
    for repo, rev in manifest["source_revisions"].items():
        mirror = mirrors / (repo + "-" + rev[:10])
        entries = [e for e in catalog if e["repo"] == repo]
        dirs = {Path(e["path"]).parent for e in entries}
        require(len(dirs) == 1, repo)
        family = ROOT / dirs.pop()
        files = list(dict.fromkeys(inventory[e["definition_id"]]["path"] for e in entries))
        notices = ["LICENSE"]
        if repo == "LigerKernel":
            notices.append("NOTICE")
            notices += git(mirror, "ls-tree", "-r", "--name-only", rev, "licenses").decode().splitlines()
        texts = fetch(mirror, rev, files + notices)
        for item in notices:
            out = "LICENSE-NOTICE" if item == "NOTICE" else Path(item).name
            emit(family / out, texts[item], check)
        attribution.append(f"{repo} ({LICENSES[repo]}), TritonAscendTest/{repo}\n"
                           f"  Revision {rev}\n  License {family.relative_to(ROOT).as_posix()}/LICENSE")
        trees = {name: ast.parse(texts[name]) for name in files}
        for entry in entries:
            row = inventory[entry["definition_id"]]
            name, src, line, case = row["kernel"], row["path"], int(row["line"]), row["case"]
            require(repo == row["repo"] and name == entry["kernel_symbol"], "Catalog mismatch")
            original = find_function(trees[src], name, line)
            directory = ROOT / entry["path"]
            head = file_notices(texts[src])
            if head:
                head += "\n\n"
            head += f"# Extracted from TritonAscendTest/{repo} at {rev}\n# {src} (definition line {line})\n"
            excerpt = head + "# Source excerpt only. Imports and enclosing module are omitted.\n\n"
            excerpt += extract(texts[src], original)
            saved = find_function(ast.parse(normalize(excerpt)), name)
            require(ast.dump(original) == ast.dump(saved), f"Source normalization changed {name}")
            emit(directory / "upstream/kernel.py", excerpt, check)
            total += 1
            if case:
                require(entry["id"] == case and case in bundle, f"Missing adapter for {case}")
                text, changed = executable(bundle_dir, bundle, case, original)
                adapted = head + "# Standalone F1 adapter with benchmark-specific imports and dependencies.\n"
                if changed:
                    adapted += "# External decorators adapted for the frozen launch. See upstream/kernel.py.\n"
                emit(directory / "kernels.py", adapted + "\n" + text, check)
                active += 1
                adjusted += int(changed)
    require(total == len(inventory) and active == len(manifest["cases"]), "Incomplete source import")
    notice = """Triton-Ascend Block Benchmark

Third-party kernel excerpts and derived artifacts retain the applicable
upstream terms. Source paths and definition lines are in data/inventory.csv.
Each upstream/kernel.py contains the original definition and decorators.
The standalone kernels.py adapters use benchmark imports, pinned launch
settings and support functions. The named kernel signatures and bodies
were checked against the recorded Git revisions. The adapters do not
reproduce external autotuning. The paired merged.ttir files contain
benchmark-specific Block merging changes.

""" + "\n\n".join(attribution) + """

The license listed for each project is its repository-level license.
Individual file notices and third-party terms also apply. See the original
headers and operators/liger_kernel/LICENSE-NOTICE for additional credits.
The LigerKernel third-party license texts are included alongside LICENSE.
"""
    emit(ROOT / "NOTICE", notice, check)
    print(f"{total} source definitions, {active} standalone kernels, {adjusted} adapted decorator lists")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirrors", type=Path, help="The local .sources directory")
    parser.add_argument("bundle", type=Path, help="Trusted archive of the original replay inputs")
    parser.add_argument("--check", action="store_true", help="Compare without modifying files")
    args = parser.parse_args()
    generate(args.mirrors, args.bundle, args.check)
