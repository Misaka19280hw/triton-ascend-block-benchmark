"""Source identity and stable per-operator paths. No accelerator imports."""
import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLUGS = {"LigerKernel": "liger_kernel", "flash-linear-attention": "flash_linear_attention",
         "sgl-kernel-npu": "sgl_kernel_npu", "vllm-ascend": "vllm_ascend"}
ALIASES = {"liger": "liger_kernel", "fla": "flash_linear_attention",
           "sgl": "sgl_kernel_npu", "vllm": "vllm_ascend"}


def load(path):
    return json.loads(path.read_bytes())


def catalog(root=ROOT):
    return load(root / "catalog.json")["operators"]


def case_path(name, root=ROOT):
    entry = next(e for e in catalog(root) if e["id"] == name)
    return root / entry["path"]


def retained(entry):
    """Keep the replay available while excluding unresolved correctness and scope issues."""
    return bool(entry["runner"]) and entry["validation"] not in {
        "PAIRED_BELOW_THRESHOLD", "PAIRED_MIXED", "UNDER_REVIEW"
    }


def select(query, root=ROOT):
    entries = catalog(root)
    chosen = {}
    for token in query.split(","):
        value = token.strip().lower()
        slug = ALIASES.get(value, value)
        if value == "all":
            matches = entries
        elif value == "retained":
            matches = [e for e in entries if retained(e)]
        elif slug in SLUGS.values() or value in {n.lower() for n in SLUGS}:
            matches = [e for e in entries if SLUGS[e["repo"]] == slug or e["repo"].lower() == value]
        elif value in {"cv", "vv", "executable"}:
            matches = [e for e in entries if e["runner"] and (value == "executable" or e["type"] == value)]
        else:
            matches = [e for e in entries if value in {str(e["definition_id"]), e["id"].lower()}]
            if not matches:
                matches = [e for e in entries if value in (e["name"].lower(), e["kernel_symbol"].lower(),
                                                          e["path"].lower())]
            if len(matches) > 1:
                raise ValueError(f"Ambiguous operator {token!r}, use ID: " + ", ".join(e["id"] for e in matches))
        if not matches:
            raise ValueError(f"Unknown operator {token!r}")
        for e in matches:
            if e["id"] in chosen:
                raise ValueError(f"Duplicate operator {e['id']}")
            chosen[e["id"]] = e
    return list(chosen.values())


def build(root=ROOT):
    with (root / "data/inventory.csv").open(encoding="utf8", newline="") as f:
        inv = list(csv.DictReader(f))
    hits = {r["case"] for r in load(root / "data/manifest.json")["cases"]}
    evidence = load(root / "docs/device-validation.json")
    states = {"baseline": "BASELINE_VALIDATED", "correct": "CORRECTNESS_VALIDATED",
              "passed": "PAIRED_VALIDATED", "below_threshold": "PAIRED_BELOW_THRESHOLD"}
    priority = ["baseline", "correct", "below_threshold", "passed"]
    validation = {}
    for state in priority:
        for trial in evidence:
            if trial["status"] == state and trial["complete"] and trial["quiet"]:
                name = trial["case"]
                if state == "passed" and validation.get(name) in ("PAIRED_BELOW_THRESHOLD", "PAIRED_MIXED"):
                    validation[name] = "PAIRED_MIXED"
                else:
                    validation[name] = states[state]
    holds = load(root / "docs/under-review.json")
    if set(holds) - hits or not all(isinstance(v, str) and v.strip() for v in holds.values()):
        raise ValueError("Review entries must identify an executable case and a reason")
    for name in holds:
        validation[name] = "UNDER_REVIEW"
    counts = Counter((row["repo"], row["kernel"].lower()) for row in inv)
    result = []
    for row in inv:
        case, kernel, repo = row["case"], row["kernel"], row["repo"]
        slug, idx = SLUGS[repo], int(row["id"])
        suffix = "" if counts[repo, kernel.lower()] == 1 else f"__{idx:04}"
        name = kernel + suffix
        parts = re.split("_", kernel.lower())
        direction = ("bwd" if {"bwd", "backward", "grad"} & set(parts)
                     else "fwd" if {"fwd", "forward"} & set(parts) else "unspecified")
        executable = case in hits
        result.append(dict(id=case or f"SRC{idx:04}", definition_id=idx, name=name,
                           kernel_symbol=kernel, family=Path(row["path"]).stem, direction=direction,
                           type=row["kind"].lower() or "unknown", repo=repo,
                           path=f"operators/{slug}/{name}",
                           implementation="manual_ttir_pair" if executable else "source_archive",
                           runner="ttir" if executable else None,
                           validation=validation.get(case, "HISTORICAL_ONLY") if executable else "SOURCE_ONLY"))
    return result
