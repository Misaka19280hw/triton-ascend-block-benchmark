"""CPU-only checks for operator commands and materialized device cases."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from opbench.catalog import ROOT, catalog, load, select
from opbench.cli import plan
from opbench.runtime import prepare


def execute(*args):
    return subprocess.run([sys.executable, "-I", "-X", "utf8", "-B", str(ROOT / "tools/run.py"), *args],
                          cwd=ROOT.parent, capture_output=True, encoding="utf8")


class CatalogTests(unittest.TestCase):
    def test_scopes(self):
        for selector, count in {"all": 474, "fla": 292, "liger": 74, "vllm": 60, "sgl": 48,
                                "cv": 44, "vv": 155, "executable": 199}.items():
            self.assertEqual(len(select(selector)), count)
        for selector in ("K33-04", "399", "add_gemma_rms_norm_kernel"):
            self.assertEqual(select(selector)[0]["definition_id"], 399)
        for invalid in ("fla,fl019", "missing", "..", "sgl,"):
            with self.assertRaises(ValueError):
                select(invalid)

    def test_all_plans(self):
        plans = plan(catalog(), "all", "all", [])
        self.assertEqual(sum(p["status"] == "not_executable" for p in plans), 275)
        self.assertEqual(sum(p["status"] == "ready" for p in plans), 199)

    def test_mixed_replays_stay_runnable_but_not_retained(self):
        active = {e["id"] for e in select("executable")}
        retained = {e["id"] for e in select("retained")}
        holds = load(ROOT / "docs/under-review.json")
        disputed = {case for case in active if select(case)[0]["validation"] in
                    {"PAIRED_MIXED", "PAIRED_BELOW_THRESHOLD"}}
        self.assertIn("vl015", disputed)
        self.assertEqual(active - retained, disputed | set(holds))
        for case in holds:
            self.assertEqual(select(case)[0]["validation"], "UNDER_REVIEW")
        self.assertEqual(select("vl015")[0]["validation"], "PAIRED_MIXED")

    def test_isolated_cli(self):
        cmd = execute("plan", "--operator", "V04-04", "--suite", "bf16", "--variants", "manual")
        self.assertEqual(cmd.returncode, 0, cmd.stderr)
        case = json.loads(cmd.stdout)[0]
        self.assertEqual(case["variants"]["baseline"]["grid"], [8192, 1, 1])
        self.assertEqual(case["variants"]["manual"]["grid"], [512, 1, 1])
        self.assertEqual(execute("plan", "--operator", "K13-02", "--case-id", "unknown").returncode, 2)
        self.assertEqual(execute("plan", "--operator", "K13-02", "--suite", "fp32").returncode, 2)

    def test_source_only_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "result"
            source_id = next(row["id"] for row in catalog() if row["id"].startswith("SRC"))
            args = ("run", "--operator", source_id, "--output", str(output))
            self.assertEqual(execute(*args).returncode, 2)
            report = load(output / "summary.json")
            self.assertEqual(report[source_id]["status"], "not_executable")
            self.assertEqual(execute(*args).returncode, 2)
            self.assertEqual(report, load(output / "summary.json"))

    def test_variants(self):
        for mode in (True, False):
            with self.subTest(baseline=mode), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                cases = prepare(ROOT, select("K33-04,fl019,L09-05,V04-04,V53-02,lk012,fl027"),
                                root, baseline_only=mode, correctness_only=True)
                for key, entry in cases.items():
                    files = root / "inputs" / key
                    self.assertEqual((files / "approved.merged").exists(), not mode)
                    self.assertTrue((files / "approved.f1").exists())
                    self.assertEqual(entry["baseline_only"], mode)
                    self.assertTrue(load(files / "config.json")["correctness_only"])
                    self.assertNotIn("gitcode_four", (files / "device.py").read_text("utf8"))


if __name__ == "__main__":
    unittest.main()
