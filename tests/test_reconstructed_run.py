"""CPU-only checks for the optional reconstructed correctness mode."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from opbench.catalog import ROOT, load, select
from opbench.cli import main, plan
from opbench.runtime import prepare
from opbench.runtime_data.compile_reconstructed import reconstructed_source
from replay.run import sha, summarize


class ReconstructedTests(unittest.TestCase):
    def test_plan_and_scope(self):
        row, = plan(select("lk001_4"), "all", "reconstructed", [])
        self.assertTrue(row["correctness_only"])
        self.assertEqual(row["variants"]["baseline"]["source"], "kernels.py")
        self.assertEqual(row["variants"]["noop"]["ttir"], "f1.ttir")
        self.assertEqual(row["variants"]["reconstructed"],
                         {"grid": [7, 1, 1], "source": "merged_kernel.py"})
        with self.assertRaisesRegex(ValueError, "retained"):
            plan(select("vl015"), "all", "reconstructed", [])
        with tempfile.TemporaryDirectory() as temp:
            for operators, baseline in [("vl015", False), ("lk001_4", True)]:
                with self.assertRaisesRegex(ValueError, "retained"):
                    prepare(ROOT, select(operators), Path(temp), reconstructed=True, baseline_only=baseline)

    def test_prepare_jit_and_fla(self):
        # fl027 normally omits the noop arm in timing mode.
        entries = select("lk001_4,fl027,V04-04,V53-02,L09-05")
        with tempfile.TemporaryDirectory() as temp:
            bundle = prepare(ROOT, entries, Path(temp), reconstructed=True)
            for e in entries:
                spec = bundle[e["id"]]
                root = Path(temp) / "inputs" / e["id"]
                config = load(root / "config.json")
                self.assertEqual(spec["arm"], "reconstructed")
                self.assertEqual(config["arm"], "reconstructed")
                self.assertTrue(config["correctness_only"] and config["time_noop"])
                self.assertFalse(config["baseline_only"])
                self.assertTrue((root / "approved.f1").is_file())
                self.assertFalse((root / "approved.merged").exists())
                self.assertEqual(sha(ROOT / e["path"] / "merged_kernel.py"), config["reconstructed_sha256"])
                self.assertEqual(config["reconstructed_sha256"], spec["files"]["merged_kernel.py"])
                self.assertEqual(sha(root / "merged_kernel.py"), spec["files"]["merged_kernel.py"])

    def test_cli_has_no_timing(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "out"
            argv = ["run.py", "run", "--operator", "lk001_4", "--variants", "reconstructed",
                    "--physical-card", "0", "--output", str(out)]
            text = StringIO()
            with patch.object(sys, "argv", argv), patch("replay.run.run") as launch, redirect_stdout(text):
                launch.return_value = {"correct": True, "variant": "reconstructed", "correctness_only": True}
                self.assertEqual(main(), 0)
            self.assertTrue(launch.call_args.kwargs["correctness_only"])
            self.assertIn("reconstructed correct", text.getvalue())
            self.assertFalse((out / "performance.csv").exists())
            result = load(out / "summary.json")["lk001_4"]
            self.assertEqual(result, load(out / "lk001_4/result.json"))
            self.assertEqual(result["status"], "correct")
            self.assertEqual(result["variant"], "reconstructed")
            self.assertNotIn("speedup", result)

    def test_python_ast_uses_original_specialization(self):
        symbol = "example_kernel"
        native = SimpleNamespace(src=SimpleNamespace(fn=object(), signature={"x": "*fp32", "n": "constexpr"},
                                                    constants={(1,): 128}, attrs={(0,): [("tt.divisibility", 16)]}))
        generated = SimpleNamespace(__name__=symbol, arg_names=["x", "n"])
        folder = ROOT / select("lk001_4")[0]["path"]
        module = SimpleNamespace(__file__=folder / "merged_kernel.py", example_kernel=generated)
        source = Mock()
        config = {"arm": "reconstructed", "reconstructed_sha256": sha(module.__file__)}
        state = dict(cfg=config, baseline_only=False, correctness_only=True,
                     Path=lambda name: folder / name, sha=lambda raw: sha256(raw).hexdigest(),
                     importlib=Mock(import_module=Mock(return_value=module)))
        compiler = SimpleNamespace(ASTSource=source)
        with patch.dict(sys.modules, {"triton.compiler.compiler": compiler}), \
                patch.dict(reconstructed_source.__globals__, state):
            reconstructed_source({"symbol": symbol, "order": ["x", "n"]}, native)
        source.assert_called_once_with(generated, signature=native.src.signature,
                                       constexprs=native.src.constants, attrs=native.src.attrs)

    def test_stale_generated_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp, patch("tools.extract_merged.generate", return_value="changed"):
            with self.assertRaisesRegex(ValueError, "stale or modified merged_kernel.py"):
                prepare(ROOT, select("lk001_4"), Path(temp), reconstructed=True)

    def test_requires_both_controls_and_verified_generated_ir(self):
        with tempfile.TemporaryDirectory() as temp:
            spec = prepare(ROOT, select("lk001_4"), Path(temp), reconstructed=True)["lk001_4"]
            root = Path(temp) / "inputs/lk001_4"
            (root / "trace").mkdir()
            generated = root / "lk001_4.reconstructed.ttir"
            generated.write_bytes(b"TTIR from the generated source")
            compiled = {k: dict(mask=262647, grid=spec["grid"]) for k in ["f1", "noop"]}
            compiled["reconstructed"] = dict(mask=262647, grid=spec["merged_grid"],
                                             source_sha256=sha(root / "merged_kernel.py"),
                                             input=sha(generated), ttir=sha(generated))
            case = dict(arms=list(compiled), compiled=compiled, outputs={"output_ptr": "digest"})
            report = dict(complete=True, quiet=True, correctness_only=True, mode="reconstructed",
                          script=sha(root / "device.py"), cases={spec["tag"]: case}, order=[])

            def verdict():
                (root / "trace/report.json").write_text(json.dumps(report), encoding="utf8")
                return summarize(root, spec)

            self.assertTrue(verdict()["correct"])
            case["arms"].remove("noop")
            with self.assertRaisesRegex(ValueError, "control"):
                verdict()
            case["arms"] = list(compiled)
            report["order"].append(["lk001_4", "f1", 0])
            with self.assertRaisesRegex(ValueError, "timing"):
                verdict()
            report["order"].clear()
            generated.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "TTIR changed"):
                verdict()
