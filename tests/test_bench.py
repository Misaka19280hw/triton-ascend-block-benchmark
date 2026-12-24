"""Run with python -B -m unittest -v."""
import copy
import csv
import json
import unittest
from collections import Counter

from bench import ROOT, compare_replay, score, verify
from opbench.catalog import case_path


class ScoringTests(unittest.TestCase):
    @staticmethod
    def samples():
        return {"f1": [[float(10 * x)] * 16 for x in range(1, 11)],
                "merged": [[float(x)] * 16 for x in range(1, 11)]}

    def test_uses_paired_median(self):
        data = self.samples()
        data["merged"].reverse()
        result = score(data, "VV", True)
        self.assertAlmostEqual(result["speedup"], (50/6 + 60/5)/2)
        self.assertNotEqual(result["speedup"], result["f1_us"] / result["merged_us"])

    def test_boundary_and_binary_control(self):
        data = {"f1": [[v] * 16 for v in [1.3, 1.7] * 5],
                "merged": [[1.] * 16 for _ in range(10)]}
        result = score(data, "VV", True)
        self.assertEqual(result["passed_pairs"], 5)
        self.assertTrue(result["passed"])
        self.assertFalse(score(data, "CV", True)["passed"])
        with self.assertRaises(ValueError):
            score(data, "VV", False)
        data["noop"] = copy.deepcopy(data["merged"])
        self.assertFalse(score(data, "VV", False)["passed"])

    def test_bad_samples_rejected(self):
        for item in (0, -1, float("inf"), float("nan"), True):
            with self.subTest(item=item), self.assertRaises(ValueError):
                data = self.samples()
                data["f1"][0][0] = item
                score(data, "VV", True)
        for change in (lambda d: d["f1"].pop(), lambda d: d["merged"][2].pop()):
            with self.assertRaises(ValueError):
                data = self.samples()
                change(data)
                score(data, "VV", True)


class SnapshotTests(unittest.TestCase):
    def test_checked_in_device_replays(self):
        fresh = json.loads((ROOT / "data/replay-smoke.json").read_bytes())
        self.assertEqual(set(fresh), {"K33-04", "fl019", "V53-02"})
        for name, record in fresh.items():
            threshold = 2 if name == "fl019" else 1.5
            self.assertEqual(compare_replay(record, threshold)[1], "PASS")
            with self.assertRaises(ValueError):
                compare_replay({**record, "speedup": 999}, threshold)
        self.assertEqual(compare_replay({"error": "busy"}, 2)[1], "INVALID")

    def test_rebuilds_checked_in_results(self):
        inventory, result = verify()
        self.assertEqual(len(inventory), 474)
        self.assertEqual(Counter(r["kind"] for r in result), {"CV": 21, "VV": 91})
        with (ROOT / "data/results.csv").open(encoding="utf-8-sig", newline="") as f:
            saved = list(csv.DictReader(f))
        self.assertEqual(saved, [{k: "" if v is None else str(v) for k, v in r.items()} for r in result])
        self.assertEqual(3, sum(not r["same_binary"] for r in result))
        self.assertEqual(6, sum(r["control_speedup"] is None for r in result))

    def test_runtime_strides_retained(self):
        for name, keys in [("L09-05", ["X_row_stride", "Y_row_stride"]),
                           ("sg016", ["stride_x_row", "stride_y_row", "stride_z_row"]),
                           ("sg033", ["stride_ct", "stride_qt", "stride_kt", "stride_oqt", "stride_okt"])]:
            ir = (case_path(name) / "merged.ttir").read_text("utf-8")
            for key in keys:
                self.assertIn("tt.splat %" + key + " ", ir)

    def test_new_pairs_match_both_frozen_binaries(self):
        data = json.loads((ROOT / "data/manifest.json").read_bytes())["cases"]
        pairs = {r["case"]: r for r in data}
        evidence = json.loads((ROOT / "docs/device-validation.json").read_bytes())
        for name in ("lk011", "lk054", "sg029", "gc039", "gc041", "fl029", "fl072", "vl015"):
            record = pairs[name]
            trials = [t for t in evidence if t["case"] == name and t["mode"] == "paired"
                      and t["complete"] and t["quiet"]]
            expected = {"passed", "below_threshold"} if name == "vl015" else {"passed"}
            self.assertEqual({t["status"] for t in trials}, expected, name)
            for trial in trials:
                hashes = trial["binaries"]
                self.assertEqual(hashes["f1"], record["f1"]["binary_sha256"])
                self.assertEqual(hashes["noop"], hashes["f1"])
                self.assertEqual([h for k, h in hashes.items() if k not in ("noop", "f1")],
                                 [record["merged"]["binary_sha256"]])

    def test_fla_column_merge_round_trip(self):
        for name, factor, zero in (("fl029", 2, "%cst_2"), ("fl072", 4, "%cst")):
            folder = case_path(name)
            original = (folder / "f1.ttir").read_text("utf-8")
            merged = (folder / "merged.ttir").read_text("utf-8")
            pid = ("%mergedx = tt.get_program_id x : i32\n"
                   f"    %factorx = arith.constant {factor} : i32\n"
                   "    %0 = arith.muli %mergedx, %factorx : i32")
            self.assertEqual(merged.count(pid), 1)
            initial, = [s for s in merged.splitlines(True) if s.strip().startswith("%zWide =")]
            self.assertIn("arith.constant dense<0.000000e+00>", initial)
            self.assertIn(initial.replace("%zWide", zero).replace(f"x{64*factor}x", "x64x"), original)
            restored = merged.replace(pid, "%0 = tt.get_program_id x : i32")
            restored = restored.replace(initial, "").replace("%zWide", zero).replace(f"x{64*factor}x", "x64x")
            self.assertEqual(restored, original, name)

    def test_logical_pid_checks(self):
        def merged(name):
            return (case_path(name) / "merged.ttir").read_text("utf-8")

        for name, boundary in (("gc039", "%2"), ("gc041", "%5")):
            text = merged(name)
            self.assertIn(f"arith.cmpi eq, %global_t, {boundary} : tensor<8xi32>", text)
            self.assertIn("arith.cmpi slt, %o_d,", text)
            self.assertIn(", %readNeighbour,", text)
            self.assertIn("arith.select %boundaryMask", text)
        self.assertIn("arith.cmpi slt, %cols, %valid_mask : tensor<32xi32>", merged("sg029"))
        self.assertIn("to %c56_i32 step %row_step", merged("sg029"))
        rope = merged("lk011")
        for j in range(8):
            self.assertIn(f"%valid{j} = arith.cmpi slt, %batch{j},", rope)
        self.assertIn("scf.if %all7", rope)
        self.assertIn("scf.if %valid", rope)
        self.assertIn("arith.remsi %pid_bs", merged("lk054"))
        self.assertIn("arith.cmpi slt, %batch_idx, %batch_limit", merged("lk054"))
        norm = merged("vl015")
        self.assertIn("arith.cmpi slt, %mRows, %mRem", norm)
        self.assertIn("arith.andi %mActiveB, %mMask", norm)
        self.assertEqual(norm.count('"tt.reduce"'), 2)
        chunk = merged("fl072")
        self.assertEqual(chunk.count("tt.dot "), 5)
        self.assertEqual(sum("tt.dot " in line and "-> tensor<64x256xf32>" in line
                             for line in chunk.splitlines()), 3)

    def test_protected_semantics(self):
        mean = (case_path("V04-04") / "merged.ttir").read_text("utf-8")
        self.assertIn("tt.store %pout, %trunc, %valid", mean)
        self.assertIn("arith.andi %tile_mask, %valid_tile", mean)
        softmax = (case_path("V53-02") / "merged.ttir").read_text("utf-8")
        self.assertLess(softmax.index("arith.maximumf"), softmax.index("arith.maxnumf"))


if __name__ == "__main__":
    unittest.main()
