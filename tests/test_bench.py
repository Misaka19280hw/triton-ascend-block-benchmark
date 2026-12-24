"""Run with python -B -m unittest -v."""
import copy
import csv
import json
import re
import unittest
from collections import Counter
from statistics import median

from bench import ROOT, compare_replay, score, verify, verify_grid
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
    def test_original_output_checks_cover_retained_pairs(self):
        from opbench.catalog import select
        records = json.loads((ROOT / "docs/original-output-checks.json").read_bytes())["cases"]
        retained = {item["id"] for item in select("retained")}
        self.assertEqual({item["case"] for item in records}, retained)
        self.assertEqual(len(records), len(retained))
        for item in records:
            self.assertEqual(item["equal_bytes"], not item["differences"])
            for key in ("report_sha256", "device_check_sha256", "profiler_sha256"):
                self.assertRegex(item[key], r"^[0-9a-f]{64}$")
            self.assertTrue(set(item["differences"]) <= set(item["outputs"]))
            for diff in item["differences"].values():
                self.assertGreaterEqual(diff["changed"], 0)
                self.assertGreaterEqual(diff["max_abs"], 0)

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
        self.assertEqual(Counter(r["kind"] for r in result), {"CV": 44, "VV": 155})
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

    def test_rewrites_preserve_kernel_work(self):
        # Structural guard against dropping a load, a reduction or a math
        # operation. This supplements per-case PID coverage and output checks.
        kernels = json.loads((ROOT / "data/manifest.json").read_bytes())["cases"]
        recent = json.loads((ROOT / "docs/seed-validation.json").read_bytes())
        pattern = re.compile(r"\b(?:tt\.(?:atomic_rmw|dot|reduce\.return|load|store|extern_elementwise)"
                             r"|arith\.\w+f|math\.\w+|scf\.for|scf\.if)\b")
        for case in kernels:
            name = case["case"]
            folder = case_path(name)
            before, after = [Counter(pattern.findall((folder / path).read_text("utf-8")))
                             for path in ("f1.ttir", "merged.ttir")]
            self.assertFalse(before - after, name)
            if name not in recent or name in {"gc098", "gc133"}:
                # These two keep both a scalar branch and a packed branch.
                continue
            if name in {"gc100", "gc129"}:
                # Group activity and the upper bound across ragged rows.
                before["tt.reduce.return"] += 1
            if name in {"gc018", "gc019"}:
                # The scalar and packed paths each retain the original body.
                before = before + before
                before["scf.if"] += 1
                before["scf.for"] += 1
                before["tt.reduce.return"] += 1 if name == "gc018" else 3
            if name in {"lk010_0", "lk034_0", "lk053_2", "lk061_1"}:
                # A full group and the original loop inside the tail fallback.
                before = before + before
                before["scf.if"] += 1
                before["scf.for"] += 1
            if name == "gc023":
                # The zeroing store belongs only to the original ignored row.
                before = before + before
                before["tt.store"] -= 1
                before["tt.reduce.return"] += 1
                before["scf.if"] += 2
                before["scf.for"] += 1
                merged = (folder / "merged.ttir").read_text("utf-8")
                self.assertEqual(merged.count("gpu.barrier"), 4)
            if name == "gc028":
                # A complete group processes active rows together. Mixed masks use the original branch.
                before = before + before
                before["tt.store"] -= 1
                before["tt.reduce.return"] += 1
                self.assertEqual((folder / "merged.ttir").read_text("utf-8").count("gpu.barrier"), 2)
            if name == "gc029":
                # An all-active group omits the two skip-row stores. Mixed groups
                # replay the original loop per row, including its two stores.
                before = before + before
                before["tt.store"] -= 2
                before["tt.reduce.return"] += 1
                before["scf.for"] += 1
            if name == "lk027_0":
                # The packed reductions feed a separate scalar finish for each non-ignored row.
                before["scf.for"] += 1
                before["scf.if"] += 1
            if name == "fl052":
                # Rows 1, 2 and 3 select disjoint copies of the same dot product.
                before = before + before + before
            self.assertEqual(before, after, name)

    def test_liger_correctness_probes_are_separate(self):
        probes = json.loads((ROOT / "docs/liger-recheck.json").read_bytes())
        self.assertEqual(set(probes), {"lk037_1", "lk038_2", "lk039_3", "lk040_4"})
        for runs in probes.values():
            for r in runs:
                self.assertTrue(r["correctness_only"])
                self.assertEqual(r["binary"]["f1"], r["binary"]["noop"])
                self.assertEqual({v["label"] for v in r["probes"]}, set(r["binary"]))
                self.assertTrue(all("speedup" not in v for v in r["probes"]))

    def test_shape_controls_keep_slow_and_fast_alternatives(self):
        series = json.loads((ROOT / "docs/shape-controls.json").read_bytes())
        actions = set()
        for row in series:
            variants = row["variants"]
            self.assertEqual(variants["f1"]["binary"], variants["noop"]["binary"])
            for name, record in variants.items():
                self.assertEqual(len(record["us"]), 10)
                if name in {"f1", "noop"}:
                    continue
                for src in ("f1", "noop"):
                    vals = [x / y for x, y in zip(variants[src]["us"], record["us"])]
                    self.assertAlmostEqual(median(vals), record[src + "_speedup"])
                if row["tag"] == "gc119":
                    actions.add(record["f1_speedup"] >= 1.5)
        self.assertEqual(actions, {True, False})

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

    def test_native20_profiles(self):
        pairs = {c["case"]: c for c in json.loads((ROOT / "data/manifest.json").read_bytes())["cases"]}
        evidence = json.loads((ROOT / "docs/seed-validation.json").read_bytes())
        self.assertEqual(len(evidence), 89)
        for name, runs in evidence.items():
            pair = pairs[name]
            # One profiler CSV can include multiple kernels from a single run.
            profiles = set()
            self.assertGreaterEqual(len({r["seed"] for r in runs}), 2, name)
            self.assertGreaterEqual(len({json.dumps(r["outputs"], sort_keys=True) for r in runs}), 2, name)
            for run in runs:
                self.assertNotIn(run["profiler_sha256"], profiles)
                profiles.add(run["profiler_sha256"])
                self.assertTrue(run["independent"])
                binaries = run["binary_sha256"]
                self.assertEqual(binaries["noop"], binaries["f1"])
                for arm in ("f1", "merged"):
                    self.assertEqual(binaries[arm], pair[arm]["binary_sha256"], name)
                self.assertFalse(run["differences"], name)
                times = run["group_medians_us"]
                self.assertEqual(set(times), {"f1", "noop", "merged"})
                self.assertTrue(all(len(v) == 10 and min(v) > 0 for v in times.values()))
                threshold = 2 if pair["kind"] == "CV" else 1.5
                for source in ("f1", "noop"):
                    ratios = [x / y for x, y in zip(times[source], times["merged"])]
                    self.assertEqual(median(ratios), run[source + "_speedup"])
                    self.assertGreaterEqual(median(ratios), threshold, name)
                    if source == "f1":
                        self.assertEqual(run["passing_groups"], sum(r >= threshold for r in ratios))

    def test_row_mapping_and_scatter_guards(self):
        mask = (case_path("gc100") / "merged.ttir").read_text("utf-8")
        for line in ("arith.cmpi sle, %b_m,", "arith.cmpi slt, %b_i_7,", "arith.cmpi sge, %b_i_7,",
                     "%7 = arith.andi %5, %6", '%anyValid = "tt.reduce"(%7)',
                     "scf.if %anyValid", "tt.store %12, %13, %7 : tensor<32x!tt.ptr<i8>>"):
            self.assertIn(line, mask)
        self.assertEqual(mask.count("tt.store "), 1)
        pack = (case_path("gc133") / "merged.ttir").read_text("utf-8")
        for i in range(16):
            self.assertIn(f"%invalid{i} = arith.cmpi slt, %long{i}, %NP_0", pack)
        self.assertIn("scf.if %any15", pack)
        self.assertIn("scf.for %firstRow = %zero to %extent step %subwidth", pack)
        self.assertIn("scf.if %tile_any3", pack)
        self.assertIn("scf.for %j = %zero to %subwidth step %one", pack)
        self.assertNotIn("%empty15", pack)
        mapping = json.loads((ROOT / "data/manifest.json").read_bytes())["cases"]
        tail = next(row for row in mapping if row["case"] == "vl046_217_8")
        self.assertEqual(tail["grid"], [55, 1, 1])
        self.assertEqual(tail["merged_grid"], [7, 1, 1])
        verify_grid(tail)
        invalid = copy.deepcopy(tail)
        invalid["mapping"]["masked_tail"] = 3
        with self.assertRaises(ValueError):
            verify_grid(invalid)
        padded = (case_path(tail["case"]) / "merged.ttir").read_text("utf-8")
        self.assertIn("arith.andi %mask_3, %has_prev", padded)
        stores = [line for line in padded.splitlines() if "tt.store " in line]
        self.assertEqual(len(stores), 2)
        self.assertTrue(all("%mask_3" in line for line in stores))
        tvd = (case_path("lk026_9") / "merged.ttir").read_text("utf-8")
        self.assertIn("%num_threads = arith.muli %lpCount, %lpFactor", tvd)
        self.assertIn("to %c512_i32 step %num_threads", tvd)
        rows = [base + lane for group in range(7) for base in range(group * 8, 512, 56)
                for lane in range(8)]
        self.assertEqual(sorted(rows), list(range(512)))

    def test_rwkv_merge_round_trip(self):
        for name in ("gc113", "gc114"):
            folder = case_path(name)
            original = (folder / "f1.ttir").read_text("utf-8")
            merged = (folder / "merged.ttir").read_text("utf-8")
            group = ("%physical = tt.get_program_id y : i32\n"
                     "    %extent = arith.constant 4 : i32\n"
                     "    %1 = arith.muli %physical, %extent : i32")
            restored = merged.replace(group, "%1 = tt.get_program_id y : i32")
            restored = restored.replace("tt.make_range {end = 32 : i32", "tt.make_range {end = 8 : i32")
            self.assertEqual(restored.replace("tensor<32x", "tensor<8x"), original, name)

    def test_nsa_causal_groups(self):
        cases = json.loads((ROOT / "data/manifest.json").read_bytes())["cases"]
        rec = next(r for r in cases if r["case"] == "gc098")
        self.assertEqual(rec["mapping"], {"axis": 0, "single_prefix": 15, "width": 16})
        ir = (case_path("gc098") / "merged.ttir").read_text("utf-8")
        for line in ("%num_singles = arith.constant 15 : i32", "%nlanes = arith.constant 16 : i32",
                     "%is_single = arith.cmpi slt, %physical, %num_singles",
                     "%full = arith.subi %physical, %num_singles",
                     "%offset = arith.muli %full, %nlanes",
                     "%group_base = arith.addi %offset, %num_singles"):
            self.assertIn(line, ir)
        seen = []
        for pid in range(rec["merged_grid"][0]):
            base = pid if pid < 15 else 15 + (pid - 15) * 16
            group = range(base, base + (1 if pid < 15 else 16))
            self.assertEqual(len({(t + 1) // 64 for t in group}), 1)
            seen.extend(group)
        self.assertEqual(seen, list(range(rec["grid"][0])))
        # Both paths must reduce to the same F1 computation. Strip only
        # the PID definitions, local SSA namespace and grouped head extent.
        old = (case_path("gc098") / "f1.ttir").read_text("utf-8")
        original = old.split("tt.func public ", 1)[1].split("\n", 1)[1].split("    tt.return", 1)[0]
        original = "".join(line for line in original.splitlines(True) if "tt.get_program_id x" not in line)
        single = ir.split("    scf.if %is_single {\n", 1)[1].split("    } else {\n    %full", 1)[0]
        self.assertEqual(single.replace("%old_", "%").replace("%physical", "%0"), original)
        full = ir.split("    %group_base = arith.addi %offset, %num_singles : i32\n", 1)[1]
        full = full.split("    }\n    tt.return", 1)[0].replace("%new_", "%").replace("%group_base", "%0")
        full = full.replace("tensor<256x", "tensor<16x").replace("tt.make_range {end = 256 : i32",
                                                                "tt.make_range {end = 16 : i32")
        self.assertEqual(full.replace("arith.constant 256 : i64", "arith.constant 16 : i64"), original)
        for invalid in ({"axis": 0, "single_prefix": 14, "width": 16},
                        {"axis": 1, "single_prefix": 15, "width": 16}):
            with self.assertRaises(ValueError):
                verify_grid({**rec, "mapping": invalid})

    def test_logical_pid_checks(self):
        def merged(name):
            return (case_path(name) / "merged.ttir").read_text("utf-8")

        for name, boundary in (("gc039", "%2"), ("gc041", "%5")):
            text = merged(name)
            self.assertIn(f"arith.cmpi eq, %global_t, {boundary} : i32", text)
            self.assertIn("arith.cmpi slt, %o_d,", text)
            self.assertIn("%yPhysical = tt.get_program_id y", text)
            self.assertIn("arith.muli %yPhysical, %yFactor", text)
            self.assertEqual(text.count("scf.if "), 1)
            self.assertIn("-> (tensor<8x64xf32>)", text)
            self.assertNotIn("arith.select %boundaryMask", text)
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
