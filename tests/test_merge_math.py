"""Check arithmetic in the archived TTIR dialect. These tests do not prove equivalence."""
import json
import re
import unittest
from collections import Counter

from opbench.catalog import case_path, select


# Several variants contain separate scalar and packed regions or unroll
# individual logical PIDs. Count each static copy, even on mutually exclusive paths.
COPIES = {"L09-05": 4, "lk011": 2, "gc018": 2, "gc019": 2, "gc023": 2, "gc098": 2, "K33-04": 8}
COPIES.update({"lk010_0": 2, "lk034_0": 2, "lk053_2": 2, "lk061_1": 2})
COPIES["fl052"] = 3
COPIES["gc028"] = 2
COPIES["gc029"] = 2
# Only these integer reductions decide eligibility or the loop bound for a group.
GROUP_CONTROLS = {
    "gc029": ("reduce", ((8, "i1"),), ("arith.andi",)),
    "gc028": ("reduce", ((16, "i1"),), ("arith.andi",)),
    "gc023": ("reduce", ((4, "i1"),), ("arith.ori",)),
    "gc100": ("reduce", ((32, "i1"),), ("arith.ori",)),
    "gc129": ("reduce", ((16, "i32"),), ("arith.maxsi",)),
}
TENSOR = re.compile(r"tensor<((?:\d+x)+)([a-z]\w*)>")
REDUCTION = re.compile(
    r'"tt\.(reduce|scan)"\([^\n]*?axis\s*=\s*(\d+)[^\n]*?\(\{(.*?)\}\)\s*:\s*\((.*?)\)\s*->',
    re.DOTALL,
)
OPERATION = re.compile(r"\b(arith\.\w+|math\.\w+|tt\.(?:extern_elementwise|atomic_\w+|bitcast))\s+")
FLOAT = re.compile(r"(?:^|[x< :])((?:bf|f)\d+(?:E\w+)?)\b")


def arithmetic(ir):
    result = Counter()
    constants = set()
    regions = REDUCTION.findall(ir)
    if len(regions) != ir.count('"tt.reduce"') + ir.count('"tt.scan"'):
        raise ValueError("Unrecognized reduction syntax")
    for kind, axis, body, args in regions:
        operands = tuple((int(dims.rstrip("x").split("x")[int(axis)]), dtype)
                         for dims, dtype in TENSOR.findall(args))
        if not operands:
            raise ValueError(args)
        result[kind, operands, tuple(re.findall(r"= ([\w.]+)", body))] += 1

    for raw in ir.splitlines():
        line = raw.split(" loc(")[0]
        if "tt.dot " in line:
            lhs, rhs, out = TENSOR.findall(line)
            k = int(lhs[0].rstrip("x").split("x")[-1])
            if k != int(rhs[0].rstrip("x").split("x")[-2]):
                raise ValueError(line)
            result["dot", k, (lhs[1], rhs[1], out[1])] += 1
        match = OPERATION.search(line)
        if not match:
            continue
        types = tuple(FLOAT.findall(line))
        if not types:
            continue
        if match[1] == "arith.constant":
            constants.add((types, re.search(r"constant (?:dense<)?([^ >]+)", line)[1]))
        else:
            result[match[1], types] += 1
    return result, constants


class MergeArithmeticTests(unittest.TestCase):
    def test_fused_add_rms_norm_keeps_one_reduction_per_original_row(self):
        p = case_path("lk003_4")
        a = json.loads((p / "spec.json").read_bytes())["args"]
        self.assertEqual([a[k] for k in ("n_rows", "n_cols", "BLOCK_SIZE_M", "BLOCK_SIZE_N")],
                         [112, 1280, 1, 2048])
        src = (p / "f1.ttir").read_text("utf-8")
        packed = (p / "merged.ttir").read_text("utf-8")
        self.assertIn("%lpFactor = arith.constant 4 : i32", packed)
        self.assertIn("%lpBase = arith.muli %lpPid, %lpFactor : i32", packed)
        self.assertIn("%pid = arith.addi %lp1, %lpOffsets : tensor<4xi32>", packed)
        self.assertIn("%num_progs = arith.muli %lpCount, %lpFactor : i32", packed)
        for text, axis in ((src, 1), (packed, 2)):
            self.assertEqual([int(i) for _, i, _, _ in REDUCTION.findall(text)], [axis])
            self.assertEqual(text.count("scf.for "), 1)
            self.assertEqual(text.count("tt.load "), 3)
            self.assertEqual(text.count("tt.store "), 3)
            self.assertEqual(text.count("tt.get_num_programs x"), 1)
            self.assertEqual(text.count("tt.get_program_id x"), 1)
        self.assertEqual(len(re.findall(r"tt.load .*? : tensor<4x1x2048x!tt.ptr<f32>>", packed)), 2)
        self.assertEqual(re.findall(r"tt.store .*? : tensor<([\dx]+)!tt.ptr<f32>>", packed),
                         ["4x1x2048x", "4x1x", "4x1x2048x"])

    def test_iplr_backward_group_axis_is_never_reduced(self):
        p = case_path("gc088")
        a = json.loads((p / "spec.json").read_bytes())["args"]
        ir = (p / "merged.ttir").read_text("utf-8")
        self.assertEqual([a[k] for k in ("B", "T", "H", "K", "V", "BK", "BV")], [56, 16, 32, 2, 8, 2, 8])
        self.assertIn("%lpPid = tt.get_program_id y : i32", ir)
        self.assertIn("%lpFactor = arith.constant 32 : i32", ir)
        self.assertIn("%lpBase = arith.muli %lpPid, %lpFactor : i32", ir)
        self.assertIn("%1 = arith.addi %lp1, %lpOffsets : tensor<32xi32>", ir)
        self.assertIn("arith.divsi %1, %lp2", ir)
        self.assertIn("arith.remsi %1, %lp3", ir)
        self.assertEqual(ir.count("scf.for "), 2)
        self.assertEqual(ir.count("gpu.barrier"), 1)
        self.assertEqual(ir.count("tt.load "), 13)
        self.assertEqual([int(axis) for _, axis, _, _ in REDUCTION.findall(ir)], [2, 1, 1, 2, 2, 2])
        stores = re.findall(r"tt.store .*? : tensor<32x(\d+)x!tt.ptr<(f\d+)>>", ir)
        self.assertEqual(stores, [("2", "f16"), ("8", "f16"), ("8", "f32")] + [("2", "f16")] * 3)

    def test_causal_conv_changes_only_y_grouping(self):
        p = case_path("sg024")
        source, merged = [(p / f).read_text("utf-8") for f in ("f1.ttir", "merged.ttir")]
        a = json.loads((p / "spec.json").read_bytes())["args"]
        self.assertEqual([a[k] for k in ("B_TILE", "BLOCK_N", "T_CHUNK")], [2, 512, 1])
        self.assertEqual([a[k] for k in ("batch", "dim", "seqlen")], [20, 4096, 4])
        remap = ("%convPid = tt.get_program_id y : i32\n"
                 "    %convFactor = arith.constant 2 : i32\n"
                 "    %pid_c = arith.muli %convPid, %convFactor : i32")
        recovered = merged.replace(remap, "%pid_c = tt.get_program_id y : i32")
        recovered = recovered.replace("tt.make_range {end = 1024", "tt.make_range {end = 512")
        for prefix in ("tensor<", "tensor<1x"):
            recovered = recovered.replace(prefix + "1024x", prefix + "512x")
        self.assertEqual(source, recovered)

    def test_cross_entropy_scalar_finish_preserves_f1_operations(self):
        p = case_path("lk027_0")
        source, merged = [(p / f).read_text("utf-8") for f in ("f1.ttir", "merged.ttir")]
        self.assertIn("%lpFactor = arith.constant 16 : i32", merged)
        self.assertIn("scf.for %j37 = %c0_i32 to %lpFactor step %step37", merged)
        self.assertIn("scf.if %keep37", merged)
        self.assertEqual(merged.count("gpu.barrier"), 1)
        self.assertEqual(merged.count("tensor.extract "), 4)
        self.assertEqual(merged.count("tt.store "), 2)
        epilogue = source[source.index("    %lse = math.log"):source.rindex("    tt.return")]
        expected = epilogue.replace("%d#0", "%rowmax37").replace("%d#1", "%rowsum37")
        expected = expected.replace("%ori_X_y_10", "%logit37")
        self.assertIn("\n".join("    " + line for line in expected.splitlines()), merged)

    def test_rotary_groups_have_equal_trip_counts_and_original_heads(self):
        p = case_path("lk019_6")
        args = json.loads((p / "spec.json").read_bytes())["args"]
        original = (p / "f1.ttir").read_text("utf-8")
        merged = (p / "merged.ttir").read_text("utf-8")
        self.assertEqual(args["total_rows"], 56)
        self.assertEqual(args["q_ptr"]["shape"], [4, 14, 2, 128])
        self.assertEqual(args["k_ptr"]["shape"], args["q_ptr"]["shape"])
        self.assertIn("%lpFactor = arith.constant 8 : i32", merged)
        self.assertIn("%num_programs = arith.muli %lpCount, %lpFactor : i32", merged)
        self.assertIn("%lpBase = arith.muli %lpPid, %lpFactor : i32", merged)
        self.assertEqual([g * 8 + lane for g in range(7) for lane in range(8)], list(range(56)))
        for text, prefix in ((original, ""), (merged, "8x")):
            self.assertEqual(text.count("scf.for "), 1)
            self.assertEqual(text.count("tt.get_num_programs x"), 1)
            self.assertEqual(text.count("tt.store "), 4)
            for op in text.splitlines():
                if "tt.store " in op:
                    self.assertIn(f"tensor<{prefix}2x64x!tt.ptr<f32>>", op)

    def test_state_merge_changes_only_pid_y_and_column_count(self):
        for name in ("fl023", "gc064"):
            p = case_path(name)
            original = (p / "f1.ttir").read_text("utf-8")
            merged = (p / "merged.ttir").read_text("utf-8")
            pid, = re.findall(r"(%\w+) = tt.get_program_id y : i32", original)
            new_pid = ("%physicaly = tt.get_program_id y : i32\n"
                       "    %groupy = arith.constant 4 : i32\n"
                       f"    {pid} = arith.muli %physicaly, %groupy : i32")
            expected = original.replace(f"{pid} = tt.get_program_id y : i32", new_pid)
            self.assertIn("tensor<32x128x", original)
            self.assertEqual(expected.replace("tensor<32x128x", "tensor<32x512x"), merged)

    def test_oja_column_groups_keep_the_strict_lower_triangle(self):
        p = case_path("fl052")
        original = (p / "f1.ttir").read_text("utf-8")
        merged = (p / "merged.ttir").read_text("utf-8")
        # The old row and column checks remain in the common prefix, with j=0.
        header, rest = original.split("  ^bb3:", 1)
        header += "  ^bb3:" + rest.split("\n", 1)[0] + "\n"
        body, tail = original[len(header):].split("    tt.return", 1)
        terminator, suffix = tail.split("\n", 1)
        body += "    tt.return" + terminator + "\n"
        header = header.replace(
            "%1 = tt.get_program_id y : i32",
            "%mergedy = tt.get_program_id y : i32\n    %factory = arith.constant 4 : i32\n"
            "    %1 = arith.muli %mergedy, %factory : i32")
        self.assertIn("arith.cmpi sle, %5, %6 : i32", header)
        self.assertTrue(merged.startswith(header))
        self.assertTrue(merged.endswith(suffix))
        blocks = re.split(r"^  \^row36_[123]:\n", merged[len(header):-len(suffix)], flags=re.M)
        self.assertEqual(len(blocks), 4)
        self.assertIn("cf.cond_br %row36is1, ^row36_1, ^row36_next", blocks[0])
        self.assertIn("cf.cond_br %row36is2, ^row36_2, ^row36_3", blocks[0])
        zero, = [line for line in header.splitlines(True) if "tensor<16x16xf32>" in line]
        cells = set()
        for row, block in enumerate(blocks[1:], 1):
            width = 16 * row
            self.assertIn(f"tensor<64x{width}xf32> -> tensor<16x{width}xf32>", block)
            scalar = block.replace(f"%row36_{row}_", "%")
            scalar = re.sub(rf"(tensor<(?:16|32|64)x){width}x(?=f(?:16|32)>)", r"\g<1>16x", scalar)
            self.assertEqual(scalar, (zero if row > 1 else "") + body)
            cells.update((row, col) for col in range(width // 16))
        self.assertEqual(cells, {(pid // 4, pid % 4) for pid in range(16) if pid // 4 > pid % 4})

    def test_simple_gla_only_concatenates_value_columns(self):
        p = case_path("fl147")
        original = (p / "f1.ttir").read_text("utf-8")
        merged = (p / "merged.ttir").read_text("utf-8")
        pid, = re.findall(r"(%\w+) = tt.get_program_id x : i32", original)
        patch = ("%mergedx = tt.get_program_id x : i32\n    %factorx = arith.constant 3 : i32\n    "
                 + pid + " = arith.muli %mergedx, %factorx : i32")
        self.assertEqual(merged.count(patch), 1)
        self.assertEqual(merged.count("tt.dot "), 4)
        self.assertEqual(merged.count("tensor<128x32xf16> * tensor<32x32xf16> -> tensor<128x32xf32>"), 2)
        self.assertEqual(merged.count("tensor<128x32xf16> * tensor<32x192xf16> -> tensor<128x192xf32>"), 2)
        self.assertEqual(merged.count("tt.store "), 1)
        merged = merged.replace(patch, pid + " = tt.get_program_id x : i32")
        restored = re.sub(r"(tensor<(?:128|32)x)192x(?=[a-z!])", r"\g<1>64x", merged)
        self.assertEqual(restored, original)

    def test_wy_recover_individual_inverse_solve(self):
        p = case_path("gc087")
        source = (p / "f1.ttir").read_text("utf-8")
        packed = (p / "merged.ttir").read_text("utf-8")
        self.assertEqual(packed.count("[%p_Aab_4, %width], [%c512_i64, %c1_i64]"), 2)
        self.assertEqual(packed.count("axis = 0 : i32}> ({"), 2)
        self.assertEqual(packed.count("tt.reshape "), 2)
        self.assertNotIn("allow_reorder", packed)
        for line in (
            "%factor = arith.constant 32 : i32", "%width = arith.constant 512 : i64",
            "%1 = arith.muli %headpid, %factor : i32",
            "%b_A_ab = tt.reshape %flatA : tensor<16x512xf32> -> tensor<16x32x16xf32>",
            "%rowAxis = tt.trans %b_a_23 {order = array<i32: 1, 0, 2>}",
            "%flatOut = tt.reshape %b_A_ab_17 : tensor<16x32x16xf32> -> tensor<16x512xf32>",
        ):
            self.assertIn(line, packed)
        skip = {
            "%factor", "%width", "%1", "%b_A_ab", "%rowAxis", "%flatOut",
            "%b_A_ab_12u", "%b_A_ab_12g", "%b_A_ab_15u", "%b_A_ab_15g", "%maskRow",
            "%rowWeight", "%allWeights",
        }
        restored = []
        for line in packed.splitlines():
            op = line.strip().partition(" ")[0]
            if op in skip:
                continue
            line = line.replace("%headpid =", "%1 =").replace("%width]", "%c16_i64]")
            line = line.replace("%flatA =", "%b_A_ab =").replace("%flatOut ", "%b_A_ab_17 ")
            line = line.replace("%b_A_ab_12g,", "%b_A_ab_12,").replace("%b_A_ab_15g :", "%b_A_ab_15 :")
            line = line.replace("%rowAxis :", "%b_a_23 :").replace("%allWeights :", "%b_a_28 :")
            line = line.replace("%maskRow :", "%b_a :").replace("<16x1x1xi1>", "<16x1xi1>")
            if op == "%b_a_23":
                line = line.replace("axis = 2", "axis = 1")
            line = line.replace("tensor<16x512x", "tensor<16x16x").replace("tensor<16x32x", "tensor<16x")
            line = line.replace("tensor<32x", "tensor<").replace("tensor<1x32x", "tensor<1x")
            restored.append(line)
        # The three newly shaped broadcasts and expansions omit source locations.
        source = re.sub(r"(?m)^( +%b_a_(?:20|23|24) = .+?) loc\(#loc\d+\)$", r"\1", source)
        self.assertEqual("\n".join(restored).strip(), source.strip())

    def test_intrachunk_gradients_merge_only_independent_columns(self):
        for name in ("fl143", "fl083"):
            with self.subTest(case=name):
                p = case_path(name)
                raw = (p / "f1.ttir").read_text("utf-8")
                packed = (p / "merged.ttir").read_text("utf-8")
                pid, = re.findall(r"(%\w+) = tt.get_program_id x : i32", raw)
                start = "tt.get_program_id x : i32"
                if name == "fl083":
                    self.assertIn("arith.remsi " + pid + ", %c4_i32 : i32", packed)
                    start = "arith.divsi " + pid + ", %c4_i32 : i32"
                    pid, = re.findall(r"(%\w+) = " + re.escape(start), raw)
                header = ("%mergedk = " + start + "\n    %factork = arith.constant 4 : i32\n    "
                          + pid + " = arith.muli %mergedk, %factork : i32")
                self.assertEqual(packed.count(header), 1)
                self.assertEqual(packed.count("tt.store "), 2)
                self.assertEqual(packed.count("tensor<16x16xf32> * tensor<16x256xf32> -> tensor<16x256xf32>"), 2)
                original = packed.replace(header, pid + " = " + start)
                original = original.replace("tt.make_range {end = 256 : i32", "tt.make_range {end = 64 : i32")
                self.assertEqual(re.sub(r"(?<=[<x])256x(?=[a-z!])", "64x", original), raw)

    def test_segmented_prefix_sum_restores_original_chunks(self):
        for name in ("sg010", "vl012"):
            with self.subTest(case=name):
                p = case_path(name)
                raw = (p / "f1.ttir").read_text("utf-8")
                text = (p / "merged.ttir").read_text("utf-8")
                self.assertEqual(text.count('"tt.scan"'), 1)
                self.assertIn("axis = 0 : i32, reverse = false", text)
                text = text.replace(
                    "%scanPid = tt.get_program_id x : i32\n"
                    "    %scanFactor = arith.constant 8 : i32\n"
                    "    %0 = arith.muli %scanPid, %scanFactor : i32",
                    "%0 = tt.get_program_id x : i32",
                )
                for before, after, count in (
                    ("2048x4", "256x4", 6),
                    ("8x256x4", "1x256x4", 4),
                    ("256x8x4", "256x1x4", 4),
                ):
                    self.assertEqual(text.count("tensor<" + before + "xf32>"), count)
                    text = text.replace("tensor<" + before + "xf32>", "tensor<" + after + "xf32>")
                self.assertEqual(text, raw)

    def test_triangle_recover_one_head_without_changing_the_solve(self):
        path = case_path("gc140")
        original = (path / "f1.ttir").read_text("utf-8")
        packed = (path / "merged.ttir").read_text("utf-8")
        self.assertIn("%group = arith.constant 32 : i32", packed)
        self.assertIn("%width = arith.constant 512 : i64", packed)
        self.assertIn("%headcols = tt.make_range {end = 512 : i32, start = 0 : i32}", packed)
        self.assertIn("%1 = arith.muli %headpid, %group : i32", packed)
        self.assertIn("%b_a_22 = tt.addptr %b_a_21, %headcols", packed)
        self.assertIn("%b_A = tt.reshape %flatA : tensor<16x512xf32> -> tensor<16x32x16xf32>", packed)
        self.assertIn("%b_a_24 = tt.reshape %flatRow : tensor<512xf32> -> tensor<32x16xf32>", packed)
        self.assertIn("%rowAxis = tt.trans %b_a_29 {order = array<i32: 1, 0, 2>}", packed)
        self.assertIn("%flatOut = tt.reshape %b_A_16 : tensor<16x32x16xf32> -> tensor<16x512xf32>", packed)
        self.assertNotIn("allow_reorder", packed)
        self.assertEqual(packed.count("[%p_A, %width], [%c512_i64, %c1_i64]"), 2)
        self.assertEqual(packed.count("axis = 0 : i32}> ({"), 1)
        skip = {
            "%group", "%width", "%headcols", "%1", "%b_A", "%b_a_24", "%flatOut", "%rowAxis",
            "%m_A_4u", "%m_A_4g", "%m_Iu", "%m_Ig", "%b_a_27u", "%b_a_27g", "%maskRow",
        }
        # The broadcast after the inserted permutation has no source location.
        original = re.sub(r"(?m)^( +%b_a_30 = tt\.broadcast .+?) loc\(#loc\d+\)$", r"\1", original)
        restored = []
        for line in packed.splitlines():
            op = line.strip().partition(" ")[0]
            if op in skip:
                continue
            line = line.replace("%headpid =", "%1 =").replace("%width]", "%c16_i64]")
            line = line.replace("%headcols :", "%o_i :").replace("%flatA =", "%b_A =")
            line = line.replace("%flatRow =", "%b_a_24 =").replace("%flatOut ", "%b_A_16 ")
            line = line.replace("%rowAxis :", "%b_a_29 :").replace("%maskRow :", "%b_A_35 :")
            line = line.replace("%m_A_4g,", "%m_A_4,").replace("%m_Ig :", "%m_I :")
            line = line.replace("%b_a_27g,", "%b_a_27,")
            if op == "%b_a_29":
                line = line.replace("axis = 2", "axis = 1")
            if op == "%b_A_38":
                line = line.replace("tensor<16x1x1xi1>", "tensor<16x1xi1>")
            if op == "%b_A_36":
                # Removing the middle axis leaves the original leading broadcast axis.
                self.assertIn("axis = 0", line)
            line = line.replace("tensor<16x512x", "tensor<16x16x").replace("tensor<512x", "tensor<16x")
            line = line.replace("tensor<16x32x", "tensor<16x").replace("tensor<32x", "tensor<")
            line = line.replace("tensor<1x32x", "tensor<1x")
            restored.append(line)
        self.assertEqual("\n".join(restored).strip(), original.strip())

    def test_intra_chunk_kernels_only_expand_independent_columns(self):
        ranges = {"fl056": 77, "fl058": 100, "fl088": 77, "fl091": 106}
        for name in ("gc055", "gc052", "gc049", "gc054", *ranges):
            with self.subTest(case=name):
                p = case_path(name)
                original = (p / "f1.ttir").read_text("utf-8")
                merged = (p / "merged.ttir").read_text("utf-8")
                mapping = (
                    "%mergedx = tt.get_program_id x : i32\n"
                    "    %factorx = arith.constant 4 : i32\n"
                    "    %0 = arith.muli %mergedx, %factorx : i32"
                )
                self.assertEqual(merged.count(mapping), 1)
                text = merged.replace(mapping, "%0 = tt.get_program_id x : i32")
                text, edits = re.subn(r"(tensor<(?:16x|1x)?)256x(?=[a-z!])", r"\g<1>64x", text)
                self.assertGreater(edits, 0)
                if name in ranges:
                    self.assertEqual(edits, ranges[name])
                    self.assertEqual(text.count("tt.make_range {end = 256 :"), 1)
                    text = text.replace("tt.make_range {end = 256 :", "tt.make_range {end = 64 :")
                self.assertEqual(text, original)

    def test_state_and_value_tiles_round_trip(self):
        for name, pid, axis, width, edits in (
            ("gc047", "1", "y", 64, 13),
            ("gc086", "0", "x", 64, 71),
            ("fl103", "pid", "x", 32, 49),
        ):
            with self.subTest(case=name):
                p = case_path(name)
                original = (p / "f1.ttir").read_text("utf-8")
                merged = (p / "merged.ttir").read_text("utf-8")
                physical, factor = ("physical", "extent") if axis == "x" else ("mergedy", "factory")
                mapping = (
                    f"%{physical} = tt.get_program_id {axis} : i32\n"
                    f"    %{factor} = arith.constant {256 // width} : i32\n"
                    f"    %{pid} = arith.muli %{physical}, %{factor} : i32"
                )
                self.assertEqual(merged.count(mapping), 1)
                text = merged.replace(mapping, f"%{pid} = tt.get_program_id {axis} : i32")
                pattern = r"(tensor<(?:8x|1x)?)256x(?=[a-z!])" if axis == "x" else r"(tensor<(?:16x|64x))256x"
                text, count = re.subn(pattern, rf"\g<1>{width}x", text)
                self.assertEqual(count, edits)
                if axis == "x":
                    self.assertEqual(text.count("tt.make_range {end = 256 :"), 1)
                    text = text.replace("tt.make_range {end = 256 :", f"tt.make_range {{end = {width} :")
                self.assertEqual(text, original)

    def test_abc_six_blocks(self):
        for name, axis, pid in (("gc044", "y", "1"), ("gc046", "x", "0")):
            with self.subTest(case=name):
                p = case_path(name)
                merged = (p / "merged.ttir").read_text("utf-8")
                m = (
                    f"%merged{axis} = tt.get_program_id {axis} : i32\n"
                    f"    %factor{axis} = arith.constant 6 : i32\n"
                    f"    %{pid} = arith.muli %merged{axis}, %factor{axis} : i32"
                )
                text = merged.replace(m, f"%{pid} = tt.get_program_id {axis} : i32")
                pattern = r"(tensor<)384x(?=16x|64x)" if name == "gc044" else r"(tensor<(?:16x|64x))384x"
                text, count = re.subn(pattern, r"\g<1>64x", text)
                self.assertEqual(count, 13)
                self.assertEqual(text, (p / "f1.ttir").read_text("utf-8"))

    def test_delta_rule_keeps_head_boundaries(self):
        p = case_path("gc071")
        s = (p / "merged.ttir").read_text("utf-8")
        self.assertIn("%lpPid = tt.get_program_id z : i32", s)
        self.assertIn("%lpFactor = arith.constant 16 : i32", s)
        self.assertIn("%lpBase = arith.muli %lpPid, %lpFactor", s)
        self.assertIn("%lpOffsets = tt.make_range {end = 16 : i32", s)
        before, after = s.split("gpu.barrier")
        self.assertEqual([before.count("tt.store "), after.count("tt.store ")], [4, 2])
        self.assertEqual([before.count("scf.for "), after.count("scf.for ")], [1, 1])
        axes = [int(axis) for _, axis, _, _ in REDUCTION.findall(s)]
        self.assertEqual(axes, [2, 1, 1, 2, 2])
        for line in s.splitlines():
            if "tt.store " in line:
                self.assertIn("tensor<16x", line)

    def test_embedding_columns_keep_the_logical_grid(self):
        for name in ("lk001_4", "lk002_4"):
            with self.subTest(case=name):
                p = case_path(name)
                text = (p / "merged.ttir").read_text("utf-8")
                text = text.replace(
                    "%pack = arith.constant 8 : i32\n"
                    "    %physical = tt.get_program_id x : i32\n"
                    "    %pid = arith.muli %physical, %pack : i32",
                    "%pid = tt.get_program_id x : i32",
                ).replace(
                    "%physicalCount = tt.get_num_programs x : i32\n"
                    "    %num_progs = arith.muli %physicalCount, %pack : i32",
                    "%num_progs = tt.get_num_programs x : i32",
                )
                text = text.replace("tt.make_range {end = 1024 :", "tt.make_range {end = 128 :")
                text = re.sub(r"(tensor<(?:1x|2x)?)1024x", r"\g<1>128x", text)
                self.assertEqual(text, (p / "f1.ttir").read_text("utf-8"))

    def test_rms_forward_only_expands_rows(self):
        p = case_path("lk015_0")
        original = (p / "f1.ttir").read_text("utf-8")
        merged = (p / "merged.ttir").read_text("utf-8")
        text = merged.replace(
            "%logicalFactor = arith.constant 4 : i32\n"
            "    %physicalPid = tt.get_program_id x : i32\n"
            "    %pid = arith.muli %physicalPid, %logicalFactor : i32",
            "%pid = tt.get_program_id x : i32",
        ).replace(
            "%physicalGrid = tt.get_num_programs x : i32\n"
            "    %num_progs = arith.muli %physicalGrid, %logicalFactor : i32",
            "%num_progs = tt.get_num_programs x : i32",
        )
        self.assertEqual(text.count("tensor<8x"), 56)
        text = text.replace("tensor<8x", "tensor<2x").replace("tt.make_range {end = 8 :", "tt.make_range {end = 2 :")
        self.assertEqual(text, original)

    def test_ungated_norm_keeps_original_row_expression(self):
        path = case_path("vl024")
        original = (path / "f1.ttir").read_text("utf-8")
        merged = (path / "merged.ttir").read_text("utf-8")
        restored = merged.replace(
            "%physical = tt.get_program_id x : i32\n"
            "    %extent = arith.constant 16 : i32\n"
            "    %pid_m = arith.muli %physical, %extent : i32",
            "%pid_m = tt.get_program_id x : i32",
        ).replace("tensor<1024x", "tensor<64x").replace("end = 1024 :", "end = 64 :")
        self.assertEqual(restored, original)

    def test_oja_heads_keep_each_state_separate(self):
        path = case_path("gc080")
        original = (path / "f1.ttir").read_text("utf-8")
        merged = (path / "merged.ttir").read_text("utf-8")
        for statement in (
            "%lpPid = tt.get_program_id y : i32",
            "%lpFactor = arith.constant 8 : i32",
            "%lpBase = arith.muli %lpPid, %lpFactor : i32",
            "%lpOffsets = tt.make_range {end = 8 : i32, start = 0 : i32}",
            "%lp1 = tt.splat %lpBase : i32 -> tensor<8xi32>",
            "%1 = arith.addi %lp1, %lpOffsets : tensor<8xi32>",
            "scf.for %_ = %c0_i32 to %T step %c1_i32",
        ):
            self.assertIn(statement, merged)
        for ir, axes in ((original, [1, 0]), (merged, [2, 1])):
            self.assertEqual([int(m[2]) for m in REDUCTION.finditer(ir)], axes)
            self.assertEqual(ir.count("tt.store "), 2)
        self.assertRegex(merged, r"tt.store %p_o_45, %5, %\w+ : tensor<8x8x!tt.ptr<bf16>>")
        self.assertRegex(merged, r"tt.store %p_ht_39, %b_h_35#6, %\w+ : tensor<8x8x8x!tt.ptr<f32>>")

    def test_norm_tail_replays_the_entire_original_body(self):
        for name in ("lk010_0", "lk034_0", "lk053_2", "lk061_1"):
            with self.subTest(case=name):
                p = case_path(name)
                raw = (p / "f1.ttir").read_text("utf-8")
                merged = (p / "merged.ttir").read_text("utf-8")
                body = raw.split("tt.func public ", 1)[1].split("\n", 1)[1].split("tt.return", 1)[0].strip()
                self.assertEqual(body.count("tt.get_program_id x"), 1)
                expected = body.replace("tt.get_program_id x", "arith.addi %base, %lane")
                self.assertIn("%stop = arith.muli %upper, %lpSpan", merged)
                self.assertIn("%whole = arith.cmpi sle, %stop, %rows", merged)
                tail = merged.split("} else {", 1)[1].split("tt.return", 1)[0].strip()
                self.assertEqual(tail.splitlines()[0], "scf.for %lane = %zero to %factor step %one : i32 {")
                self.assertEqual("\n".join(tail.splitlines()[1:-2]).strip(), expected)

    def test_value_groups_keep_each_original_reduction(self):
        for name, factor in (("fl031", 4), ("fl025", 3)):
            with self.subTest(case=name):
                p = case_path(name)
                args = json.loads((p / "spec.json").read_bytes())["args"]
                self.assertEqual(args["V"], factor * args["BV"])
                raw = (p / "f1.ttir").read_text("utf-8")
                merged = (p / "merged.ttir").read_text("utf-8")
                self.assertIn(f"arith.constant {factor} : i32", merged)
                if name == "fl025":
                    for ir, size in ((raw, args["BV"]), (merged, args["V"])):
                        dots = [line for line in ir.splitlines() if "tt.dot " in line]
                        self.assertEqual(len(dots), 3)
                        self.assertIn(f"tensor<128x{size}xf16>", dots[0])
                        self.assertIn("tensor<128x16xf16>", dots[1])
                        self.assertIn(f"tensor<16x{size}xf16>", dots[2])
                else:
                    for ir, size in ((raw, args["BV"]), (merged, args["V"])):
                        self.assertIn(f"tt.make_range {{end = {size} : i32", ir)
                        self.assertIn(f"tensor<8x{size}xf32>", ir)
                        self.assertIn("to %T step %c1_i32", ir)

    def test_gsa_state_is_updated_in_place_and_restored(self):
        spec = json.loads((case_path("gc091") / "spec.json").read_bytes())
        self.assertEqual(spec["args"]["NG"], 1)
        self.assertEqual(spec["aliases"], [["hk0", "hkt"], ["hv0", "hvt"]])
        self.assertEqual(set(spec["restore"]), {"hk0", "hv0"})
        self.assertEqual(set(spec["writes"]), {"hk0", "hv0", "o"})
        for src, dst in spec["aliases"]:
            self.assertEqual(spec["args"][src], spec["args"][dst])

    def test_hgrn_uses_the_original_batch_stride(self):
        for name, width in (("fl093", 8), ("fl095", 16)):
            with self.subTest(case=name):
                ir = (case_path(name) / "merged.ttir").read_text("utf-8")
                self.assertIn(f"%batchStride = tt.splat %s_b : i32 -> tensor<{width}xi32>", ir)
                self.assertIn("%carryOffsets = arith.muli %batchRange, %batchStride", ir)

    def test_merged_math(self):
        for record in select("executable"):
            name = record["id"]
            with self.subTest(case=name):
                path = case_path(name)
                before, constants = arithmetic((path / "f1.ttir").read_text("utf-8"))
                after, values = arithmetic((path / "merged.ttir").read_text("utf-8"))
                expected = Counter({op: count * COPIES.get(name, 1) for op, count in before.items()})
                if name in GROUP_CONTROLS:
                    expected[GROUP_CONTROLS[name]] += 1
                if name in {"gc018", "gc019"}:
                    expected["reduce", ((8, "i1"),), ("arith.andi",)] += 1 if name == "gc018" else 3
                if name == "sg027_1024_64_2_8":
                    # Masked-off requests use zero as the tt.load filler.
                    constants.add((("bf16",), "0.000000e+00"))
                self.assertEqual(expected, after)
                self.assertEqual(constants, values)

    def test_lane_axis_is_distinct_from_reduction_axis(self):
        ir = (
            '%r = "tt.reduce"(%x) <{axis = 1 : i32}> ({\n'
            '  ^bb0(%a: f32, %b: f32):\n'
            '  %c = arith.addf %a, %b : f32\n'
            '  tt.reduce.return %c : f32\n'
            '}) : (tensor<8x64xf32>) -> tensor<8xf32>'
        )
        self.assertEqual(arithmetic(ir), arithmetic(ir.replace("8x", "16x")))
        for old, new in (("axis = 1", "axis = 0"), ("arith.addf", "arith.mulf"), ("f32", "bf16")):
            self.assertNotEqual(arithmetic(ir), arithmetic(ir.replace(old, new)))
