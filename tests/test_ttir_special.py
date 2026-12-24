"""Offline checks for TTIR special expression lowering, with no Triton dependency."""
import ast
import re
import unittest
from collections import Counter
from pathlib import Path

from tools.ttir_special import preamble, special


OPS = {"tt.reduce", "tt.scan", "tt.dot", "tt.atomic_rmw", "tt.extern_elementwise",
       "tt.bitcast", "tt.clampf", "tensor.extract", "math.fma"}
ROOT = Path(__file__).resolve().parents[1]


def expressions(path):
    source = path.read_text("utf-8")
    # Keep the reducer's block arguments, including any arguments after nested callsite locations.
    source = re.sub(r" loc\((?:[^()\n]|\((?:[^()\n]|\([^()\n]*\))*\))*\)", "", source)
    lines = iter(row.strip() for row in source.splitlines())
    for row in lines:
        op = re.match(r'%[\w.$-]+ = "?([\w.]+)', row)
        if not op or op[1] not in OPS:
            continue
        if op[1] in ("tt.reduce", "tt.scan"):
            parts = [row]
            for child in lines:
                parts.append(child)
                if child.startswith("}) :"):
                    break
            row = " ".join(parts)
        yield op[1], row


def ref(ssa):
    return "v_" + ssa[1:].replace("#", "_")


def reduce_region(dtype="i1", op="andi", axis=0):
    return (f'%out = "tt.reduce"(%v#1) <{{axis = {axis} : i32}}> ({{ ^lpAll(%a: {dtype}, %b: {dtype}): '
            f'%c = arith.{op} %a, %b : {dtype} tt.reduce.return %c : {dtype} '
            f'}}) : (tensor<16x{dtype}>) -> {dtype}')


class SpecialTests(unittest.TestCase):
    def test_snapshot_expressions(self):
        counts = Counter()
        for path in (ROOT / "operators").rglob("merged.ttir"):
            for sample in (path, path.with_name("f1.ttir")):
                body = []
                for op, line in expressions(sample):
                    rhs = special(line, ref)
                    self.assertIsNotNone(rhs, f"{sample}: {line}")
                    self.assertNotIn("\n", rhs)
                    ast.parse(rhs, mode="eval")
                    counts[op] += 1
                    body.append("    result = " + rhs)
                if body:
                    text = "@triton.jit\ndef example():\n" + "\n".join(body)
                    compile("import triton\nimport triton.language as tl\n" + preamble(text) + text,
                            sample.name, "exec")
        self.assertEqual(set(counts), OPS)

    def test_combiner_types_and_result(self):
        self.assertEqual(special(reduce_region("i32", "maxsi"), ref), "tl.max(v_v_1, axis=0)")
        self.assertEqual(special(reduce_region("bf16", "addf"), ref),
                         "tl.sum(v_v_1, axis=0, dtype=tl.bfloat16)")
        self.assertEqual(special(reduce_region("f32", "addf"), ref), "tl.sum(v_v_1, axis=0)")
        self.assertEqual(special(reduce_region("f32", "maxnumf"), ref), "tl.max(v_v_1, axis=0)")
        for bad in (reduce_region("i32", "andi"), reduce_region("f32", "maximumf"),
                    reduce_region(axis=2), reduce_region().replace("return %c", "return %b"),
                    reduce_region().replace("andi %a, %b", "andi %a, %a")):
            self.assertIsNone(special(bad, ref))

    def test_predicates_keep_i1(self):
        both = special(reduce_region(), ref)
        either = special(reduce_region(op="ori"), ref)
        self.assertEqual(both, "tl.reduce(v_v_1, 0, _ttir_all)")
        self.assertEqual(either, "tl.reduce(v_v_1, 0, _ttir_any)")
        self.assertNotIn("_ttir_any", preamble(both))
        helpers = preamble("\n".join([both, either, both]))
        self.assertEqual(helpers.count("@triton.jit"), 2)
        self.assertIn("return a & b", helpers)
        self.assertIn("return a | b", helpers)

    def test_scan_axis_and_direction(self):
        row = ('%r = "tt.scan"(%a) <{axis = 1 : i32, reverse = false}> ({ ^bb0(%u: f32, %v: f32): '
               '%s = arith.addf %u, %v : f32 tt.scan.return %s : f32 }) : '
               '(tensor<4x8xf32>) -> tensor<4x8xf32>')
        self.assertEqual(special(row, ref), "tl.cumsum(v_a, axis=1, reverse=False)")
        self.assertEqual(special(row.replace("false", "true"), ref), "tl.cumsum(v_a, axis=1, reverse=True)")
        self.assertIsNone(special(row.replace("addf", "mulf"), ref))

    def test_dot_preserves_nonzero_accumulator(self):
        row = "%r = tt.dot %a, %b, %state#0 : tensor<16x32xf32> * tensor<32x64xf32> -> tensor<16x64xf32>"
        self.assertEqual(special(row, ref),
                         'tl.dot(v_a, v_b, acc=v_state_0, input_precision="ieee", out_dtype=tl.float32)')
        self.assertIsNone(special(row.replace("32x64", "16x64"), ref))
        self.assertIsNone(special(row.replace("16x64xf32", "16x64xf16"), ref))

    def test_cann_operations(self):
        row = ('%y = tt.extern_elementwise %x {libname = "", libpath = "", pure = true, '
               'symbol = "__hmf_fast_tanh_fp32"} : (tensor<16xf32>) -> tensor<16xf32>')
        tanh = special(row, ref)
        self.assertEqual(tanh, "_ttir_libdevice.fast_tanhf(v_x)")
        self.assertIsNone(special(row.replace("fast_tanh", "tanh"), ref))
        self.assertIsNone(special(row.replace("true", "false"), ref))
        item = special("%z = tensor.extract %d#0[%slot] : tensor<16xf32>", ref)
        self.assertEqual(item, "_ttir_cann.get_element(v_d_0, (v_slot,))")
        self.assertIn("triton.language.extra.cann.extension", preamble(item))
        self.assertIn("triton.language.extra.cann.libdevice", preamble(tanh))
        self.assertNotIn("libdevice", preamble(item))
        self.assertEqual(preamble("tl.dot(a, b)"), "")

    def test_atomics_and_bitcasts(self):
        row = ("%r = tt.atomic_rmw fadd, acq_rel, gpu, %p, %v, %mask : "
               "(tensor<4x!tt.ptr<f32>>, tensor<4xf32>, tensor<4xi1>) -> tensor<4xf32>")
        self.assertEqual(special(row, ref),
                         'tl.atomic_add(v_p, v_v, mask=v_mask, sem="acq_rel", scope="gpu")')
        self.assertIsNone(special(row.replace("fadd", "add"), ref))
        self.assertIsNone(special(row.replace("gpu", "cta"), ref))
        self.assertEqual(special("%r = tt.bitcast %a : tensor<4xf32> -> tensor<4xi32>", ref),
                         "tl.cast(v_a, tl.int32, bitcast=True)")
        row = "%r = tt.bitcast %a : tensor<4x!tt.ptr<i1>> -> tensor<4x!tt.ptr<i8>>"
        self.assertEqual(special(row, ref), "tl.cast(v_a, tl.pointer_type(tl.int8), bitcast=True)")

    def test_fused_arithmetic(self):
        row = "%r = tt.clampf %x, %low, %high, propagateNan = none : tensor<8xf32>"
        self.assertEqual(special(row, ref),
                         "tl.clamp(v_x, v_low, v_high, propagate_nan=tl.PropagateNan.NONE)")
        self.assertEqual(special("%d = math.fma %x, %y, %z : tensor<32x32xf32>", ref),
                         "tl.fma(v_x, v_y, v_z)")
        self.assertIsNone(special("%d = arith.mulf %a, %b : f32", ref))
        self.assertIsNone(special("tt.return", ref))


if __name__ == "__main__":
    unittest.main()
