"""Exercise memory extraction without importing Triton or executing generated code."""
import ast
import re
import unittest
from collections import Counter

from opbench.catalog import ROOT, select
from tools.ttir_memory import memory


def ref(name):
    return name[1:]


class MemoryTests(unittest.TestCase):
    def test_block_pointer(self):
        line = ("%p = tt.make_tensor_ptr %k, [%length, %c64], [%stride, %c1], [%i, %j] "
                "{order = array<i32: 1, 0>} : <tensor<384x64xf16>>")
        names = {"%k": "K", "%length": "length", "%stride": "stride", "%c64": "64",
                 "%c1": "1", "%i": "offset", "%j": "0"}
        self.assertEqual(memory(line, names.__getitem__),
                         "tl.make_block_ptr(base=K, shape=(length, 64), strides=(stride, 1), "
                         "offsets=(offset, 0), block_shape=(384, 64), order=(1, 0))")
        self.assertEqual(memory("%p = tt.make_tensor_ptr %z, [%n], [%s], [%i] "
                                "{order = array<i32: 0>} : <tensor<16xf32>>", ref),
                         "tl.make_block_ptr(base=z, shape=(n,), strides=(s,), offsets=(i,), "
                         "block_shape=(16,), order=(0,))")

    def test_boundaries(self):
        ty = " : !tt.ptr<tensor<4x16xf32>>"
        self.assertEqual(memory("%v = tt.load %p" + ty, ref), "tl.load(p)")
        for code, option in [(1, "zero"), (2, "nan")]:
            line = f"%v = tt.load %p {{boundaryCheck = array<i32: 0, 1>, padding = {code} : i32}}"
            self.assertEqual(memory(line + ty, ref),
                             f"tl.load(p, boundary_check=(0, 1), padding_option='{option}')")
        self.assertEqual(memory("tt.store %p, %v {boundaryCheck = array<i32: 1>}" + ty, ref),
                         "tl.store(p, v, boundary_check=(1,))")

    def test_ordinary_addresses(self):
        ty = " : tensor<4x16x!tt.ptr<f32>>"
        self.assertEqual(memory("%v = tt.load %p, %m" + ty, ref), "tl.load(p, mask=m)")
        self.assertEqual(memory("%v = tt.load %p, %m, %o cacheModifier = ca "
                                "evictionPolicy = evict_first {isVolatile = true}" + ty, ref),
                         "tl.load(p, mask=m, other=o, cache_modifier='.ca', "
                         "eviction_policy='evict_first', volatile=True)")
        self.assertEqual(memory("tt.store %p, %v, %m cacheModifier = cs" + ty, ref),
                         "tl.store(p, v, mask=m, cache_modifier='.cs')")
        self.assertEqual(memory("%v = tt.load %p evictionPolicy = evict_last : !tt.ptr<i32>", ref),
                         "tl.load(p, eviction_policy='evict_last')")
        self.assertEqual(memory("tt.store %p, %v : !tt.ptr<i32>", ref), "tl.store(p, v)")

    def test_addptr(self):
        names = {"%x#5": "ptr", "%c-2_i32": "-2"}
        self.assertEqual(memory("%r = tt.addptr %x#5, %c-2_i32 : !tt.ptr<i32>, i32", names.__getitem__),
                         "(ptr + -2)")
        self.assertEqual(memory("%r = tt.addptr %p, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi64>", ref),
                         "(p + idx)")

    def test_bad_attributes_are_not_dropped(self):
        self.assertIsNone(memory("%v = arith.addi %p, %q : i32", ref))
        for line in (
            "tt.store %p, %v cacheModifier = ca : !tt.ptr<f32>",
            "%x = tt.load %p {unknown = 7 : i32} : !tt.ptr<f32>",
            "%x = tt.load %p {padding = 3 : i32} : !tt.ptr<tensor<4xf32>>",
            "%x = tt.load %p, %m : !tt.ptr<tensor<4xf32>>",
            "tt.store %p, %v {boundaryCheck = array<i32: 0>} : tensor<4x!tt.ptr<f32>>",
            "%p = tt.make_tensor_ptr %a, [%n], [%s], [%i] {order = array<i32: 1>} : <tensor<4xf32>>",
        ):
            with self.subTest(line=line), self.assertRaises(ValueError):
                memory(line, ref)

    def test_retained_operands(self):
        counts = Counter()
        for entry in select("retained"):
            ir = (ROOT / entry["path"] / "merged.ttir").read_text(encoding="utf8")
            for raw in ir.splitlines():
                line = raw.split(" loc(")[0].strip()
                op = re.search(r"\btt\.(make_tensor_ptr|addptr|load|store)\s+", line)
                if not op:
                    continue
                counts[op[1]] += 1
                values = re.findall(r"%[\w.$-]+(?:#\d+)?", line[op.end():])
                names = {x: f"arg{i}" for i, x in enumerate(values)}
                code = memory(line, names.__getitem__)
                ast.parse(code, mode="eval")
                self.assertEqual(re.findall(r"\barg\d+\b", code), [names[x] for x in values], line)
        self.assertEqual(set(counts), {"make_tensor_ptr", "addptr", "load", "store"})
