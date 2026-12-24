"""Control-flow lowering tests independent of the NPU and the expression emitter."""
import ast
from pathlib import Path
import re
from types import SimpleNamespace
import unittest

from tools.ttir_regions import lower, qualify


def name(token):
    return "v_" + re.sub(r"[^\w]", "_", token[1:])


def executable(body):
    """Use plain Python scalars to test back edges, phi values and control decisions."""
    trace = []

    def loop(start, stop, step, **opts):
        trace.append((start, stop, step, opts))
        return range(start, stop, step)

    def emit(line):
        if line.startswith("record "):
            return [f"log.append({name(line.split()[1])})"]
        result, op, lhs, rhs = line.split()
        return [f"{name(result)} = {name(lhs)} {op} {name(rhs)}"]

    code = lower(body.strip().splitlines(), emit, name, name)
    scope = {"tl": SimpleNamespace(range=loop), "log": trace}
    source = "def run(v_start, v_stop, v_step, v_a, v_b):\n" + "\n".join("    " + s for s in code)
    exec(source, scope)
    return scope["run"], trace


def folded(path):
    """Mirror the caller's region boundary, folding just the two combining ops."""
    raw = (s.split(" loc(")[0].strip() for s in path.read_text(encoding="utf-8").splitlines())
    body = iter(s for s in raw if s and not s.startswith("#loc"))
    next(s for s in body if s.startswith("tt.func public "))
    lines = []
    for s in body:
        if re.search(r'= "tt\.(reduce|scan)"\(', s):
            next(line for line in body if line.startswith("}) :"))
        lines.append(s)
    if lines[-2:] != ["}", "}"]:
        raise ValueError(f"unexpected module boundary in {path}")
    return lines[:-2]


class TestTtirRegions(unittest.TestCase):
    def test_scope_names_preserve_combiner_and_outer_operands(self):
        combine = (
            '({ ^bb0(%a: f32, %b: f32): %z = arith.addf %a, %b : f32 '
            'tt.reduce.return %z : f32 }) : (tensor<16xf32>) -> f32'
        )
        lines = [
            "%loop:2 = scf.for %i = %lo to %hi step %step iter_args(%x = %a, %y = %b) -> (f32, f32) : i32 {",
            "scf.yield %y, %x : f32, f32",
            "}",
            "%res = scf.if %valid -> (f32) {",
            "%x = build %loop#0",
            '%sum = "tt.reduce"(%x) <{axis = 0 : i32}> ' + combine,
            "scf.yield %sum : f32",
            "} else {",
            "%x = build %loop#1",
            '%sum = "tt.reduce"(%x) <{axis = 0 : i32}> ' + combine,
            "scf.yield %sum : f32",
            "}",
            "tt.return %res : f32",
        ]
        renamed = qualify(lines)
        self.assertEqual(renamed[:4], lines[:4])
        self.assertEqual(renamed[4], "%x__r1 = build %loop#0")
        self.assertEqual(renamed[8], "%x__r2 = build %loop#1")
        self.assertEqual(renamed[9], '%sum__r1 = "tt.reduce"(%x__r2) <{axis = 0 : i32}> ' + combine)
        self.assertEqual(renamed[10], "scf.yield %sum__r1 : f32")
        self.assertEqual(renamed[-1], lines[-1])
        self.assertEqual(qualify(renamed), renamed)

    def test_duplicate_carries_and_reserved_suffixes(self):
        body = [
            "%x__r1 = build %input",
            "%first = scf.for %i = %a to %b step %s iter_args(%v = %x__r1) -> (i32) : i32 {",
            "%x = build %v",
            "scf.yield %x : i32",
            "}",
            "%next = scf.for %i = %a to %b step %s iter_args(%v = %first) -> (i32) : i32 {",
            "%x = build %v",
            "scf.yield %x : i32",
            "}",
            "tt.return %next : i32",
        ]
        output = qualify(body)
        self.assertIn("scf.for %i__r1 = %a to %b step %s iter_args(%v__r1 = %first)", output[5])
        self.assertEqual(output[6], "%x__r2 = build %v__r1")
        self.assertEqual(output[7], "scf.yield %x__r2 : i32")

    def test_parallel_carries_and_empty_trip_count(self):
        run, trace = executable("""
            %pair:2 = scf.for %j = %start to %stop step %step iter_args(%x = %a, %y = %b) -> (i64, i64) : i64 {
              record %j
              scf.yield %y, %x : i64, i64
            } {tt.num_stages = 3 : i32}
            tt.return %pair#0, %pair#1 : i64, i64
        """)
        self.assertEqual(run(1, 7, 2, 9, 14), (14, 9))
        self.assertEqual(trace, [(1, 7, 2, {"num_stages": 3}), 1, 3, 5])
        self.assertEqual(run(8, 7, 1, 9, 14), (9, 14))

    def test_nested_results_and_loop_updates(self):
        run, _ = executable("""
            %sum = scf.for %i = %start to %stop step %step iter_args(%total = %a) -> (i32) : i32 {
              %cond < %i %b
              %value:2 = scf.if %cond -> (i32, i32) {
                scf.yield %total, %i : i32, i32
              } else {
                scf.yield %total, %b : i32, i32
              }
              %next + %value#0 %value#1
              scf.yield %next : i32
            }
            tt.return %sum : i32
        """)
        self.assertEqual(run(1, 7, 1, 10, 3), 10 + 1 + 2 + 3 + 3 + 3 + 3)

    def test_effects_and_implicit_yield(self):
        run, log = executable("""
            scf.for %i = %start to %stop step %step : i32 {
              %valid < %i %a
              scf.if %valid {
                record %i
              }
            }
            tt.return
        """)
        self.assertIsNone(run(1, 8, 2, 5, 0))
        self.assertEqual(log, [(1, 8, 2, {}), 1, 3])

    def test_shared_exit_and_forward_label_references(self):
        run, log = executable("""
            cf.cond_br %a, ^bb1, ^bb2
            ^bb1:  // 2 preds: ^bb0, ^bb2
            tt.return
            ^bb2:  // pred: ^bb0
            cf.cond_br %b, ^bb1, ^row36_next
            ^row36_next:
            cf.cond_br %step, ^row36_2, ^row36_1
            ^row36_1:
            record %start
            tt.return
            ^row36_2:
            record %stop
            tt.return
        """)
        for a, b in ((True, False), (False, True)):
            run(7, 8, True, a, b)
        self.assertEqual(log, [])
        run(7, 8, True, False, False)
        run(7, 8, False, False, False)
        self.assertEqual(log, [8, 7])

    def test_reject_lost_results_and_unknown_edges(self):
        bad = [
            ["%r = scf.if %a -> (i32) {", "scf.yield %b : i32", "}"],
            ["scf.for %i = %a to %b step %s : i32 {", "scf.yield %b : i32", "}"],
            ["%r = scf.for %i = %a to %b step %s iter_args(%x = %a) -> (i32) : i32 {", "}"],
            ["cf.cond_br %a, ^ok, ^bad", "^ok:", "tt.return"],
            ["cf.br ^loop", "^loop:", "cf.br ^loop"],
            ["scf.if %a {"],
        ]
        for lines in bad:
            with self.subTest(lines=lines):
                with self.assertRaises(ValueError):
                    lower(lines, lambda s: [], name, name)

    def test_every_archived_merged_body(self):
        root = Path(__file__).resolve().parents[1] / "operators"
        files = list(root.glob("*/*/merged.ttir"))
        self.assertTrue(files)
        for path in files:
            with self.subTest(path=path.parent.name):
                body = qualify(folded(path))
                self.assertEqual(body, qualify(body))
                definitions = [v for s in body for v in re.findall(r"(%[\w.$-]+)(?::\d+)? = ", s)]
                self.assertEqual(len(definitions), len(set(definitions)))
                emitted = []

                def emit(s):
                    emitted.append(s)
                    return ["pass"]

                code = lower(body, emit, name, name)
                tree = ast.parse("def kernel():\n" + "\n".join("    " + s for s in code))
                loops = [n for n in ast.walk(tree) if isinstance(n, ast.For)]
                self.assertEqual(len(loops), sum("scf.for " in s for s in body))
                self.assertEqual(sum(len(n.iter.keywords) for n in loops),
                                 sum("tt.num_stages" in s for s in body))
                self.assertFalse(any(re.search(r"\b(?:cf|scf)\.|^tt\.return|^\^", s) for s in emitted))


if __name__ == "__main__":
    unittest.main()
