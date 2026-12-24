"""Translate this benchmark's frozen TTIR subset to plain Triton Python."""
import argparse
import ast
import hashlib
import json
import keyword
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from opbench.catalog import select
from tools.ttir_memory import memory
from tools.ttir_regions import lower, qualify
from tools.ttir_special import special, preamble

TYPES = {"i1": "int1", "i8": "int8", "i32": "int32", "i64": "int64", "f16": "float16",
         "f32": "float32", "bf16": "bfloat16"}
BINARY = {"addi": "+", "subi": "-", "muli": "*", "divsi": "//", "remsi": "%",
          "addf": "+", "subf": "-", "mulf": "*", "divf": "/", "andi": "&", "ori": "|", "xori": "^"}
PRED = {"slt": "<", "sle": "<=", "sgt": ">", "sge": ">=", "eq": "==", "ne": "!=",
        "olt": "<", "ole": "<=", "ogt": ">"}
FUNC = {"math.exp": "exp", "math.exp2": "exp2", "math.log": "log", "math.absf": "abs",
        "math.sqrt": "sqrt", "math.rsqrt": "rsqrt", "arith.maxnumf": "maximum",
        "arith.minnumf": "minimum", "arith.maxsi": "maximum", "arith.minsi": "minimum",
        "arith.select": "where", "tt.join": "join", "tt.split": "split"}
SSA = r"%[\w.$-]+(?:#\d+)?"


def parse(text):
    """The archive uses one public kernel per module and one operation per line."""
    lines = [re.sub(r' loc\((?:[^()]|\([^()]*\))*\)', '', s).partition('//')[0].strip()
             for s in text.splitlines() if not s.lstrip().startswith("#")]
    lines = [s for s in lines if s]
    pos, = [i for i, s in enumerate(lines) if s.startswith("tt.func ")]
    if lines[-2:] != ["}", "}"]:
        raise ValueError("invalid module end")
    result = []
    it = iter(lines[pos+1:-2])
    for line in it:
        if re.search(r'"tt\.(reduce|scan)"\(', line):
            parts = [line]
            while not parts[-1].startswith("})"):
                parts.append(next(it))
            line = " ".join(parts)
        result.append(line)
    return result


def shape(text):
    m = re.search(r"tensor<((?:\d+x)+)", text)
    if not m:
        raise ValueError(f"invalid block type {text}")
    return tuple(map(int, m[1][:-1].split("x")))


def dtype(text):
    key = re.search(r"(i1|i8|i32|i64|bf16|f16|f32)>?$", text)[1]
    return "tl." + TYPES[key]


def constant(text):
    value, ty = text.removeprefix("arith.constant ").split(" : ")
    dims = shape(ty) if ty.startswith("tensor<") else ()
    if value.startswith("dense<"):
        value = value[6:-1]
    if value in ("0xFF800000", "0xFF80", "0xFC00"):
        value = 'float("-inf")'
    elif value == "0x7F800000":
        value = 'float("inf")'
    elif value in ("true", "false"):
        value = value.title()
    elif not re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", value):
        raise ValueError(f"unsupported constant {text}")
    return f"tl.full({dims}, {value}, {dtype(ty)})"


class Emitter:
    def __init__(self, args, params):
        self.names = {"%" + a: a for a in args if a in params}
        self.used = set(args) | {"tl", "triton", "range", "float", "int", "abs", "min", "max", "sum"}

    def bind(self, name):
        if name not in self.names:
            v = name[1:].replace("-", "_neg").replace("#", "_result").replace(".", "_")
            if v[0].isdigit():
                v = "v" + v
            while v in self.used or keyword.iskeyword(v):
                v += "_"
            if not v.isidentifier():
                raise ValueError(f"unsupported identifier {name}")
            self.names[name] = v
            self.used.add(v)
        return self.names[name]

    def ref(self, name):
        return self.names[name]

    def rhs(self, line, expr):
        for handler in (memory, special):
            result = handler(line, self.ref)
            if result is not None:
                return result
        op = expr.split()[0]
        if op == "arith.constant":
            return constant(expr)
        if op in ("tt.get_program_id", "tt.get_num_programs"):
            axis = "xyz".index(expr.split()[1])
            fn = "program_id" if op.endswith("_id") else "num_programs"
            return f"tl.{fn}({axis})"
        if op == "tt.make_range":
            end, start = re.findall(r"(?:end|start) = (\d+)", expr)
            return f"tl.arange({start}, {end})"
        if op == "gpu.barrier":
            return "tl.debug_barrier()"
        args = [self.ref(x) for x in re.findall(SSA, expr.partition(" : ")[0])]
        if op in FUNC:
            return f"tl.{FUNC[op]}({', '.join(args)})"
        if op == "arith.maximumf":
            return f"tl.maximum({args[0]}, {args[1]}, propagate_nan=tl.PropagateNan.ALL)"
        if op.startswith("arith."):
            code = op.split(".")[1]
            if code in BINARY:
                return f"{args[0]} {BINARY[code]} {args[1]}"
            if code in ("cmpi", "cmpf"):
                return f"{args[0]} {PRED[expr.split()[1].rstrip(',')]} {args[1]}"
            if code == "extui" and re.search(r"i32>? to ", expr):
                # Keep zero extension even if the source is a signed offset.
                return f"{args[0]}.to(tl.uint32).to({dtype(expr)})"
            if code in ("extf", "extsi", "extui", "truncf", "trunci", "sitofp", "uitofp"):
                return f"{args[0]}.to({dtype(expr)})"
            if code == "index_cast" and expr.endswith("i32 to index"):
                return args[0]
        if op == "tt.expand_dims":
            axis = re.search(r"axis = (\d+)", expr)[1]
            return f"tl.expand_dims({args[0]}, {axis})"
        if op in ("tt.splat", "tt.broadcast", "tt.reshape"):
            dims = shape(expr.split(" -> ")[-1])
            if op == "tt.reshape":
                reorder = ", can_reorder=True" if "allow_reorder" in expr else ""
                return f"tl.reshape({args[0]}, {dims}{reorder})"
            return f"tl.broadcast_to({args[0]}, {dims})"
        if op == "tt.trans":
            dims = re.search(r"array<i32: ([0-9, ]+)>", expr)[1]
            return f"tl.permute({args[0]}, ({dims}))"
        raise ValueError(f"unhandled instruction {line}")

    def emit(self, line):
        match = re.fullmatch(rf"({SSA}(?::\d+)?(?:, {SSA})*) = (.+)", line)
        if not match:
            return [self.rhs(line, line)]
        lhs, expr = match.groups()
        result = self.rhs(line, expr)
        if ":" in lhs:
            var, count = lhs.split(":")
            names = [f"{var}#{i}" for i in range(int(count))]
        else:
            names = lhs.split(", ")
        return [", ".join(map(self.bind, names)) + " = " + result]


def generate(folder, record):
    """Recover the calling convention from the original Triton function."""
    kernel = record["kernel"]
    raw = (folder / "merged.ttir").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != record["merged"]["sha256"]:
        raise ValueError("TTIR digest mismatch")
    spec = json.loads((folder / "spec.json").read_bytes())
    source = ast.parse((folder / "kernels.py").read_text("utf8"))
    fn, = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == kernel]
    if [arg.arg for arg in fn.args.args] != spec["order"]:
        raise ValueError("argument order changed")
    # All frozen arguments are passed explicitly, including the original defaults.
    decorators = [ast.unparse(x) for x in fn.decorator_list]
    if len(decorators) != 1 or not decorators[0].startswith("triton.jit"):
        raise ValueError(decorators)
    text = raw.decode()
    proto, = [s for s in text.splitlines() if s.lstrip().startswith("tt.func ")]
    params = set(re.findall(r"%(\w+): ", proto))
    emitter = Emitter(spec["order"], params)
    lines = lower(qualify(parse(text)), emitter.emit, emitter.ref, emitter.bind)
    body = "\n".join("    " + line for line in lines)
    args = ",\n".join("    " + ast.unparse(a) for a in fn.args.args)
    intro = preamble(body).strip()
    header = (f'"""Reconstructed from merged.ttir for {record["case"]}.\n\n'
              f'Specialized to spec.json and physical grid {tuple(record["merged_grid"])}.\n'
              'Original source and license information are in kernels.py and NOTICE.\n'
              f'TTIR SHA256 {digest}\n"""\n')
    py = header + "import triton\nimport triton.language as tl\n"
    if intro:
        py += "\n" + intro + "\n"
    py += f"\n\n@{decorators[0]}\ndef {kernel}(\n{args},\n):\n{body}\n"
    compile(py, "merged_kernel.py", "exec")
    return py


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "data/manifest.json").read_bytes())
    records = {r["case"]: r for r in manifest["cases"]}
    done, errors = 0, []
    for entry in select("retained"):
        folder = ROOT / entry["path"]
        path = folder / "merged_kernel.py"
        try:
            content = generate(folder, records[entry["id"]]).encode()
            if args.check:
                if not path.exists() or path.read_bytes() != content:
                    raise ValueError("stale or missing merged_kernel.py")
            else:
                path.write_bytes(content)
            done += 1
        except Exception as exc:
            errors.append(f"{entry['id']}: {type(exc).__name__} {exc}")
    print(f"{done} reconstructed kernels, {len(errors)} errors")
    for message in errors:
        print(message)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
