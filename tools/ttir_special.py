"""Translate the special TTIR expressions present in the Ascend benchmark.

The caller resolves SSA names, removes locations, and joins multi-line regions.
Only recognized forms are translated. In particular the operation *and returned
value* of a reduction must match its scalar combiner.
"""
import re


_SSA = r"%[\w.$-]+(?:#\d+)?"
_DIMS = r"(?:[1-9]\d*x)+"
_TRIPLE = rf"({_SSA}), ({_SSA}), ({_SSA})"
_REGION = re.compile(
    rf'"tt\.(?P<kind>reduce|scan)"\((?P<src>{_SSA})\) '
    r"<\{axis = (?P<axis>\d+) : i32(?:, reverse = (?P<reverse>true|false))?\}> "
    rf"\(\{{ \^[\w.$-]+\((?P<a>{_SSA}): (?P<dtype>\w+), (?P<b>{_SSA}): (?P=dtype)\): "
    rf"(?P<value>{_SSA}) = arith\.(?P<op>\w+) (?P=a), (?P=b) : (?P=dtype) "
    r"tt\.(?P=kind)\.return (?P=value) : (?P=dtype) \}\) : "
    rf"\(tensor<(?P<dims>{_DIMS})(?P=dtype)>\) -> (?P<result>.+)"
)
_BITCASTS = {
    ("f32", "i32"): "tl.int32",
    ("i32", "f32"): "tl.float32",
    ("!tt.ptr<i1>", "!tt.ptr<i8>"): "tl.pointer_type(tl.int8)",
}


def _reduction(rhs, ref):
    match = _REGION.fullmatch(rhs)
    if not match or match["a"] == match["b"]:
        return None
    axis = int(match["axis"])
    dims = match["dims"][:-1].split("x")
    if axis >= len(dims):
        return None
    scan = match["kind"] == "scan"
    if not scan:
        dims.pop(axis)
    dtype = match["dtype"]
    result = "tensor<" + "x".join(dims + [dtype]) + ">" if dims else dtype
    if result != match["result"] or scan != (match["reverse"] is not None):
        return None

    op = match["op"], dtype
    if scan:
        if op == ("addf", "f32"):
            reverse = match["reverse"] == "true"
            return f"tl.cumsum({ref(match['src'])}, axis={axis}, reverse={reverse})"
        return None
    if op in {("addf", "f32"), ("addi", "i32"), ("addf", "bf16")}:
        # The original BF16 accumulator must stay BF16.
        option = ", dtype=tl.bfloat16" if dtype == "bf16" else ""
        return f"tl.sum({ref(match['src'])}, axis={axis}{option})"
    if op in {("maxnumf", "f32"), ("maxsi", "i32")}:
        return f"tl.max({ref(match['src'])}, axis={axis})"
    if op in {("andi", "i1"), ("ori", "i1")}:
        combine = "_ttir_all" if op[0] == "andi" else "_ttir_any"
        return f"tl.reduce({ref(match['src'])}, {axis}, {combine})"
    return None


def special(line, ref):
    """Return a single Triton expression for an assignment, or None if unsupported."""
    assignment = re.fullmatch(rf"{_SSA}\s*=\s*(.+)", line.strip())
    if not assignment:
        return None
    rhs = " ".join(assignment[1].split())
    if rhs.startswith(('"tt.reduce"', '"tt.scan"')):
        return _reduction(rhs, ref)

    if rhs.startswith("tt.dot "):
        # Omitted inputPrecision in TTIR is IEEE. Keep the explicit C input.
        match = re.fullmatch(
            rf"tt\.dot {_TRIPLE}(?:, inputPrecision = (ieee|hf32))? : "
            r"tensor<(?P<m>\d+)x(?P<k>\d+)x(?P<dtype>f16|bf16|f32)> \* "
            r"tensor<(?P=k)x(?P<n>\d+)x(?P=dtype)> -> tensor<(?P=m)x(?P=n)xf32>", rhs)
        if match:
            a, b, acc = map(ref, match.group(1, 2, 3))
            precision = match[4] or "ieee"
            return f'tl.dot({a}, {b}, acc={acc}, input_precision="{precision}", out_dtype=tl.float32)'

    elif rhs.startswith("tt.extern_elementwise "):
        match = re.fullmatch(
            rf'tt\.extern_elementwise ({_SSA}) \{{libname = "", libpath = "", pure = true, '
            rf'symbol = "__hmf_fast_tanh_fp32"\}} : \(tensor<({_DIMS})f32>\) -> tensor<\2f32>', rhs)
        if match:
            return f"_ttir_libdevice.fast_tanhf({ref(match[1])})"

    elif rhs.startswith("tt.atomic_rmw "):
        match = re.fullmatch(
            rf"tt\.atomic_rmw (add|fadd), acq_rel, gpu, {_TRIPLE} : "
            rf"\(tensor<(?P<dims>{_DIMS})!tt.ptr<(?P<dtype>i32|f32)>>, "
            r"tensor<(?P=dims)(?P=dtype)>, tensor<(?P=dims)i1>\) -> tensor<(?P=dims)(?P=dtype)>", rhs)
        if match and (match[1], match["dtype"]) in {("add", "i32"), ("fadd", "f32")}:
            ptr, value, mask = map(ref, match.group(2, 3, 4))
            return f'tl.atomic_add({ptr}, {value}, mask={mask}, sem="acq_rel", scope="gpu")'

    elif rhs.startswith("tt.clampf "):
        match = re.fullmatch(rf"tt\.clampf {_TRIPLE}, propagateNan = (none|all) : (?:tensor<{_DIMS}f32>|f32)", rhs)
        if match:
            x, lo, hi = map(ref, match.group(1, 2, 3))
            return f"tl.clamp({x}, {lo}, {hi}, propagate_nan=tl.PropagateNan.{match[4].upper()})"

    elif rhs.startswith("tt.bitcast "):
        match = re.fullmatch(rf"tt\.bitcast ({_SSA}) : tensor<({_DIMS})(.+)> -> tensor<\2(.+)>", rhs)
        if not match:
            match = re.fullmatch(rf"tt\.bitcast ({_SSA}) : (.+) -> (.+)", rhs)
        if match:
            target = _BITCASTS.get(match.groups()[-2:])
            if target:
                return f"tl.cast({ref(match[1])}, {target}, bitcast=True)"

    elif rhs.startswith("tensor.extract "):
        # Ascend get_element emits the index cast and a tensor.extract.
        match = re.fullmatch(rf"tensor\.extract ({_SSA})\[({_SSA})\] : tensor<\d+x(?:f32|i64)>", rhs)
        if match:
            return f"_ttir_cann.get_element({ref(match[1])}, ({ref(match[2])},))"

    elif rhs.startswith("math.fma "):
        match = re.fullmatch(rf"math\.fma {_TRIPLE} : tensor<{_DIMS}f32>", rhs)
        if match:
            a, b, c = map(ref, match.groups())
            return f"tl.fma({a}, {b}, {c})"
    return None


def preamble(body):
    """Return extra imports and JIT combiners after the caller's triton/tl imports."""
    imports = []
    if "_ttir_cann.get_element(" in body:
        imports.append("import triton.language.extra.cann.extension as _ttir_cann")
    if "_ttir_libdevice.fast_tanhf(" in body:
        imports.append("import triton.language.extra.cann.libdevice as _ttir_libdevice")
    sections = ["\n".join(imports)] if imports else []
    for name, op in (("_ttir_all", "&"), ("_ttir_any", "|")):
        if name in body:
            sections.append(f"@triton.jit\ndef {name}(a, b):\n    return a {op} b")
    return "\n\n\n".join(sections) + ("\n\n\n" if sections else "")
