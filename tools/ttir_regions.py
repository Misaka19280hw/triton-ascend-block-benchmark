"""Lower the structured regions and acyclic branches in the archived TTIR."""
import re


_NAME = r"%[\w.$-]+"
_VALUE = _NAME + r"(?:#\d+)?"
_RESULTS = rf"(?:(?P<results>{_NAME}(?::\d+)?(?:\s*,\s*{_NAME}(?::\d+)?)*)\s*=\s*)?"
_FOR = re.compile(
    _RESULTS + rf"scf\.for\s+({_NAME})\s*=\s*({_VALUE})\s+to\s+({_VALUE})\s+step\s+({_VALUE})"
    r"(?:\s+iter_args\((.*?)\)\s*->\s*\(.+\))?(?:\s*:\s*(?:i\d+|index))?\s*\{"
)
_IF = re.compile(_RESULTS + rf"scf\.if\s+({_VALUE})(?:\s*->\s*\(.+\))?\s*\{{")
_END = re.compile(r"\}(?:\s*\{\s*tt\.num_stages\s*=\s*(\d+)\s*:\s*i32\s*\})?")
_LABEL = re.compile(r"(\^[\w.$-]+):(?:\s*//.*)?")
_BRANCH = re.compile(rf"cf\.cond_br\s+({_VALUE}),\s*(\^[\w.$-]+),\s*(\^[\w.$-]+)")
_JUMP = re.compile(r"cf\.br\s+(\^[\w.$-]+)")
_LHS = re.compile(rf"{_NAME}(?::\d+)?(?:\s*,\s*{_NAME}(?::\d+)?)*(?=\s*=)")


def qualify(lines):
    """Disambiguate names reused in sibling regions before a global SSA scan.

    Function arguments and unambiguous names keep their spelling. The induction
    variable and iter_args belong to the new body, while the loop results are
    defined in its parent. Folded reduction/scan combiners have their own scope.
    """
    lines = list(lines)
    reserved = set(re.findall(_NAME, "\n".join(lines)))
    used = set()
    scopes = [{}]
    result = []

    def unique(name):
        if name not in used:
            used.add(name)
            return name
        suffix = 1
        while f"{name}__r{suffix}" in reserved:
            suffix += 1
        renamed = f"{name}__r{suffix}"
        reserved.add(renamed)
        return renamed

    for raw in lines:
        line = raw.strip()
        if line.startswith("}"):
            if len(scopes) == 1:
                raise ValueError(f"unmatched region delimiter {line!r}")
            scopes.pop()
            if line == "} else {":
                scopes.append(scopes[-1].copy())
            result.append(line)
            continue

        outer = scopes[-1]
        definitions = {}
        local = {}
        lhs = _LHS.match(line)
        loop = _FOR.fullmatch(line)
        # Only the inputs and results of a folded combiner are visible here.
        prefix, opening, combiner = line.partition("({")

        def replace(match):
            name = match[0]
            if lhs and match.start() < lhs.end():
                definitions[name] = unique(name)
                return definitions[name]
            if loop and re.match(r"\s*=", line[match.end():]):
                local[name] = unique(name)
                return local[name]
            used.add(name)
            return outer.get(name, name)

        result.append(re.sub(_NAME, replace, prefix) + opening + combiner)
        outer.update(definitions)
        if loop or _IF.fullmatch(line):
            scopes.append({**outer, **local})
    if len(scopes) != 1:
        raise ValueError("unterminated TTIR region")
    return result


def _results(text):
    names = []
    for item in text.split(",") if text else ():
        base, _, count = item.strip().partition(":")
        if count:
            names.extend(f"{base}#{i}" for i in range(int(count)))
        else:
            names.append(base)
    return names


def _operands(line, op):
    values = line[len(op):].partition(":")[0].strip()
    tokens = [x.strip() for x in values.split(",")] if values else []
    if any(not re.fullmatch(_VALUE, x) for x in tokens):
        raise ValueError(f"invalid {op} operands in {line}")
    return tokens


def _indent(lines):
    return ["    " + line for line in lines] or ["    pass"]


class _Regions:
    def __init__(self, lines, emit, ref, bind):
        self.lines = iter(lines)
        self.emit = emit
        self.ref = ref
        self.bind = bind

    def assign(self, targets, values):
        if len(targets) != len(values):
            raise ValueError(f"expected {len(targets)} region values, got {len(values)}")
        if not targets:
            return []
        # Read every old value before writing any carry. In particular a yield
        # may permute carries and may refer to more than one result of a loop.
        rhs = ", ".join(self.ref(v) for v in values)
        lhs = ", ".join(self.bind(v) for v in targets)
        return [f"{lhs} = {rhs}"]

    def loop(self, match):
        results, index, start, stop, step, args = match.groups()
        outputs = _results(results)
        params, initial = [], []
        for item in args.split(",") if args else ():
            pair = re.fullmatch(rf"\s*({_NAME})\s*=\s*({_VALUE})\s*", item)
            if not pair:
                raise ValueError(f"invalid iter_args entry {item}")
            params.append(pair[1])
            initial.append(pair[2])
        if len(outputs) != len(params):
            raise ValueError("loop result count differs from iter_args count")
        limits = ", ".join(self.ref(v) for v in (start, stop, step))
        prefix = self.assign(params, initial)
        induction = self.bind(index)
        body, end = self.region(params)
        close = _END.fullmatch(end)
        if not close:
            raise ValueError(f"expected end of scf.for, got {end!r}")
        if close[1]:
            limits += f", num_stages={close[1]}"
        prefix.append(f"for {induction} in tl.range({limits}):")
        return prefix + _indent(body) + self.assign(outputs, params)

    def condition(self, match):
        outputs = _results(match["results"])
        code = [f"if {self.ref(match[2])}:"]
        branch, end = self.region(outputs)
        code.extend(_indent(branch))
        if end == "} else {":
            alternate, end = self.region(outputs)
            code.append("else:")
            code.extend(_indent(alternate))
        elif outputs:
            raise ValueError("scf.if with results requires an else region")
        if end != "}":
            raise ValueError(f"expected end of scf.if, got {end!r}")
        return code

    def region(self, outputs=None):
        code = []
        for line in self.lines:
            if line.startswith("}"):
                if outputs:
                    raise ValueError(f"missing scf.yield for {outputs}")
                return code, line
            if line == "scf.yield" or line.startswith("scf.yield "):
                if outputs is None:
                    raise ValueError("scf.yield outside of an scf region")
                code.extend(self.assign(outputs, _operands(line, "scf.yield")))
                return code, next(self.lines, "")
            if match := _FOR.fullmatch(line):
                code.extend(self.loop(match))
            elif match := _IF.fullmatch(line):
                code.extend(self.condition(match))
            elif line == "tt.return" or line.startswith("tt.return "):
                values = _operands(line, "tt.return")
                code.append("return" + (" " + ", ".join(map(self.ref, values)) if values else ""))
            elif re.match(_RESULTS + r"(?:scf|cf)\.", line) or line.startswith("^"):
                raise ValueError(f"unsupported TTIR control flow {line}")
            else:
                code.extend(self.emit(line))
        return code, ""


def lower(lines, emit, ref, bind):
    """Return unindented function-body lines, with four spaces per nested region.

    The caller folds reduction and scan regions before dispatch. The emit
    callback handles all non-control operations. ref and bind use full TTIR
    names including the leading percent sign and result suffix when present.
    """
    blocks = {None: []}
    current = blocks[None]
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("//"):
            continue
        if label := _LABEL.fullmatch(line):
            if label[1] in blocks:
                raise ValueError(f"duplicate block {label[1]}")
            current = blocks[label[1]] = []
        else:
            current.append(line)

    # A shared early exit can have several incoming edges. Emit each block
    # through the callbacks once, then expand the branch tree at its use sites.
    instructions = {}
    edges = {}
    for label, block in blocks.items():
        last = block[-1] if block else ""
        branch = _BRANCH.fullmatch(last)
        jump = _JUMP.fullmatch(last)
        if branch or jump:
            block.pop()
        code, end = _Regions(block, emit, ref, bind).region()
        if end:
            raise ValueError(f"unmatched region delimiter {end!r}")
        instructions[label] = code
        if branch:
            edges[label] = (ref(branch[1]), branch[2], branch[3])
        elif jump:
            edges[label] = (None, jump[1], None)
        elif len(blocks) > 1 and not re.fullmatch(r"tt\.return(?:\s+.*)?", last):
            raise ValueError(f"missing terminator for block {label}")

    def render(label, active):
        if label in active:
            raise ValueError(f"cyclic cf branch to {label}")
        if label not in instructions:
            raise ValueError(f"unknown block {label}")
        out = instructions[label].copy()
        if label in edges:
            pred, yes, no = edges[label]
            body = render(yes, active | {label})
            if pred is None:
                out.extend(body)
            else:
                out.append(f"if {pred}:")
                out.extend(_indent(body))
                out.append("else:")
                out.extend(_indent(render(no, active | {label})))
        return out

    return render(None, set())
