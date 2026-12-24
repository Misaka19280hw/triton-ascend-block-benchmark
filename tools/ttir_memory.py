"""Render archived TTIR memory instructions as Triton Python expressions."""
import re


_VALUE = r"%[\w.$-]+(?:#\d+)?"
_OP = re.compile(rf"(?:{_VALUE}\s*=\s*)?tt\.(make_tensor_ptr|addptr|load|store)\s+(.+)")
_BLOCK = re.compile(
    rf"({_VALUE})\s*,\s*\[([^]]+)\]\s*,\s*\[([^]]+)\]\s*,\s*\[([^]]+)\]\s*"
    r"\{\s*order\s*=\s*array<i32:\s*([\d,\s]+)>\s*\}\s*:\s*"
    r"(?:!tt\.ptr)?<tensor<((?:\d+x)+)[\w.]+>>"
)
_ADD = re.compile(rf"({_VALUE})\s*,\s*({_VALUE})\s*:\s*(?:!tt\.ptr|tensor)<.+>,\s*(?:i\d+|tensor<.+>)")
_ACCESS = re.compile(rf"({_VALUE}(?:\s*,\s*{_VALUE})*)(.*?)\s*:\s*((?:!tt\.ptr|tensor)<.+>)")
_ATTR = re.compile(r"(\w+)\s*=\s*(array<i32:[\s\d,]+>|[\w.]+)(?:\s*:\s*i32)?")
_CACHE = {"load": {"ca", "cg", "cv"}, "store": {"wb", "cg", "cs", "wt"}}
_PADDING = {"1": "zero", "2": "nan"}


def _block_ptr(body, ref):
    match = _BLOCK.fullmatch(body)
    if not match:
        raise ValueError(f"invalid tt.make_tensor_ptr: {body}")
    base, shape, strides, offsets, order, dims = match.groups()
    block = tuple(map(int, dims[:-1].split("x")))
    order = tuple(map(int, order.split(",")))
    if sorted(order) != list(range(len(block))):
        raise ValueError(f"invalid order for block {block}: {order}")

    def operands(values):
        items = [s.strip() for s in values.split(",")]
        if len(items) != len(block) or not all(re.fullmatch(_VALUE, x) for x in items):
            raise ValueError(f"invalid operands for block {block}: {values}")
        # Preserve SSA values, including constants. make_block_ptr accepts both
        # constexpr and scalar tensors and widens shape and strides to int64.
        parts = ", ".join(ref(x) for x in items)
        return f"({parts},)" if len(items) == 1 else f"({parts})"

    return (f"tl.make_block_ptr(base={ref(base)}, shape={operands(shape)}, "
            f"strides={operands(strides)}, offsets={operands(offsets)}, "
            f"block_shape={block}, order={order})")


def _options(op, text, rank):
    # Cache and eviction modifiers precede the optional MLIR attribute dictionary.
    attrs = {}
    text = text.strip()
    if "{" in text and text.endswith("}"):
        prefix, _, body = text[:-1].partition("{")
        text = (prefix + " " + body).strip()
    while text:
        pair = _ATTR.match(text)
        if not pair or pair[1] in attrs:
            raise ValueError(f"invalid tt.{op} attributes: {text}")
        attrs[pair[1]] = pair[2]
        text = text[pair.end():].lstrip(" ,\t")

    options = []
    if rank and "boundaryCheck" in attrs:
        array = attrs.pop("boundaryCheck")
        if not array.startswith("array<i32:"):
            raise ValueError(f"invalid boundaryCheck: {array}")
        axes = tuple(map(int, array.removeprefix("array<i32:")[:-1].split(",")))
        if len(set(axes)) != len(axes) or max(axes) >= rank:
            raise ValueError(f"invalid boundary axes for rank {rank}: {axes}")
        options.append(f"boundary_check={axes}")
    if rank and op == "load" and attrs.get("padding") in _PADDING:
        options.append(f"padding_option={_PADDING[attrs.pop('padding')]!r}")
    if "cacheModifier" in attrs:
        cache = attrs.pop("cacheModifier")
        if cache in _CACHE[op]:
            options.append(f"cache_modifier='.{cache}'")
        elif cache != "none":
            raise ValueError(f"invalid tt.{op} cache modifier: {cache}")
    if "evictionPolicy" in attrs:
        policy = attrs.pop("evictionPolicy")
        if policy in ("evict_first", "evict_last"):
            options.append(f"eviction_policy={policy!r}")
        elif policy != "evict_normal":
            raise ValueError(f"invalid eviction policy: {policy}")
    if op == "load" and attrs.get("isVolatile") in ("true", "false"):
        if attrs.pop("isVolatile") == "true":
            options.append("volatile=True")
    if attrs:
        raise ValueError(f"unsupported tt.{op} attributes: {attrs}")
    return options


def memory(line, ref):
    """Return an RHS or a tl.store call. Leave unrelated operations to the caller."""
    match = _OP.fullmatch(line)
    if not match:
        return None
    op, body = match.groups()
    if op == "make_tensor_ptr":
        return _block_ptr(body, ref)
    if op == "addptr":
        add = _ADD.fullmatch(body)
        if not add:
            raise ValueError(f"invalid tt.addptr: {body}")
        return f"({ref(add[1])} + {ref(add[2])})"

    access = _ACCESS.fullmatch(body)
    if not access:
        raise ValueError(f"invalid tt.{op}: {body}")
    values, attrs, pointer = access.groups()
    # Only !tt.ptr<tensor<...>> is a block pointer. tensor<...x!tt.ptr<T>>
    # is a tensor of ordinary addresses and may carry an elementwise mask.
    block = re.match(r"!tt\.ptr<tensor<((?:\d+x)+)", pointer)
    rank = block[1].count("x") if block else 0
    required = 1 if op == "load" else 2
    operands = [s.strip() for s in values.split(",")]
    if not required <= len(operands) <= (required if block else 3):
        raise ValueError(f"invalid tt.{op} operand count: {body}")
    args = [ref(x) for x in operands[:required]]
    args.extend(f"{k}={ref(x)}" for k, x in zip(("mask", "other"), operands[required:]))
    args.extend(_options(op, attrs, rank))
    return f"tl.{op}({', '.join(args)})"
