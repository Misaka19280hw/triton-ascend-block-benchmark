"""Compile the generated Triton function using the frozen F1 specialization."""

def reconstructed_source(r, native):
    from triton.compiler.compiler import ASTSource
    assert correctness_only and not baseline_only and cfg['arm'] == 'reconstructed'
    source = Path('merged_kernel.py')
    assert sha(source.read_bytes()) == cfg['reconstructed_sha256']
    module = importlib.import_module('merged_kernel')
    assert Path(module.__file__).resolve() == source.resolve()
    fn = getattr(module, r['symbol'])
    assert fn.__name__ == r['symbol'] and list(fn.arg_names) == r['order']
    assert fn is not native.src.fn
    # Compile the Python AST, never the archived merged IR. Keep F1's argument
    # types, constexpr values and alignment assumptions for the fixture ABI.
    return ASTSource(fn, signature=native.src.signature.copy(),
                     constexprs=native.src.constants.copy(), attrs=native.src.attrs.copy())
