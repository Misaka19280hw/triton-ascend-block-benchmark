"""Direct JIT F1, F1 recompile and the exact reviewed TTIR. No candidate generation."""

def compile_inputs(tag, r, info, tensors):
    from triton.compiler.compiler import ASTSource, CompiledKernel, compile as build
    from triton.backends.compiler import GPUTarget
    from triton._C.libtriton import ir
    import triton.language as tl
    import re
    k = getattr(importlib.import_module(cfg['module']), r['symbol'])
    assert list(k.arg_names) == r['order']
    opt = r['opt'].copy()
    arch, a, cap, st = opt.pop('block_compile_context')
    opt.update(rule_mask=262647, block_batching_factor=1, block_batching_axis=-1)
    bound = {n: tensors.get(n, r['args'][n]) for n in r['order']}
    for n, v in bound.items():
        if isinstance(v, str) and v.startswith('triton.language.'):
            key = v.split('.')[-1]
            bound[n] = getattr(tl, {'fp32': 'float32', 'fp16': 'float16', 'bf16': 'bfloat16'}.get(key, key))
    g = r['grid']
    native = k.warmup(**bound, grid=tuple(g), **opt)
    raw = native.asm['ttir']

    def body(ir):
        return [row.rstrip() for row in ir.splitlines() if not row.startswith('#loc')]
    assert body(raw) == body(Path('approved.f1').read_text()), 'F1 changed'
    oldraw = Path('approved.f1').read_text()

    def clean(txt):
        return '\n'.join((re.sub(' loc\\(.*', '', l).strip() for l in txt.splitlines() if l.strip() and (not l.startswith('#loc'))))
    info['same_f1_ir'] = clean(raw) == clean(oldraw)
    info['jit_attrs'] = str(native.src.attrs)
    info['jit_signature'] = str(native.src.signature)
    info['jit_constants'] = str(native.src.constants)
    info['option_check'] = {}
    opts = opt.copy()
    if 'num_warps' in bound:
        opts['num_warps'] = native.metadata.num_warps
    if 'num_stages' in bound:
        opts['num_stages'] = native.metadata.num_stages
    if tag not in ('V04-04', 'V53-02'):
        opts['block_compile_context'] = (arch, a, tuple(cap), st)

    class Input(ASTSource):

        def __init__(self, p):
            super().__init__(k, signature=native.src.signature.copy(), constexprs=native.src.constants.copy(), attrs=native.src.attrs.copy())
            self.p = p
            self.parsed = False

        def hash(self):
            return sha('recheck-' + tag + super().hash() + sha(self.p.read_bytes()))

        def make_ir(self, target, options, codegen_fns, module_map, context):
            mod = ir.parse_mlir_module(str(self.p.resolve()), context)
            mod.context = context
            assert mod.verify()
            self.parsed = True
            return mod
    jobs = {}

    def add(name, text, grid, obj=None):
        p = Path(tag + '.' + name + '.ttir')
        p.write_text(text)
        if not obj:
            src = Input(p)
            obj = build(src, target=GPUTarget('npu', arch, 0), options=opts.copy())
            assert src.parsed
        m = obj.metadata
        assert type(obj) is CompiledKernel and (not getattr(obj, 'block_auto_selection', None))
        assert m.rule_mask == 262647 and m.block_batching_factor == 1 and (m.block_batching_axis == -1)
        assert getattr(m, 'coalesce_factor', 1) in (None, 1)
        assert not any((getattr(m, f, None) for f in ('program_grid_transforms', 'program_grid_mapping_applied', 'row_coalescing_applied', 'block_batching')))
        meta = lambda q: {z: str(getattr(q, z)) for z in q._fields}
        j = meta(native.metadata)
        m1 = meta(m)
        info['option_check'][name] = {z: [j.get(z), m1.get(z)] for z in j.keys() | m1.keys() if j.get(z) != m1.get(z)}
        jobs[name] = (obj, tuple(grid))
        info['compiled'][name] = dict(input=sha(text), ttir=sha(obj.asm['ttir']), binary=sha(obj.asm['npubin']), grid=grid, mask=m.rule_mask)
    add('f1', raw, g, native)
    if not baseline_only:
        add('noop', oldraw, g)
        info['same_f1_bins'] = info['compiled']['f1']['binary'] == info['compiled']['noop']['binary']
        if tag == 'V04-04':
            assert info['same_f1_bins']
        if cfg['arm'] == 'reconstructed':
            src = reconstructed_source(r, native)
            obj = build(src, target=GPUTarget('npu', arch, 0), options=opts.copy())
            add('reconstructed', obj.asm['ttir'], cfg['merged_grid'], obj)
            info['compiled']['reconstructed']['source_sha256'] = cfg['reconstructed_sha256']
        else:
            add(cfg['arm'], Path('approved.merged').read_text(), cfg['merged_grid'])
    return jobs
