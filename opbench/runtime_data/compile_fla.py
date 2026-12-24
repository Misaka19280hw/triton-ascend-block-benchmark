"""Preserve the direct FLA launch and replay the archived JIT specialization."""

def compile_inputs(tag, r, info):
    from triton.compiler.compiler import ASTSource, CompiledKernel, compile as build
    from triton.backends.compiler import GPUTarget
    from triton._C.libtriton import ir
    from triton.backends.ascend.program_grid import DEFAULT_GRAPH_OPTIMIZATION_RULE_MASK
    import triton.language as tl
    k = getattr(importlib.import_module(tag), r['symbol'])
    assert list(k.arg_names) == r['order']
    opt = r['opt'].copy()
    arch, a, cap, st = opt['block_compile_context']
    mask = DEFAULT_GRAPH_OPTIMIZATION_RULE_MASK & ~(1 << 3 | 1 << 9 | 1 << 11)
    opt.update(rule_mask=mask, block_compile_context=(arch, a, tuple(cap), st), block_batching_factor=1, block_batching_axis=-1)

    def compile_one(src):
        obj = build(src, target=GPUTarget('npu', arch, 0), options=opt.copy())
        m = obj.metadata
        assert type(obj) is CompiledKernel and (not getattr(obj, 'block_auto_selection', None))
        assert m.rule_mask == mask and m.block_batching_factor == 1 and (m.block_batching_axis == -1)
        assert getattr(m, 'coalesce_factor', 1) in (None, 1)
        assert not any((getattr(m, f, None) for f in ('program_grid_transforms', 'program_grid_mapping_applied', 'row_coalescing_applied', 'block_batching')))
        return obj

    def base():
        return dict(signature=obj0.src.signature.copy(), constexprs=obj0.src.constants.copy(), attrs=obj0.src.attrs.copy())

    def materialize(v):
        if not isinstance(v, dict):
            return v
        assert v.get('storage_offset', 0) == 0
        dtype = getattr(torch, v['dtype'].split('.')[1])
        return torch.empty_strided(v['shape'], v['stride'], dtype=dtype, device='npu').fill_(0.001)
    bound = {key: materialize(v) for key, v in r['args'].items()}
    obj0 = k[tuple(r['grid'])](**bound, num_warps=opt['num_warps'], num_stages=opt['num_stages'], num_ctas=opt.get('num_ctas', 1), rule_mask=mask, block_batching_factor=1, block_batching_axis=-1)
    torch.npu.synchronize()
    assert obj0.metadata.rule_mask == mask and obj0.metadata.block_batching_factor == 1 and (obj0.metadata.block_batching_axis == -1)
    assert not getattr(obj0, 'block_auto_selection', None) and (not any((getattr(obj0.metadata, f, None) for f in ('program_grid_transforms', 'program_grid_mapping_applied', 'row_coalescing_applied', 'block_batching'))))
    raw = obj0.asm['ttir']

    def body(ir):
        return [row.rstrip() for row in ir.splitlines() if not row.startswith('#loc')]
    assert body(raw) == body(Path('approved.f1').read_text()), 'F1 changed'
    frozen = Path('approved.f1').read_text()
    clean = lambda s: [l.rstrip() for l in s.splitlines() if not l.startswith('#loc')]
    assert clean(raw) == clean(frozen), 'TTIR changed beyond source locations'
    info.update(raw=sha(raw), direct=True, selected=sha(frozen), original_binary=sha(obj0.asm['npubin']))

    class Input(ASTSource):

        def __init__(self, p):
            super().__init__(k, **base())
            self.p = p
            self.parsed = False

        def hash(self):
            return sha('study-' + tag + super().hash() + sha(self.p.read_bytes()))

        def make_ir(self, target, options, codegen_fns, module_map, context):
            mod = ir.parse_mlir_module(str(self.p.resolve()), context)
            mod.context = context
            assert mod.verify()
            self.parsed = True
            return mod
    jobs = {}
    plan = [('f1', raw, r['grid'])]
    if not baseline_only:
        merged = None if cfg['arm'] == 'reconstructed' else Path('approved.merged').read_text()
        plan.append((cfg['arm'], merged, cfg['merged_grid']))
    for name, text, grid in plan:
        p = Path(tag + '.' + name + '.ttir')
        if text is not None:
            p.write_text(text)
        try:
            if name == 'f1':
                obj = obj0
                if not baseline_only:
                    replay = compile_one(Input(p))
                    info['replay_f1'] = sha(replay.asm['npubin'])
                    if cfg['time_noop']:
                        jobs['noop'] = (replay, tuple(grid))
                        info['compiled']['noop'] = dict(input=sha(text), ttir=sha(replay.asm['ttir']), binary=sha(replay.asm['npubin']), grid=grid, mask=mask)
                        Path(tag + '.noop.ttir').write_text(text)
                info['native_attrs'] = str(obj0.src.attrs)
                info['native_sig'] = str(obj0.src.signature)
                info['native_grid'] = tuple(r['grid'])
                info['metadata'] = {f: str(getattr(obj.metadata, f, None)) for f in ['num_warps', 'num_stages', 'num_ctas', 'rule_mask', 'block_batching_axis', 'block_batching_factor', 'enable_auto_blockify', 'tensor_kinds']}
            else:
                if name == 'reconstructed':
                    obj = compile_one(reconstructed_source(r, obj0))
                    text = obj.asm['ttir']
                    p.write_text(text)
                else:
                    x = Input(p)
                    obj = compile_one(x)
                    assert x.parsed
                assert all((str(getattr(obj.metadata, k, None)) == v for k, v in info['metadata'].items()))
            if name != 'f1':
                assert text != raw and math.prod(grid) < math.prod(r['grid'])
            jobs[name] = (obj, tuple(grid))
            info['compiled'][name] = dict(input=sha(text), ttir=sha(obj.asm['ttir']), binary=sha(obj.asm['npubin']), grid=grid, mask=mask)
            if name == 'reconstructed':
                info['compiled'][name]['source_sha256'] = cfg['reconstructed_sha256']
        except Exception:
            info['failures'][name] = traceback.format_exc()[-1250:]
            if name == 'f1':
                raise
    return dict(f1=jobs.pop('f1'), **jobs)
