"""Rebuild measured inputs, validate outputs and prepare the launch callback."""

def prepare(n):
    r = read(n + '.json')
    info = report['cases'][n] = dict(symbol=r['symbol'], grid=r['grid'], compiled={}, failures={}, arms=[], ref=r.get('ref'), start=time.time())
    tensors = {}
    slabs = {}
    buffers = {}
    guard = 262144
    gen = torch.Generator().manual_seed(seed + sum(map(ord, n)))
    pad = 97
    for k, v in r['args'].items():
        if not isinstance(v, dict):
            continue
        dtype = getattr(torch, v['dtype'].split('.')[-1])
        shape = v['shape']
        stride = v['stride']
        assert len(shape) == len(stride) and all((a > 0 and b >= 0 for a, b in zip(shape, stride)))
        total = 1 + sum(((a - 1) * b for a, b in zip(shape, stride)))
        offset = int(v.get('storage_offset', 0))
        assert offset >= 0
        assert 0 < total <= 600000000
        x = torch.full((total + 2 * guard + offset,), pad, dtype=dtype)
        values = x[guard + offset:-guard]
        values.copy_(torch.randn(values.shape, generator=gen))
        buffers[k] = x
        buf = slabs[k] = x.npu()
        tensors[k] = buf.as_strided(shape, stride, guard + offset)
    import triton, inspect
    import triton.language as tl

    def tensor(k):
        return buffers[k][guard:-guard].view(r['args'][k]['shape']).double()
    x = tensor('X_ptr')
    mu = x.mean(-1, keepdim=True)
    inv = ((x - mu).square().mean(-1, keepdim=True) + r['args']['eps']).rsqrt()
    gold = {'Y_ptr': (x - mu) * inv * tensor('W_ptr') + tensor('B_ptr'), 'Mean_ptr': mu.flatten(), 'RSTD_ptr': inv.flatten()}
    jobs = compile_inputs(n, r, info, tensors)
    info['compiled_at'] = time.time()
    values = [tensors.get(k, r['args'][k]) for k in r['order']]
    snapshots = {}
    for k in cfg.get('restore', {}).get(n, []):
        snapshots[k] = slabs[k][guard:-guard].clone()
    info['restore'] = list(snapshots)

    def launch(a):
        for key, saved in snapshots.items():
            slabs[key][guard:-guard].copy_(saved)
        obj, grid = jobs[a]
        obj[grid](*values)

    def digest(t):
        return sha(memoryview(t.view(torch.uint8).numpy()))
    init = {k: digest(x) for k, x in buffers.items()}

    def check():
        torch.npu.synchronize()
        got = {}
        for k, x in slabs.items():
            cpu = x.cpu()
            assert torch.equal(cpu[:guard], buffers[k][:guard]) and torch.equal(cpu[-guard:], buffers[k][-guard:]), (k, 'guard changed')
            h = digest(cpu)
            if h != init[k]:
                if cpu.is_floating_point():
                    for part in cpu.split(1 << 22):
                        assert torch.isfinite(part).all(), (k, 'nonfinite')
                got[k] = h
        assert got, 'no observable output write'
        return got

    def reset():
        for k in slabs:
            slabs[k].copy_(buffers[k])
    baseline = None
    own_ref = {}
    for label in jobs:
        try:
            reset()
            launch(label)
            got = check()
            if label == 'f1':
                baseline = got
                info['outputs'] = got
                assert set(got) == set(r['writes'])
            details = info.setdefault('fp64', {})[label] = {}
            for k, ref in gold.items():
                y = slabs[k].cpu()[guard:-guard].reshape(ref.shape)
                details[k] = dict(max_abs=float((y.double() - ref).abs().max()))
                if y.dtype == torch.bfloat16:
                    torch.testing.assert_close(y.double(), ref, atol=2e-05, rtol=0.004)
                else:
                    torch.testing.assert_close(y.double(), ref, atol=1e-05, rtol=1e-05)
            assert got == baseline, 'different bits from F1'
            own_ref[label] = got
            for _ in range(3):
                launch(label)
            compared = check()
            assert compared == own_ref[label], 'repeated execution differs'
            info['arms'].append(label)
        except AssertionError as e:
            info['failures'][label] = str(e)
            if label == 'f1' or 'guard' in str(e):
                raise
    assert set(info['arms']) == set(jobs) and (not info['failures']), info['failures']
    reset()
    launch('f1')
    assert check() == baseline
    for k, x in buffers.items():
        buffers[k] = torch.cat((x[:guard], x[-guard:]))

    def post(arm):
        assert check() == own_ref[arm]
    info['validated_at'] = time.time()
    print('READY', n, info['arms'], info['symbol'], flush=True)
    return (launch, post)
