"""Rebuild measured inputs, validate outputs and prepare the launch callback."""
from reference import REFS, reference, validate

def prepare(n):
    r = read(n + '.json')
    info = report['cases'][n] = dict(symbol=r['symbol'], grid=r['grid'], compiled={}, failures={}, arms=[], ref=r.get('ref'), start=time.time())
    jobs = compile_inputs(n, r, info)
    info['compiled_at'] = time.time()
    assert baseline_only or len(jobs) >= 2, 'no supported pair'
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
        if dtype.is_floating_point:
            values.uniform_(0.016, 0.055, generator=gen)
            if k in ('g', 'gk', 'gv', 'log_g', 'g_gamma', 'g_cumsum', 'g_cum', 'g_cumsum_ptr', 'A_log', 'logits'):
                values.neg_()
            if cfg.get('numeric_lanes'):
                values.uniform_(-0.125, 0.125, generator=gen)
            if n in REFS:
                values.uniform_(-0.75, 0.75, generator=gen)
                if n == 'gc137' and k == 'p':
                    values.copy_(values.view(shape).softmax(-1).flatten())
            if n == 'gc088' and k in ('a', 'b'):
                values.uniform_(-0.002, 0.002, generator=gen)
            if (n, k) in (('gc101', 'w_ptr'), ('gc107', 'w'), ('gc108', 'w')):
                values.neg_()
            if k.lower() in ('rstd', 'invstd', 'rstd_ptr', 'norm', 'rstd_out', 'rstd_in', 'std', 'l', 'denominator'):
                values.add_(1.0)
        elif n in ('fl010', 'fl011') and k in ('res', 'dres'):
            assert total == 4 and dtype == torch.int64 and (r['args']['N'] == 512) and (r['args']['D'] == 128)
            for idx in range(4):
                name = k + '_row_' + str(idx)
                slab = torch.full((512 * 128 + 2 * guard,), pad, dtype=torch.float16)
                slab[guard:-guard].uniform_(0.02, 0.05, generator=gen)
                buffers[name] = slab
                slabs[name] = slab.npu()
                values[idx] = slabs[name][guard:].data_ptr()
                assert int(values[idx]) % 32 == 0
        elif n in ('lk046', 'lk047') and k == 'INPUT_IDS':
            assert r['args']['N'] == 1024 and total == 512
            values.random_(0, 1024, generator=gen)
        elif n in ('lk046', 'lk047') and k in ('MASK', 'COMPLETION_MASK'):
            assert total == 512
            values.fill_(1)
        elif k in r.get('index_values', {}):
            data = r['index_values'][k]
            if isinstance(data, list):
                assert len(data) == total
                values.copy_(torch.tensor(data, dtype=dtype))
            else:
                values.fill_(data)
        else:
            raise ValueError('needs valid integer data: ' + k)
        buffers[k] = x
        buf = slabs[k] = x.npu()
        tensors[k] = buf.as_strided(shape, stride, guard + offset)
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
    numeric = n in REFS
    if numeric:
        references = reference(n, torch, r, buffers, guard)
        info['numeric'] = {}
    for label in jobs:
        try:
            if label != 'f1':
                reset()
            launch(label)
            got = check()
            if label == 'f1':
                baseline = got
                info['outputs'] = got
                if numeric:
                    saved_cpu = {k: slabs[k].cpu() for k in got}
            if numeric:
                assert set(got) == set(references), (list(got), list(references))
                info['numeric'][label] = validate(n, torch, references, slabs, saved_cpu, guard, baseline == got)
            else:
                changed = sorted((k for k in set(got) | set(baseline) if got.get(k) != baseline.get(k)))
                assert baseline == got, ('output bits differ', changed)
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
