"""Rebuild measured inputs, validate outputs and prepare the launch callback."""
from v53_reference import cpu_data

def prepare(n):
    m = importlib.import_module(cfg['module'])
    c = m.CONFIG[n]
    r = read(n + '.json')
    assert n == 'V53-02' and tuple(c['grid']) == (96,)
    assert c['options'] == {'multibuffer': False}
    assert c['params'] == dict(logits_stride=1024, topk=1, vocab_size=1024, BLOCK_SIZE=12944, PADDED_TOPK=2)
    assert c['shapes'] == dict(output_ptr=[[96, 1], 'float32', [1, 1]], logits_ptr=[[96, 1024], 'float32', [1024, 1]], topk_ids_ptr=[[96, 1], 'int64', [1, 1]])
    k = getattr(m, m.ORIGINAL_NAME)
    info = report['cases'][n] = dict(symbol=k.__name__, grid=(list(c['grid']) + [1, 1])[:3], compiled={}, failures={}, arms=[], start=time.time(), config=c)
    inputs, expected = cpu_data(n, c, seed)
    slabs = {}
    buffers = {}
    tensors = {}
    guard = 4096
    for nm, (shape, dtype, strides) in c['shapes'].items():
        dt = getattr(torch, dtype)
        size = math.prod(shape)
        cpu = torch.full((size + 2 * guard,), 97, dtype=dt)
        block = cpu[guard:-guard].view(shape)
        assert list(block.stride()) == strides
        if nm in inputs:
            block.copy_(inputs[nm])
        elif dt.is_floating_point:
            block.fill_(float('nan'))
        else:
            block.fill_(-2147483647)
        buffers[nm] = cpu
        slabs[nm] = cpu.npu()
        tensors[nm] = slabs[nm][guard:-guard].view(shape)
    jobs = compile_inputs(n, r, info, tensors)
    values = [tensors.get(key, r['args'][key]) for key in k.arg_names]

    def launch(label):
        obj, g = jobs[label]
        obj[g](*values)

    def digest(t):
        return sha(memoryview(t.contiguous().view(torch.uint8).numpy()))
    initial = {k: digest(t) for k, t in buffers.items()}
    info['initial'] = initial
    saved = {}

    def check(label):
        torch.npu.synchronize()
        seen = {}
        for nm, s in slabs.items():
            u = s.cpu()
            if nm not in expected:
                assert digest(u) == initial[nm], (nm, 'guard changed or input modified')
                continue
            assert torch.equal(u[:guard], buffers[nm][:guard]) and torch.equal(u[-guard:], buffers[nm][-guard:]), (nm, 'guard changed')
            ref = expected[nm]
            data = u[guard:-guard].view_as(ref)
            assert torch.isfinite(data).all()
            assert data.is_floating_point() or not (data == -2147483647).any()
            if label == 'f1' and nm not in saved:
                saved[nm] = data.clone()
            diff = (data.double() - saved[nm].double()).abs()
            metrics = dict(sha=digest(data), equal_f1=digest(data) == digest(saved[nm]), vs_f1_max=diff.max().item(), vs_f1_changed=int((diff != 0).sum()), cpu_max=(data.double() - ref.double()).abs().max().item())
            seen[nm] = metrics
            info.setdefault('validation', {}).setdefault(label, {})[nm] = metrics
            torch.testing.assert_close(data.float(), ref.float(), atol=0.0001, rtol=0.0001)
            torch.testing.assert_close(data, saved[nm], atol=1e-05, rtol=1e-05)
        return seen
    verified = {}
    for a in jobs:
        try:
            for nm in expected:
                slabs[nm].copy_(buffers[nm])
            launch(a)
            verified[a] = check(a)
            for _ in range(3):
                launch(a)
            assert verified[a] == check(a), 'repeat check'
            info['arms'].append(a)
        except AssertionError as e:
            info['failures'][a] = str(e)
            if a == 'f1' or 'guard changed' in str(e):
                raise
    assert set(info['arms']) == set(jobs) and (not info['failures']), info['failures']
    print('READY', n, info['arms'], info.get('same_f1_bins'), flush=True)

    def post(label):
        assert check(label) == verified[label]
    return (launch, post)
