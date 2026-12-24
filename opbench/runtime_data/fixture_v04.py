"""Rebuild measured inputs, validate outputs and prepare the launch callback."""

def prepare(n):
    r = read(n + '.json')
    M, N = (r['args']['M'], r['args']['N'])
    info = report['cases'][n] = dict(symbol='mean_kernel', grid=r['grid'], compiled={}, failures={}, arms=[], checks={}, start=time.time())
    dtype = getattr(torch, r['dtype'])
    tol = {torch.bfloat16: 0.005, torch.float32: 1e-05, torch.float16: 0.001}[dtype]
    guard = 32768
    inp = torch.full((guard * 2 + M * N,), 97.0, dtype=dtype)
    out = torch.full((guard * 2 + M,), 97.0, dtype=dtype)
    x, y = (inp.npu(), out.npu())
    tx = x[guard:-guard].view(M, N, 1)
    ty = y[guard:-guard].view(M, 1)
    assert list(tx.stride()) == [N, 1, 1] and list(ty.stride()) == [1, 1]
    tensors = dict(input_ptr=tx, output_ptr=ty)
    jobs = compile_inputs(n, r, info, tensors)
    args = [tensors.get(k, r['args'][k]) for k in r['order']]

    def launch(arm):
        obj, grid = jobs[arm]
        obj[grid](*args)

    def check():
        torch.npu.synchronize()
        observed = y.cpu()
        assert (observed[:guard] == 97).all() and (observed[-guard:] == 97).all(), 'guard changed'
        assert torch.equal(x.cpu(), inp), 'input/guard changed'
        return observed[guard:-guard]
    for trial in (seed, seed + 1, seed + 2):
        sample = inp[guard:-guard].view(M, N)
        sample.normal_(generator=torch.Generator().manual_seed(trial))
        x.copy_(inp)
        ref = sample.double().mean(dim=1)
        record = info['checks'][trial] = {}
        last = {}
        for arm in jobs:
            if arm in info['failures']:
                continue
            y.copy_(out)
            launch(arm)
            actual = check()
            if arm == 'f1':
                base = actual
            same = torch.equal(actual.view(torch.uint8), base.view(torch.uint8))
            record[arm] = dict(bits=same, error=float((actual.double() - ref).abs().max()), vs_F1=float((actual.double() - base.double()).abs().max()))
            try:
                torch.testing.assert_close(actual.double(), ref, rtol=tol, atol=tol)
                torch.testing.assert_close(actual, base, rtol=tol, atol=tol)
                for _ in range(3):
                    launch(arm)
                assert torch.equal(actual, check()), 'not deterministic'
            except AssertionError as ex:
                if 'guard changed' in str(ex) or arm in ('f1', 'noop'):
                    raise
                info['failures'][arm] = str(ex)
                continue
            last[arm] = actual
    info['arms'] = list(last)
    assert set(info['arms']) == set(jobs) and (not info['failures']), info['failures']

    def post(arm):
        assert torch.equal(check(), last[arm])
    print('CHECK', n, info['arms'], flush=True)
    return (launch, post)
