"""Rebuild measured inputs, validate outputs and prepare the launch callback."""
from domain import correct

REFS = {'gc100', 'gc133', 'gc113', 'gc114'}
if cfg.get('extra_reference'):
    REFS.update(EXTRA_CHECKS)


def reference(n, torch, r, buffers, guard):
    args = r['args']

    def get(key):
        return buffers[key][guard:-guard].reshape(args[key]['shape'])

    if cfg.get('extra_reference'):
        return reference21(n, torch, args, get)
    if n == 'gc100':
        indices = get('block_indices')
        col = torch.arange(args['NS'])
        selected = (indices.unsqueeze(-1) == col).any(-2)
        causal = col * args['BS'] <= torch.arange(args['T']).view(1, -1, 1, 1)
        return {'block_mask': selected & causal}
    if n == 'gc133':
        lengths = get('cu_seqlens').diff().tolist()
        return {'y': torch.cat([x[-size:] for size, x in zip(lengths, get('x')) if size])}
    if n == 'gc114':
        return {'ox' + k: get('hidden').double() + get('delta').double() * get('ix' + k).double()
                for k in 'rwkvag'}
    if n == 'gc113':
        return {'ghidden': sum(get('dx' + k).double() for k in 'rwkvag'),
                'gx': sum(get('dx' + k).double() * get('ix' + k).double() for k in 'rwkvag')}
    raise KeyError(n)


def validate(n, torch, refs, slabs, gold, guard, same):
    assert same, "output differs from F1"
    outputs = {}
    for name, expected in refs.items():
        actual = slabs[name].cpu()[guard:-guard].reshape(expected.shape)
        if n == 'gc028':
            assert name == 'logits_ptr'
            validate40(torch, actual, expected)
            outputs[name] = dict(numel=actual.numel(), nonzero=actual.count_nonzero().item())
            continue
        if n == 'gc029':
            validate41(torch, name, actual, expected, refs)
            outputs[name] = dict(numel=actual.numel(), nonzero=actual.count_nonzero().item())
            continue
        if n == 'gc020':
            torch.testing.assert_close(actual.double(), expected, atol=1e-9, rtol=1e-5)
        elif n == 'gc092' and name == 'Aqk':
            torch.testing.assert_close(actual.double(), expected, atol=1e-6, rtol=1e-3)
        elif n in ('sg024', 'vl029') and name == 'conv_state_ptr':
            assert torch.equal(actual.float(), expected), 'state differs from exact CPU update'
        elif n in ('sg024', 'vl029') and name == 'x_ptr':
            torch.testing.assert_close(actual.double(), expected, atol=1e-3, rtol=5e-3)
        elif n in ('gc088', 'gc108'):
            if (n == 'gc088' and name == 'dha') or (n == 'gc108' and name in ('dk', 'dk1', 'dv')):
                torch.testing.assert_close(actual.double(), expected, atol=1e-6, rtol=1e-5)
            else:
                torch.testing.assert_close(actual.double(), expected, atol=5e-5, rtol=0.002)
        elif n == 'gc071' and name != 'dh0':
            torch.testing.assert_close(actual.double(), expected, atol=5e-5, rtol=0.002)
        elif n == 'vl024' and name == 'Y':
            torch.testing.assert_close(actual.double(), expected, atol=2e-6, rtol=0.008)
        elif n == 'gc080' and name == 'o':
            torch.testing.assert_close(actual.double(), expected, atol=1e-7, rtol=0.008)
        elif n in ('gc140', 'gc087'):
            torch.testing.assert_close(actual.double(), expected, atol=1e-7, rtol=1e-5)
        elif n in ('sg010', 'vl012'):
            torch.testing.assert_close(actual.double(), expected, atol=5e-6, rtol=1e-5)
        elif n in ('gc080', 'vl024'):
            torch.testing.assert_close(actual.double(), expected, atol=1e-6, rtol=1e-5)
        elif n == 'fl103':
            torch.testing.assert_close(actual.double(), expected, atol=1e-7, rtol=0.001)
        elif n in ('gc018', 'gc019', 'gc023', 'gc038', 'fl023', 'gc064', 'gc066', 'gc068', 'gc101', 'gc102', 'gc086',
                   'gc119', 'gc092', 'fl093', 'fl095', 'fl031', 'gc091', 'fl104', 'gc071'):
            torch.testing.assert_close(actual.double(), expected, atol=1e-6, rtol=1e-5)
        elif n in ('gc113', 'gc114'):
            torch.testing.assert_close(actual.double(), expected, atol=1e-5, rtol=1e-5)
        else:
            assert actual.dtype == expected.dtype and torch.equal(actual, expected)
        outputs[name] = dict(numel=actual.numel(), nonzero=actual.count_nonzero().item())
    return dict(exact=same, outputs=outputs)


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
            assert r['args']['N'] == 256 and total == 1792
            values.random_(0, 256, generator=gen)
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
    import triton, inspect
    import triton.language as tl
    info['domain'] = correct(n, torch, r, buffers, guard) if cfg['domain'] else {}

    def tensor(k):
        return buffers[k][guard:-guard].view(r['args'][k]['shape'])
    if cfg.get('extra_reference'):
        assert n in EXTRA_CHECKS
        prepare21(n, torch, r, tensor)
    if n == 'gc015':
        tensor('dh0').zero_()
    if n in ('gc090', 'gc105'):
        x = tensor('A').reshape(4, 4, 128, 16, 16, 16)
        x.masked_fill_(torch.arange(16).view(16, 1, 1) < torch.arange(16).view(1, 1, 16), 0)
        tensor('A2').zero_()
    if n == 'gc032':
        x = torch.randn((8192, 1024), generator=gen)
        inv = (x.square().sum(1) + r['args']['eps']).rsqrt()
        tensor('y').copy_(x * inv[:, None])
        tensor('rstd').reshape(-1).copy_(inv)
    if n in ('lk011', 'lk054'):
        f = tensor('freqs_complex_ptr')
        phase = torch.outer(torch.arange(128), 10000.0 ** (-torch.arange(0, 64, 2, dtype=torch.float32) / 64))
        f[:, :, 0].copy_(phase.cos())
        f[:, :, 1].copy_(phase.sin())
    if n in ('gc106', 'gc107'):
        tensor('w').copy_(-tensor('w').abs())
    if n == 'gc137':
        tensor('p').copy_(tensor('p').float().softmax(-1))
    if n == 'fl097':
        y = tensor('o')
        g = tensor('g')
        for i in range(1, g.size(1)):
            y[:, i].add_(g[:, i].exp() * y[:, i - 1])
    for left, right in r.get('aliases', []):
        assert r['args'][left] == r['args'][right]
        tensors[right] = tensors[left]
        del buffers[right], slabs[right]
    for k in slabs:
        slabs[k].copy_(buffers[k])
    if n == 'gc028':
        assert cfg['extra_reference'] and cfg['restore'][n] == ['logits_ptr']
        assert tensors['logits_ptr'].data_ptr() == tensors['dlogits_ptr'].data_ptr()
        info['inplace40'] = True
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
                if n == 'gc028' and seed in GRPO_CHECKPOINTS:
                    assert got == {'logits_ptr': GRPO_CHECKPOINTS[seed]}, 'gc028 F1 checkpoint changed'
                    info['matched_checkpoint_seed'] = seed
                if n == 'gc029' and seed in GRPO_FWD_CHECKPOINTS:
                    assert got == GRPO_FWD_CHECKPOINTS[seed], 'gc029 F1 checkpoint changed'
                    info['matched_checkpoint_seed'] = seed
                saved_cpu = {k: slabs[k].cpu() for k in got}
            if numeric:
                assert set(got) == set(references), (list(got), list(references))
                info['numeric'][label] = validate(n, torch, references, slabs, saved_cpu, guard, baseline == got)
            else:
                changed = sorted((k for k in set(got) | set(baseline) if got.get(k) != baseline.get(k)))
                assert set(got) == set(baseline)
                metrics = {}
                for key in changed:
                    val = slabs[key].cpu()[guard:-guard]
                    prior = saved_cpu[key][guard:-guard]
                    assert val.dtype.is_floating_point
                    diff = (val.double() - prior.double()).abs()
                    metrics[key] = dict(max_abs=diff.max().item(), changed=int((val != prior).sum()), max_abs_f1=prior.abs().max().item())
                    info.setdefault('deltas', {})[label] = metrics
                    if val.dtype == torch.bfloat16 and n in ('l2', 'vl015', 'qk4096'):
                        assert (val.view(torch.int16).int() - prior.view(torch.int16).int()).abs().max() <= 1
                    else:
                        torch.testing.assert_close(val, prior, atol=1e-05, rtol=1e-05)
                if n in ('l2', 'vl015', 'qk4096'):
                    a = r['args']
                    if n == 'l2':
                        x = tensor('x').double().reshape(-1, a['D'])
                        gold = {'y': x * (x.square().sum(-1, keepdim=True) + a['eps']).rsqrt()}
                    elif n == 'qk4096':
                        q, k, pe = tensor('fused_ptr').double().split((512, 512, 64), dim=-1)

                        def rms(x, key):
                            norm = x * (x.square().mean(-1, keepdim=True) + a['eps']).rsqrt()
                            return norm * tensor(key + '_rms_w_ptr').double() + tensor(key + '_rms_b_ptr').double()
                        gold = {'q_lora_ptr': rms(q, 'q'), 'k_nope_ptr': rms(k, 'k'), 'k_pe_ptr': pe}
                    else:
                        x = tensor('X').double().reshape(-1, a['N'])
                        mean = x.mean(-1, keepdim=True)
                        x = x - mean
                        inv = (x.square().mean(-1, keepdim=True) + a['eps']).rsqrt()
                        gold = {'Y': x * inv * tensor('W').double() + tensor('B').double(), 'Mean': mean, 'Rstd': inv}
                    details = info.setdefault('fp64', {})[label] = {}
                    for key, z in gold.items():
                        y = slabs[key].cpu()[guard:-guard].reshape(z.shape)
                        details[key] = dict(max_abs=float((y.double() - z).abs().max()))
                        if y.dtype == torch.bfloat16:
                            ulp = (y.view(torch.int16).int() - z.to(y.dtype).view(torch.int16).int()).abs()
                            details[key]['max_ulp'] = int(ulp.max())
                            details[key]['above_one_ulp'] = int((ulp > 1).sum())
                            if (ulp > 1).any():
                                details[key]['max_abs_above_one_ulp'] = float((y.double() - z).abs()[ulp > 1].max())
                            torch.testing.assert_close(y, z.to(y.dtype))
                            if n in ('l2', 'qk4096'):
                                assert ulp.max() <= 1
                        else:
                            torch.testing.assert_close(y.double(), z, atol=1e-05, rtol=1e-05)
                if label == 'f1':
                    assert set(got) == set(r['writes']), (sorted(got), r['writes'])
            if n == 'sg016':

                def fetch(key):
                    return buffers[key][guard:-guard].view(r['args'][key]['shape']).double()
                if n == 'sg016':
                    x = fetch('X')
                    mu = x.mean(1)
                    centered = x - mu[:, None]
                    inv = (centered.square().mean(1) + r['args']['eps']).rsqrt()
                    z = fetch('Z')
                    answer = (centered * inv[:, None] * fetch('W') + fetch('B')) * (z * z.sigmoid())
                    targets = dict(Mean=mu, Rstd=inv, Y=answer)
                else:
                    cos, sin = fetch('cos_sin_ptr').view(256, 1, 64).chunk(2, -1)

                    def rotate(x):
                        a, b = x.chunk(2, -1)
                        return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)
                    targets = {'out_q_ptr': rotate(fetch('query_ptr')), 'out_k_ptr': rotate(fetch('key_ptr'))}
                assert set(targets) == set(got)
                check64 = info.setdefault('independent', {})[label] = {}
                for key, truth in targets.items():
                    val = slabs[key][guard:-guard].cpu().reshape(truth.shape)
                    check64[key] = dict(max_abs=float((truth - val.double()).abs().max()))
                    if val.dtype == torch.bfloat16:
                        ulp = (truth.to(val.dtype).view(torch.int16).int() - val.view(torch.int16).int()).abs()
                        check64[key]['max_ulp'] = int(ulp.max())
                        check64[key]['above_one_ulp'] = int((ulp > 1).sum())
                        check64[key]['indices'] = torch.where((ulp > 1).reshape(-1))[0].tolist()[:40]
                        if label != 'f1':
                            base = saved_cpu[key][guard:-guard].reshape(truth.shape)
                            dist = (base.view(torch.int16).int() - truth.to(val.dtype).view(torch.int16).int()).abs()
                            check64[key]['new_above_one_ulp'] = int(((ulp > 1) & (dist <= 1)).sum())
                            check64[key]['changed_above_one_ulp'] = int(((ulp > 1) & (val != base)).sum())
                        if True:
                            torch.testing.assert_close(val, truth.to(val.dtype))
                            assert ulp.max() <= 1
                    else:
                        tol = 0.0001 if val.dtype == torch.float16 else 1e-05
                        torch.testing.assert_close(val.double(), truth, atol=tol, rtol=tol)
            if n in ('gc039', 'gc041', 'sg029', 'lk011', 'lk054'):
                # Keep an independent CPU check in addition to bitwise F1 parity.
                assert got == baseline
                if n in ('gc039', 'gc041'):
                    x = tensor('x' if n == 'gc039' else 'dy')
                    result = -x.clone()
                    if n == 'gc039':
                        result[:, 1:] = x[:, :-1] - x[:, 1:]
                        targets = {'y': result}
                    else:
                        result[:, :-1] = x[:, 1:] - x[:, :-1]
                        targets = {'dx': result}
                elif n == 'sg029':
                    targets = {'output_ptr': tensor('input1_ptr') * r['args']['factor'] + tensor('input2_ptr')}
                else:
                    real, imag = tensor('freqs_complex_ptr').double()[None, :, None].unbind(-1)
                    imag = imag * r['args']['imag_sign']
                    targets = {}
                    for key in ('q_ptr', 'k_ptr'):
                        x = tensor(key).double()
                        u, v = x[..., ::2], x[..., 1::2]
                        targets[key] = torch.stack((u * real - v * imag, u * imag + v * real), -1).reshape_as(x)
                assert set(got) == set(targets)
                checked = info.setdefault('independent', {})[label] = {}
                for key, truth in targets.items():
                    val = slabs[key][guard:-guard].cpu().reshape_as(truth)
                    checked[key] = dict(max_abs=float((val.double() - truth.double()).abs().max()))
                    if n in ('lk011', 'lk054'):
                        torch.testing.assert_close(val.double(), truth, atol=1e-6, rtol=1e-5)
                    else:
                        torch.testing.assert_close(val, truth, atol=0, rtol=0)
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
