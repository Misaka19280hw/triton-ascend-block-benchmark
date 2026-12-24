"""Rebuild measured inputs, validate outputs and prepare the launch callback."""
from reference import REFS, reference, validate
from cv20_reference import prepare_cv20, check_cv20
from cv21_reference import initialize_cv21, check_cv21
from cv24_reference import initialize_cv24, check_cv24
from cv25_reference import initialize_cv25, check_cv25
from cv27_reference import initialize_cv27, check_cv27
from oja27_reference import initialize_oja27, check_oja27
from gsa28_reference import initialize_gsa28, check_gsa28
from dqk28_reference import initialize_dqk28, check_dqk28
from simple31_reference import initialize_simple31, check_simple31
from tri_reference34 import initialize_tri34, check_tri34

def chunk_output_reference(torch, args, buffers, guard):
    """Independent FP64 reference for the fixed-length IPLR chunk output."""
    batch, tokens, heads, keys = args['q']['shape']
    block = args['BT']
    assert not args['IS_VARLEN'] and tokens % block == 0 and keys <= 256

    def stream(key):
        data = buffers[key][guard:-guard].double()
        return data.reshape(batch, tokens // block, block, heads, -1).transpose(2, 3)

    q, k, beta, v, u = map(stream, ('q', 'k', 'b', 'v', 'u'))
    state = buffers['h'][guard:-guard].double().reshape(batch, tokens // block, heads, keys, args['V'])
    value = q @ state
    value += (q @ k.transpose(-1, -2)).tril() @ v
    value += (q @ beta.transpose(-1, -2)).tril() @ u
    return (value * args['scale']).transpose(2, 3).contiguous().view(-1)


def fused_chunk_reference(torch, args, buffers, guard):
    """FP64 check for FLA's fixed-length kernel, with the preprocessed gate."""
    batch, tokens, heads, keys = args['q']['shape']
    block = args['BT']
    assert tokens % block == 0 and args['USE_G'] and args['BK'] == keys
    assert not any(args[k] for k in ('USE_G_GAMMA', 'USE_INITIAL_STATE', 'STORE_FINAL_STATE', 'IS_VARLEN'))

    def chunks(key):
        data = buffers[key][guard:-guard].double()
        return data.reshape(batch, tokens // block, block, heads, -1).transpose(2, 3)

    q, k, v, gate = map(chunks, ('q', 'k', 'v', 'g'))
    state = torch.zeros(batch, heads, keys, args['V'], dtype=torch.float64)
    outputs = []
    for i in range(tokens // block):
        query, key, value, g = q[:, i] * args['scale'], k[:, i], v[:, i], gate[:, i]
        scores = (query @ key.transpose(-1, -2)) * torch.exp2(g - g.transpose(-1, -2)).tril()
        outputs.append((scores @ value + (query @ state) * torch.exp2(g)).transpose(1, 2))
        last = g[:, :, -1:]
        state = state * torch.exp2(last) + key.transpose(-1, -2) @ (value * torch.exp2(last - g))
    return torch.cat(outputs, dim=1).contiguous().view(-1)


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
    # Snapshot the inter-chunk prefix values before each in-place suffix sum.
    refs27 = initialize_cv27(n, torch, r['args'], buffers, slabs, guard)
    if n == 'gc054':
        assert cfg.get('restore', {}).get(n) == ['doo']
    refs_oja27 = initialize_oja27(n, torch, r['args'], buffers, slabs, guard)
    if refs_oja27 is not None:
        assert cfg.get('restore', {}).get(n, []) == (['o'] if n == 'fl056' else [])
    refs_tri34 = initialize_tri34(n, torch, r['args'], buffers, slabs, guard)
    if refs_tri34 is not None:
        assert not cfg.get('restore', {}).get(n, [])
    refs_simple31 = initialize_simple31(n, torch, r['args'], buffers, slabs, guard)
    if refs_simple31 is not None:
        assert not cfg.get('restore', {}).get(n, [])
    refs_dqk28 = initialize_dqk28(n, torch, r['args'], buffers, slabs, guard)
    if refs_dqk28 is not None:
        assert not cfg.get('restore', {}).get(n, [])
    refs_gsa28 = initialize_gsa28(n, torch, r['args'], buffers, slabs, guard)
    if refs_gsa28 is not None:
        assert cfg.get('restore', {}).get(n, []) == (['o'] if n == 'fl088' else ['dv', 'dg'])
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
    refs21 = initialize_cv21(n, torch, r['args'], buffers, slabs, guard)
    refs24 = initialize_cv24(n, torch, r['args'], buffers, slabs, guard)
    refs25 = initialize_cv25(n, torch, r['args'], buffers, slabs, guard)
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
    extra_refs = prepare_cv20(n, torch, r['args'], buffers, guard)
    numeric = n in REFS
    if numeric:
        references = reference(n, torch, r, buffers, guard)
        info['numeric'] = {}
    if n == 'fl072':
        fp64 = chunk_output_reference(torch, r['args'], buffers, guard)
    elif n == 'fl029':
        fp64 = fused_chunk_reference(torch, r['args'], buffers, guard)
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
            if n in ('fl072', 'fl029'):
                assert set(got) == {'o'} and baseline == got
                val = slabs['o'].cpu()[guard:-guard].double()
                torch.testing.assert_close(val, fp64, atol=1.2e-7, rtol=0.002)
                info.setdefault('independent_fp64', {})[label] = dict(
                    count=val.numel(), max_error=float((val - fp64).abs().max()), atol=1.2e-7, rtol=0.002)
            if extra_refs is not None:
                assert set(extra_refs) == set(got) and baseline == got
                check_cv20(n, torch, extra_refs, slabs, guard, info, label)
            if refs21 is not None:
                assert set(got) == set(refs21) and baseline == got
                check_cv21(n, torch, refs21, slabs, guard, info, label)
            if refs24 is not None:
                assert set(got) == set(refs24) and baseline == got
                check_cv24(n, torch, refs24, slabs, guard, info, label)
            if refs25 is not None:
                assert set(got) == set(refs25) and baseline == got
                check_cv25(n, torch, refs25, slabs, guard, info, label)
            if refs27 is not None:
                assert set(got) == set(refs27) and baseline == got
                check_cv27(n, torch, refs27, slabs, guard, info, label)
            if refs_oja27 is not None:
                assert set(got) == set(refs_oja27) and baseline == got
                check_oja27(n, torch, refs_oja27, slabs, guard, info, label)
            if refs_gsa28 is not None:
                assert set(got) == set(refs_gsa28) and baseline == got
                check_gsa28(n, torch, refs_gsa28, slabs, guard, info, label)
            if refs_dqk28 is not None:
                assert set(got) == set(refs_dqk28) and baseline == got
                check_dqk28(n, torch, refs_dqk28, slabs, guard, info, label)
            if refs_tri34 is not None:
                assert set(got) == set(refs_tri34) and baseline == got
                check_tri34(n, torch, refs_tri34, slabs, guard, info, label, r['args'])
            if refs_simple31 is not None:
                assert set(got) == set(refs_simple31) and baseline == got
                check_simple31(n, torch, refs_simple31, slabs, guard, info, label)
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
