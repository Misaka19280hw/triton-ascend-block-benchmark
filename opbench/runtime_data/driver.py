"""A5 device health checks and 10 groups of 16 kernel durations per arm."""

def profile(launches):
    import torch_npu.profiler as prof
    from torch_npu.profiler.profiler import analyse
    rng = random.Random(seed)
    order = report['order']
    for i in range(10):
        labels = list(launches)
        rng.shuffle(labels)
        for n in labels:
            arms = report['cases'][n]['arms']
            if cfg['order'] == 'reverse':
                seq = arms if i % 2 == 0 else arms[::-1]
            elif cfg['order'] == 'pairs':
                seq = arms[i // 2 % len(arms):] + arms[:i // 2 % len(arms)]
                if i % 2:
                    seq = seq[::-1]
            else:
                seq = arms[i % len(arms):] + arms[:i % len(arms)]
                if i >= len(arms):
                    seq = seq[::-1]
            for a in seq:
                order.extend([[n, a, i]] * 16)
    trace = out / ('trace' + str(len(report.get('busy_attempts', []))))
    conf = prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level1, l2_cache=False)
    gc.collect()
    torch.npu.synchronize()
    time.sleep(1)
    check_device('pre')
    with prof.profile(activities=[prof.ProfilerActivity.NPU], experimental_config=conf, schedule=lambda _: prof.ProfilerAction.RECORD_AND_SAVE, on_trace_ready=prof.tensorboard_trace_handler(str(trace), analyse_flag=False)):
        for n, a, _ in order:
            launches[n][0](a)
        torch.npu.synchronize()
    time.sleep(4)
    report['quiet'] = check_device('post')
    if not report['quiet']:
        rejected = report.setdefault('busy_attempts', [])
        rejected.append(list(report['samples'][-2:]))
        if len(rejected) < 3:
            report['order'] = []
            dump()
            time.sleep(5)
            return profile(launches)
    last = {n: a for n, a, i in order}
    for n, a in last.items():
        launches[n][1](a)
    analyse(str(trace), max_process_number=1)
    src, = list(trace.rglob('kernel_details.csv'))
    dest = out / 'kernel_details.csv'
    dest.write_bytes(src.read_bytes())
    times = defaultdict(list)
    streams = set()
    ids = []
    with dest.open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
        names = {case['symbol'] for case in report['cases'].values()}
        aliases = {sym[-49:]: sym for sym in names}
        assert len(aliases) == len(names)
        for row in rows:
            if row['Name'] in aliases:
                row['Name'] = aliases[row['Name']]
        extra = [row for row in rows if row['Name'] not in names]
        report['reset_kinds'] = list(set((row['Name'] for row in extra)))
        assert all((row['Name'] in ('aclnnInplaceCopy_TensorMove', 'aclnnInplaceCopy_TensorMoveAiCore_TensorMove') or 'memcpy' in row['Name'].lower() or 'memcpy' in str(row.get('Type', '')).lower() for row in extra)), report['reset_kinds']
        for (n, a, i), row in zip(order, (x for x in rows if x['Name'] in names), strict=True):
            assert row['Name'] == report['cases'][n]['symbol'], (n, row['Name'])
            assert row['Device_id'] == card and row['Accelerator Core'] in ('AI_CORE', 'MIX_AIC', 'AI_VECTOR_CORE')
            blocks = int(row['Block Num'])
            if (n, row['Name']) in {
                ('lk002_4', 'embedding_backward_kernel'),
                ('lk031_0', 'embedding_backward_kernel'),
                ('vl006_56_4096_8', 'token_bin_counts_and_mask_kernel'),
            }:
                # These atomic scatter launches expose the full per-arm grid in CANN.
                assert blocks == math.prod(report['cases'][n]['compiled'][a]['grid'])
            else:
                assert 1 <= blocks <= 56
            ids.append(int(row['Task ID']))
            streams.add(row['Stream ID'])
            val = float(row['Duration(us)'])
            assert math.isfinite(val) and val > 0
            times[n, a, i].append(val)
    assert len(streams) == 1 and (ids == list(range(ids[0], ids[0] + len(ids))) if not cfg.get('restore') else all((b - a == 1 + len(cfg['restore'].get(t[0], [])) for a, b, t in zip(ids, ids[1:], order[1:]))))
    for n in launches:
        x = report['cases'][n]
        x['times'] = {a: [median(times[n, a, i]) for i in range(10)] for a in x['arms']}
        print('MEASURED', n, {a: round(median(t), 3) for a, t in x['times'].items()})
    report.update(csv=sha(dest.read_bytes()), complete=True)
if __name__ == '__main__':
    try:
        check_device('entry')
        import torch, torch_npu
        torch.set_num_threads(1)
        torch.npu.set_device(0)
        assert torch.npu.device_count() == 1 and torch.npu.get_device_name(0) == 'Ascend950PR_9579'
        report.update(arch=torch.npu.get_device_name(0), torch=torch.__version__, torch_npu=torch_npu.__version__)
        from triton._C import libtriton
        assert sha(Path(libtriton.__file__).read_bytes()) == cfg['lib']
        if any(n.startswith('sg045_') for n in names):
            import triton
            cores = triton.runtime.driver.active.utils.get_device_properties(0)['num_vectorcore']
            report['actual_vector_cores'] = int(cores)
            for n in names:
                if n.startswith('sg045_'):
                    spec = read(n + '.json')
                    assert spec['grid'] == [min(spec['args']['batch_size'], cores), 1, 1]
        launches = {}
        calls = report['bundle_calls'] = {'compile_auto_bundle': 0, 'compile_bundle': 0}

        def audit(frame, event, arg):
            if event == 'call' and frame.f_code.co_name in calls and ('triton.backends.ascend' in frame.f_globals.get('__name__', '')):
                calls[frame.f_code.co_name] += 1
        sys.setprofile(audit)
        for n in names:
            try:
                launches[n] = prepare(n)
            except Exception as err:
                if isinstance(err, RuntimeError) and 'ACL' in str(err):
                    raise
                if 'guard changed' in str(err):
                    raise
                report['cases'][n]['error'] = traceback.format_exc()[-1150:]
                print('EXCLUDED', n, str(err)[-175:], flush=True)
            dump()
        sys.setprofile(None)
        assert not any(calls.values())
        if launches:
            if correctness_only:
                report['quiet'] = check_device('post')
                report['complete'] = True
            else:
                profile(launches)
    except Exception:
        report['error'] = traceback.format_exc()[-1300:]
        raise
    finally:
        dump()
