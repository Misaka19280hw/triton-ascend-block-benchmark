"""Recreate inputs for Liger's manually grouped TTIR and validate every launch configuration."""


def prepare(n):
    r = read(n + '.json')
    a = r['args']
    symbol = r['symbol']
    info = report['cases'][n] = dict(symbol=symbol, grid=r['grid'], compiled={}, failures={}, arms=[], start=time.time())
    # The original grouped experiment seeded CPU tensors from the full batch tag.
    tags = {
        '_fused_add_rms_norm_forward_kernel_no_tiling': n,
        '_rms_norm_forward_kernel_no_tiling': 'lk015_0',
        '_fused_add_rms_norm_backward_kernel': 'lk034_0',
        '_rms_norm_backward_kernel': 'lk061_1',
        '_layer_norm_backward_kernel': n,
        '_tv_distance_kernel': 'lk026_9',
        'liger_cross_entropy_kernel': 'lk027_0',
        '_triton_rope_npu': n,
        '_triton_qwen2vl_mrope_npu': n,
        'embedding_forward_kernel': 'lk030_0',
        'embedding_backward_kernel': 'lk031_0',
        '_softmax_single_block_forward_kernel': 'lk020_9',
        '_softmax_single_block_backward_kernel': 'lk022_0',
        '_dyt_bwd_kernel': 'lk029_0',
        '_fused_neighborhood_attention_av_kernel': 'lk037_1',
        '_fused_neighborhood_attention_grad_qk_kernel': 'lk038_2',
        '_fused_neighborhood_attention_grad_k_kernel': 'lk039_3',
        '_fused_neighborhood_attention_grad_v_kernel': 'lk040_4',
    }
    tag = tags[symbol]
    if symbol == '_layer_norm_backward_kernel':
        assert tag in ('lk010_0', 'lk053_2')
    if n.startswith(('lk001_', 'lk002_')):
        assert symbol == ('embedding_forward_kernel' if n.startswith('lk001_') else 'embedding_backward_kernel')
        tag = n
    info['input_tag'] = tag
    gen = torch.Generator().manual_seed(seed + sum(map(ord, tag)))
    buffers, slabs, tensors = {}, {}, {}
    guard = 262144
    for k, v in a.items():
        if not isinstance(v, dict):
            continue
        shape, stride = v['shape'], v['stride']
        dtype = getattr(torch, v['dtype'].split('.')[-1])
        assert len(shape) == len(stride) and all(i > 0 and j >= 0 for i, j in zip(shape, stride))
        assert int(v.get('storage_offset', 0)) == 0
        total = 1 + sum((i - 1) * j for i, j in zip(shape, stride))
        assert 0 < total == math.prod(shape)
        x = torch.full((total + 2 * guard,), 97, dtype=dtype)
        values = x[guard:-guard]
        if dtype.is_floating_point:
            # Preserve both random draws to reproduce the exact measured buffers.
            values.uniform_(0.016, 0.055, generator=gen)
            values.uniform_(-0.125, 0.125, generator=gen)
        else:
            ids = r['index_values'][k]
            assert len(ids) == total
            values.copy_(torch.tensor(ids, dtype=dtype))
        buffers[k] = x

    def tensor(k):
        return buffers[k][guard:-guard].view(a[k]['shape'])

    def original(k):
        return tensor(k).double()

    i = int(tag[2:5])
    if i in (20, 22):
        assert (a['n_rows'], a['n_cols'], a['BLOCK_SIZE']) == (56, 32 if i == 20 else 64, 256)
        assert r['grid'] == [56, 1, 1]
    if i in (14, 19):
        assert symbol == ('_triton_rope_npu' if i == 19 else '_triton_qwen2vl_mrope_npu')
        assert r['grid'] == [56, 1, 1] and a['total_rows'] % 56 == 0
        assert not a['BACKWARD_PASS'] and set(cfg['restore'][n]) == {'q_ptr', 'k_ptr'}
        half = a['hd'] // 2
        theta = tensor('cos')[..., :half].clone() * 15
        theta = torch.cat((theta, theta), -1)
        tensor('cos').copy_(theta.cos())
        tensor('sin').copy_(theta.sin())

        def rotation(key):
            vals = original(key)[..., :half]
            if i == 14:
                t = a['mrope_section_t']
                h = t + a['mrope_section_h']
                vals = torch.cat((vals[0, ..., :t], vals[1, ..., t:h], vals[2, ..., h:]), -1)
            return vals.unsqueeze(-2)

        cosine, sine = rotation('cos'), rotation('sin')
        gold = {}
        for key in ('q_ptr', 'k_ptr'):
            left, right = original(key).chunk(2, -1)
            gold[key] = torch.cat((left * cosine - right * sine, right * cosine + left * sine), -1)
    elif i == 20:
        gold = {'Y_ptr': original('X_ptr').softmax(-1)}
    elif i == 22:
        y = tensor('y_ptr')
        y.copy_(y.softmax(-1))
        dy, y = original('dy_ptr'), original('y_ptr')
        gold = {'dx_ptr': y * (dy - (y * dy).sum(-1, keepdim=True))}
    elif i in (10, 34, 53, 61):
        # The wrapper launches one logical PID per row. Parameter gradients
        # are the original private outputs, before any host-side summation.
        assert (a['n_rows'], a['n_cols'], a['BLOCK_SIZE'], a['rows_per_program']) == (56, 64, 64, 1)
        assert r['grid'] == [56, 1, 1]
        assert a['X_ptr']['shape'] == [56, 64] and a['X_ptr']['stride'] == [64, 1]
        x32 = tensor('X_ptr')
        if i in (10, 53):
            mean = x32.mean(-1)
            tensor('Mean_ptr').copy_(mean)
            tensor('RSTD_ptr').copy_(((x32 - mean[:, None]).square().mean(-1) + 1.e-6).rsqrt())
            inv = original('RSTD_ptr')[:, None]
            xhat = (original('X_ptr') - original('Mean_ptr')[:, None]) * inv
            dy = original('DY_ptr')
            wdy = dy * original('W_ptr')
            dx = inv * (wdy - xhat * (wdy * xhat).mean(-1, keepdim=True) - wdy.mean(-1, keepdim=True))
            gold = {'DX_ptr': dx, 'DW_ptr': xhat * dy, 'DB_ptr': dy}
        else:
            assert a['casting_mode'] == 0 and a['offset'] == 0.0
            assert a['has_dS_out'] if i == 34 else a['elementwise_affine']
            if i == 61:
                tensor('dX_ptr').zero_()
            tensor('RSTD_ptr').copy_((x32.square().mean(-1) + 1.e-6).rsqrt())
            x, dy, w = map(original, ('X_ptr', 'dY_ptr', 'W_ptr'))
            inv = original('RSTD_ptr')[:, None]
            wdy = dy * w
            dx = inv * (wdy - x * inv.square() * (wdy * x).mean(-1, keepdim=True))
            if i == 34:
                dx += original('dS_out_ptr')
            gold = {'dX_ptr': dx, 'dW_ptr': dy * (x * inv)}
    elif i == 29:
        # Each logical PID owns one row of parameter gradients in this case.
        # The Python wrapper sums those partials after the measured kernel.
        assert (a['M'], a['N'], a['BLOCK_N']) == (56, 64, 64) and a['HAVE_BETA']
        assert r['grid'] == [1, 56, 1]
        tensor('DA').zero_()
        x, dy, alpha, gamma = map(original, ('X', 'DY', 'Alpha', 'Gamma'))
        t = (x * alpha).tanh()
        local = dy * gamma * (1 - t.square())
        gold = {'DX': alpha * local, 'DA': (x * local).sum(-1, keepdim=True),
                'DG': dy * t, 'DB': dy}
    elif i == 3:
        assert symbol == '_fused_add_rms_norm_forward_kernel_no_tiling'
        assert (a['BLOCK_SIZE_M'], a['BLOCK_SIZE_N']) == (1, 2048)
        assert (a['n_rows'], a['n_cols']) == (112, 1280) and r['grid'] == [112, 1, 1]
        assert a['casting_mode'] == 0 and a['offset'] == 0 and a['eps'] == 1.e-6
        assert a['RSTD_row_stride'] == 1
        for ptr in ('X', 'R', 'Y', 'S'):
            assert a[ptr + '_row_stride'] == a['n_cols']
            assert a[ptr + '_ptr']['shape'] == [a['n_rows'], a['n_cols']]
        assert all(v['dtype'] == 'torch.float32' for v in a.values() if isinstance(v, dict))
        total = original('X_ptr') + original('R_ptr')
        inv = (total.square().mean(-1) + a['eps']).rsqrt()
        gold = {'RSTD_ptr': inv, 'S_ptr': total, 'Y_ptr': total * inv[:, None] * original('W_ptr')}
    elif i == 15:
        assert (a['BLOCK_SIZE_M'], a['BLOCK_SIZE_N']) == (2, 1024)
        assert (a['n_rows'], a['n_cols']) == (224, 640) and r['grid'] == [112, 1, 1]
        assert a['elementwise_affine'] and a['casting_mode'] == 0
        x = original('X_ptr')
        inv = (x.square().mean(-1) + a['eps']).rsqrt()
        gold = {'RSTD_ptr': inv, 'Y_ptr': x * inv[:, None] * (a['offset'] + original('W_ptr'))}
    elif i in (1, 2):
        # Ascend embedding uses the native one-dimensional flattened grid.
        # Keep the original measured fixture label even though the symbol
        # is also used by the generic Liger kernels 030/031.
        m, width = a['n_elements'], a['embedding_dim']
        bm, bn = a['BLOCK_SIZE_M'], a['BLOCK_SIZE_N']
        assert a['NUM_STAGES'] == 3 and bn == 128 and bm == 1 << (m - 1).bit_length()
        tiles = math.ceil(m / bm) * math.ceil(width / bn)
        assert r['grid'] == [min(56, tiles), 1, 1]
        ids = tensor('indices_ptr').long().reshape(-1)
        table = 'embeddings_ptr' if i == 1 else 'grad_weight_ptr'
        assert ids.numel() == m and tuple(tensor(table).shape) == (m + 128, width)
        assert int(ids.min()) >= 0 and int(ids.max()) < m + 128
        # Zero plus at most two FP32 contributions per destination.
        assert int(torch.bincount(ids).max()) <= 2
        if i == 1:
            assert symbol == 'embedding_forward_kernel'
            assert not cfg.get('restore', {}).get(n, [])
            gold = {'output_ptr': original(table)[ids]}
        else:
            assert symbol == 'embedding_backward_kernel'
            assert cfg['restore'][n] == [table]
            tensor(table).zero_()
            grad = original(table)
            grad.index_add_(0, ids, original('grad_output_ptr'))
            gold = {table: grad}
    elif i in (30, 31):
        ids = tensor('indices_ptr').long()
        table = 'embeddings_ptr' if i == 30 else 'grad_weight_ptr'
        assert ids.unique().numel() == ids.numel()
        assert int(ids.min()) >= 0 and int(ids.max()) < tensor(table).shape[0]
        if i == 30:
            gold = {'output_ptr': original(table)[ids]}
        else:
            tensor(table).zero_()
            grad = original(table)
            grad.index_add_(0, ids, original('grad_output_ptr'))
            gold = {table: grad}
    elif i == 26:
        for k in ('p_ptr', 'q_ptr'):
            t = tensor(k)
            t.copy_(t.softmax(-1))
        tensor('loss_ptr').zero_()
        p, q = original('p_ptr'), original('q_ptr')
        gold = {'loss_ptr': (p - q).abs().sum(-1) / 2,
                'grads_ptr': torch.where(p > q, 0.5, -0.5).double()}
    elif i == 27:
        tensor('loss_ptr').zero_()
        x, y = original('X_ptr'), tensor('Y_ptr').long()
        ignore = y == a['ignore_index']
        assert not a['HAS_GRADIENTS'] and int((~ignore).sum()) == a['n_non_ignore']
        assert ignore.any() and ((y[~ignore] >= 0) & (y[~ignore] < a['n_cols'])).all()
        loss = torch.nn.functional.cross_entropy(x, y, ignore_index=a['ignore_index'], reduction='none')
        expected = x.clone()
        expected[ignore] = 0
        gold = {'X_ptr': expected, 'loss_ptr': loss / a['n_non_ignore']}
    elif i in (37, 40):
        attn = tensor('Attn_ptr')
        attn.copy_(attn.softmax(-1))
        if i == 37:
            gold = {'Out_ptr': original('Attn_ptr') @ original('V_ptr')}
        else:
            gold = {'grad_V_ptr': original('Attn_ptr').transpose(-1, -2) @ original('grad_output_ptr')}
    elif i in (38, 39):
        grad = tensor('grad_attn_ptr')
        grad.sub_(grad.mean(-1, keepdim=True))
        if i == 38:
            gold = {'grad_Q_ptr': (original('grad_attn_ptr') @ original('K_ptr')) * a['scale']}
        else:
            gold = {'grad_K_ptr': (original('grad_attn_ptr').transpose(-1, -2) @ original('Q_ptr')) * a['scale']}
    else:
        raise ValueError(symbol)
    assert set(gold) == set(r['writes'])
    for k, x in buffers.items():
        slab = slabs[k] = x.npu()
        tensors[k] = slab.as_strided(a[k]['shape'], a[k]['stride'], guard)
    jobs = compile_inputs(n, r, info, tensors)
    info['compiled_at'] = time.time()
    vals = [tensors.get(k, a[k]) for k in r['order']]
    snapshots = {k: slabs[k][guard:-guard].clone() for k in cfg.get('restore', {}).get(n, [])}
    info['restore'] = list(snapshots)

    def launch(label):
        for k, saved in snapshots.items():
            slabs[k][guard:-guard].copy_(saved)
        obj, grid = jobs[label]
        obj[grid](*vals)

    def digest(x):
        return sha(memoryview(x.view(torch.uint8).numpy()))

    initial = {k: digest(x) for k, x in buffers.items()}

    def check():
        torch.npu.synchronize()
        got = {}
        for k, x in slabs.items():
            cpu = x.cpu()
            assert torch.equal(cpu[:guard], buffers[k][:guard]) and torch.equal(cpu[-guard:], buffers[k][-guard:]), (k, 'guard changed')
            h = digest(cpu)
            if h != initial[k]:
                assert k in gold and torch.isfinite(cpu).all(), k
                got[k] = h
        assert set(got) == set(gold)
        return got

    refs, saved_f1 = {}, {}
    for label in jobs:
        for k, x in buffers.items():
            slabs[k].copy_(x)
        launch(label)
        got = check()
        if label == 'f1':
            info['outputs'] = got
            saved_f1 = {k: slabs[k].cpu()[guard:-guard] for k in gold}
        exact = got == info['outputs']
        info.setdefault('bitwise', {})[label] = exact
        assert exact, 'different bits from F1'
        details = info.setdefault('independent', {})[label] = {}
        for k, expected in gold.items():
            flat = slabs[k].cpu()[guard:-guard]
            torch.testing.assert_close(flat, saved_f1[k], atol=1.e-5, rtol=1.e-5)
            y = flat.double().reshape_as(expected)
            if i in (1, 2):
                assert torch.equal(y, expected.float().double()), 'embedding differs from rounded FP64'
            torch.testing.assert_close(y, expected, atol=1.e-6, rtol=1.e-5)
            details[k] = dict(max_abs=float((y - expected).abs().max()),
                              max_abs_f1=float((flat - saved_f1[k]).abs().max()))
        refs[label] = got
        for _ in range(3):
            launch(label)
        assert check() == got, 'repeated execution differs'
        info['arms'].append(label)
    assert set(info['arms']) == set(jobs)
    launch('f1')
    assert check() == refs['f1']
    for k, x in buffers.items():
        buffers[k] = torch.cat((x[:guard], x[-guard:]))

    def post(arm):
        assert check() == refs[arm]

    info['validated_at'] = time.time()
    return launch, post
