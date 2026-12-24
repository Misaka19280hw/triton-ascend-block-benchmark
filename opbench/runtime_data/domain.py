"""CPU fixture repairs for direct kernel benchmarks, applied once before either arm."""

def correct(n, torch, r, buffers, guard):
    a = r['args']
    out = {}

    def view(k):
        d = a[k]
        slab = buffers[k]
        assert str(slab.dtype) == d['dtype'] and slab.device.type == 'cpu'
        flat = slab[guard:-guard] if guard else slab
        off = int(d.get('storage_offset', 0))
        assert off + sum(((i - 1) * s for i, s in zip(d['shape'], d['stride']))) < flat.numel()
        return flat.as_strided(d['shape'], d['stride'], flat.storage_offset() + off)

    def put(k, x, description):
        v = view(k)
        assert v.shape == x.shape and torch.isfinite(x).all()
        v.copy_(x)
        out[k] = description

    def probabilities(k, log=False):
        x = view(k).float()
        z = x.log_softmax(-1) if log else x.softmax(-1)
        p = z.exp() if log else z
        assert (p >= 0).all() and (p.sum(-1) - 1).abs().max() < 1e-05
        put(k, z, 'log_softmax across last axis' if log else 'softmax across last axis')
    if n == 'lk047':
        ids = view('INPUT_IDS')
        assert ids.min() >= 0 and ids.max() < a['N']
        logits = view('LOGITS')[:, :a['L'], :].float() / a['TEMPERATURE']
        for k in ('OLD_LOGP', 'REF_LOGP'):
            z = logits.clone()
            z.scatter_add_(-1, ids.unsqueeze(-1), view(k).float().unsqueeze(-1))
            v = z.log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
            assert (v <= 0).all()
            put(k, v, 'selected normalized log probability of perturbed policy')
    if n == 'lk049':
        for k in ('X_ptr', 'Y_ptr'):
            probabilities(k, True)
    if n == 'lk050':
        probabilities('y_ptr', True)
        probabilities('gt_ptr', a['log_target'])
    if n == 'lk051':
        probabilities('target_ptr', a['log_target'])
    if n == 'lk067':
        probabilities('y_ptr')
    if n == 'lk069':
        z = view('x_ptr').sort(dim=-1, descending=True).values
        put('sorted_x_ptr', z, 'sorted input descending')
        put('sorted_x_cumsum_ptr', z.cumsum(-1), 'cumulative sum of sorted input')
    if n == 'lk070':
        x = view('o_ptr').float()
        z = x.sort(dim=-1, descending=True).values
        cs = z.cumsum(-1) - 1.0
        rank = torch.arange(1, x.shape[-1] + 1, dtype=z.dtype)
        count = (rank * z > cs).sum(-1, keepdim=True)
        assert (count > 0).all()
        y = (x - cs.gather(-1, count - 1) / count).clamp_min(0.0)
        y = y / y.sum(-1, keepdim=True)
        assert (y.sum(-1) - 1).abs().max() < 1e-05
        put('o_ptr', y, 'normalized sparsemax output')
    if n == 'lk073':
        for k in ('p_ptr', 'q_ptr'):
            probabilities(k)
    if n in ('sg033', 'lk059', 'lk064'):
        x = view('cos_sin_ptr' if n == 'sg033' else 'cos')
        width = x.shape[-1]
        phase = torch.outer(torch.arange(x.shape[-2], dtype=torch.float32), 10000.0 ** (-torch.arange(0, width, 2, dtype=torch.float32) / width))
        if n == 'sg033':
            put('cos_sin_ptr', torch.cat((phase.cos(), phase.sin()), -1), 'RoPE cosine then sine')
        else:
            for k, z in [('cos', phase.cos()), ('sin', phase.sin())]:
                put(k, z.repeat(1, 2).expand_as(x), 'RoPE phase table replicated across halves')
    return out
