"""Candidate references for FLA launches, activated only by recorded tag.

Run initialize_cv21 before computing buffer digests or starting a launch.
Only fl124 supplies a pre-computed LSE and requires copying one updated slab.
"""


def initialize_cv21(n, torch, args, buffers, slabs, guard):
    if n not in ('fl124', 'fl082', 'fl086', 'fl140', 'fl025'):
        return None
    assert guard > 0 and not args['IS_VARLEN']
    if n == 'fl124':
        refs = prepare_topk(torch, args, buffers, guard)
        slabs['lse'].copy_(buffers['lse'])
        return refs

    batch, tokens, heads, keys = args['s' if n == 'fl140' else 'q']['shape']
    block = args['BT']
    assert tokens % block == 0

    def stream(name):
        data = buffers[name][guard:-guard].double()
        return data.reshape(batch, tokens // block, block, heads, -1).transpose(2, 3)

    def state(name):
        return buffers[name][guard:-guard].double().reshape(
            batch, tokens // block, heads, keys, args['V'])

    def flatten(x):
        return x.transpose(2, 3).contiguous().view(-1)

    if n == 'fl140':
        assert args['HAS_SCALE'] and args['scale'] == 1.4426950216
        data = stream('s')
        prefix = data.cumsum(-2)
        return {'oi': flatten(prefix * args['scale']), 'oe': flatten((prefix - data) * args['scale'])}

    assert not args['STATE_V_FIRST']
    q, g, v = map(stream, ('q', 'g', 'v'))
    if n == 'fl025':
        assert args['USE_G'] and not args['USE_G_GAMMA'] and heads == args['HV']
        causal = torch.exp2(g - g.transpose(-2, -1)).tril()
        attention = (q @ stream('k').transpose(-2, -1)) * causal
        out = ((q @ state('h')) * torch.exp2(g) + attention @ v) * args['scale']
        return {'o': flatten(out)}
    if n == 'fl082':
        assert args['A']['dtype'] == 'torch.float32'
        value = ((q * torch.exp2(g)) @ state('h')) * args['scale'] + stream('A').tril() @ v
        return {'o': flatten(value)}

    k, do, dq0, dk0 = map(stream, ('k', 'do', 'dq', 'dk'))
    h, dh = state('h'), state('dh')
    last = g[..., -1:, :]
    dq = (do @ h.transpose(-1, -2)) * args['scale'] * torch.exp2(g) + dq0
    update = (v @ dh.transpose(-1, -2)) * torch.exp2(last - g)
    dk = update + dk0
    dg_last = (h * dh).sum(-1).unsqueeze(-2) * torch.exp2(last) + (update * k).sum(-2, keepdim=True)
    dg = q * dq - k * dk
    dg = dg - dg.cumsum(-2) + dg.sum(-2, keepdim=True) + dg_last
    return {'dq2': flatten(dq), 'dk2': flatten(dk), 'dg': flatten(dg)}


def check_cv21(n, torch, refs, slabs, guard, info, label):
    if n == 'fl124':
        return check_topk(torch, refs, slabs, guard, info, label)
    stats = info.setdefault('independent_fp64', {})[label] = {}
    for name, target in refs.items():
        actual = slabs[name].cpu()[guard:-guard].double()
        torch.testing.assert_close(actual, target, atol=5e-5, rtol=0.002)
        stats[name] = dict(count=actual.numel(), max_error=(actual - target).abs().max().item(),
                           atol=5e-5, rtol=0.002)


def prepare_topk(torch, args, buffers, guard):
    b, t, g, d = args['q']['shape']
    bs, s = args['BS'], args['S']
    assert (b,t,g,d,bs,s) == (4,512,16,64,32,8)
    assert args['k']['shape'] == [b,t//bs,1,d]
    assert args['H'] == 1 and not args['IS_VARLEN']
    q = buffers['q'][guard:-guard].double().reshape(b,t*g,d)
    k = buffers['k'][guard:-guard].double().reshape(b,t//bs,d)
    scores = ((q * args['scale']) @ k.transpose(-2,-1)).reshape(b,t,g,-1)
    row = torch.arange(t).reshape(1,t,1,1)
    col = torch.arange(t//bs).reshape(1,1,1,-1)
    active = col < (row + 1)//bs
    m = scores.masked_fill(~active, -torch.inf)
    lse = torch.where(active.any(-1), m.logsumexp(-1), 0.)
    buffers['lse'][guard:-guard].copy_(lse.flatten())
    # Use the actual FP32 LSE supplied to both F1 and the merged implementation.
    supplied = buffers['lse'][guard:-guard].double().reshape(b,t,g,1)
    ic = row//bs
    fixed = (col == 0) | (col == ic - 1) | (col == ic)
    ordinary = torch.where(col < ic, (scores - supplied).exp(), 0.)
    scores = torch.where(fixed, 1., ordinary).sum(-2)
    return {'block_indices': scores}


def check_topk(torch, refs, slabs, guard, info, label):
    scores = refs['block_indices']
    b,t,blocks = scores.shape
    ids = slabs['block_indices'].cpu()[guard:-guard].long().reshape(b,t,8)
    ic = torch.arange(t).view(1,t,1) // 32
    assert ((ids >= -1) & (ids <= ic)).all().item()
    assert ((ids >= 0) == (torch.arange(8) <= ic)).all().item()
    ascending = ids.sort(-1).values
    assert not ((ascending[...,1:] == ascending[...,:-1]) & (ascending[...,1:] >= 0)).any().item()
    values = torch.where(ids >= 0,scores.gather(-1, ids.clamp(min=0)),0.)
    target = scores.topk(8).values
    # Equal or numerically indistinguishable scores may choose different IDs.
    # The runner also requires every output ID to match F1 bit-for-bit.
    torch.testing.assert_close(values, target, atol=1e-6, rtol=1e-6)
    info.setdefault('independent_fp64', {})[label] = {
        'block_indices': dict(count=ids.numel(), max_error=(values-target).abs().max().item(),
                              atol=1e-6, rtol=1e-6, metric='ordered top-k scores')}
