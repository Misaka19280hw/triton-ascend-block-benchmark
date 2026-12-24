"""FP64 references for the measured, fixed-length FLA inner kernels.

All inputs are read-only. The caller keeps the original buffer initialization,
guard checks and per-output bitwise comparisons to F1.
"""


def prepare_cv20(n, torch, args, buffers, guard):
    """Return flattened CPU outputs, or None for kernels with other fixtures."""
    if n not in ('fl055', 'fl087', 'gc098'):
        return None
    batch, tokens, heads, keys = args['q']['shape']
    assert not args['IS_VARLEN'] and args['HQ'] == heads
    assert guard > 0

    def read(key):
        return buffers[key][guard:-guard].double().reshape(args[key]['shape'])

    if n == 'gc098':
        block = args['BS']
        blocks = (tokens + block - 1) // block
        assert args['H'] == 1 and heads == args['G'] == 16
        assert keys == args['V'] == args['BK'] == args['BV'] == 64
        assert args['BC'] == block
        assert args['k']['shape'] == args['v']['shape'] == [batch, blocks, 1, keys]
        q = read('q').reshape(batch, tokens * heads, keys)
        k = read('k').squeeze(2)
        v = read('v').squeeze(2)
        scores = (q * args['scale']) @ k.transpose(-2, -1)
        prefix = ((torch.arange(tokens) + 1) // block).repeat_interleave(heads)
        active = torch.arange(blocks).view(1, 1, -1) < prefix.view(1, -1, 1)
        masked = scores.masked_fill(~active, -torch.inf)
        lse = torch.where(active.any(-1), masked.logsumexp(-1), 0.)
        prob = (masked - lse[..., None]).exp()
        return {'o': (prob @ v).flatten(), 'lse': lse.flatten()}

    block = args['BT']
    assert tokens % block == 0 and args['H'] == heads
    assert args['h']['shape'] == [batch, tokens // block, heads, keys, args['V']]

    def stream(key):
        return read(key).reshape(batch, tokens // block, block, heads, -1).transpose(2, 3)

    q = stream('q') * args['scale']
    k = stream('k')
    gate = torch.exp(stream('gv')) if n == 'fl055' else torch.exp2(stream('g'))
    attention = (q @ k.transpose(-1, -2)).tril()
    value = (q @ read('h')) * gate
    return {key: data.transpose(2, 3).contiguous().view(-1)
            for key, data in (('o', value), ('A', attention))}


def check_cv20(n, torch, refs, slabs, guard, info, label):
    """Validate all outputs and check that the empty causal prefix is zero."""
    assert n in ('fl055', 'fl087', 'gc098')
    assert set(refs) == ({'o', 'lse'} if n == 'gc098' else {'o', 'A'})
    stats = info.setdefault('independent_fp64', {})[label] = {}
    for key, expected in refs.items():
        actual = slabs[key].cpu()[guard:-guard].double()
        torch.testing.assert_close(actual, expected, atol=5e-5, rtol=0.002)
        stats[key] = dict(count=actual.numel(), max_error=(actual - expected).abs().max().item(),
                          atol=5e-5, rtol=0.002)
        if n == 'gc098':
            # For the measured T=1023, BS=64 launch these are the 63 tokens
            # before the first complete compressed block in each batch.
            assert refs['lse'].numel() == 2 * 1023 * 16
            empty = actual.reshape(2, 1023, 16, -1)[:, :63]
            assert torch.count_nonzero(empty).item() == 0
            stats[key]['exact_empty_prefix'] = empty.numel()
