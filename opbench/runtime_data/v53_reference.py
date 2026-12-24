"""Token log probabilities from independently generated logits."""

def cpu_data(case, cfg, seed):
    """Match checked-in tests on CPU. Device RNG sequences are deliberately not assumed."""
    import torch as T
    p = cfg['params']
    gen = T.Generator().manual_seed(seed)
    expected = {}
    dims = cfg['shapes']
    assert case == 'V53-02'
    n = cfg['grid'][0]
    v = p['vocab_size']
    k = p['topk']
    x = T.randn(n, v, generator=gen)
    chosen = T.randint(0, v, (n, 1), generator=gen)
    ids = T.cat((chosen, x.topk(k - 1, dim=-1).indices), dim=1) if k > 1 else chosen
    inputs = dict(logits_ptr=x, topk_ids_ptr=ids)
    expected['output_ptr'] = T.log_softmax(x, dim=-1).gather(1, ids)
    assert set(inputs) | set(expected) == set(dims)
    return (inputs, expected)
