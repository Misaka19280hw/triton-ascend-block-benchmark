"""Independent fp64 outputs for row reductions. No device timings enter these checks."""
REFS = set('gc125 gc017 gc024 gc027 gc030 gc031 gc033 gc034 gc035 gc136 gc137 fl006'.split())

def reference(n, torch, r, buf, guard):
    a = r['args']

    def read(k):
        assert a[k]['shape'] and (not a[k].get('storage_offset'))
        return buf[k][guard:-guard].view(a[k]['shape']).double()

    def shaped(**ys):
        return {k: y.reshape(a[k]['shape']) for k, y in ys.items()}
    if n == 'gc125':
        return shaped(o=read('s').cumsum(1))
    if n == 'gc136':
        return shaped(p=read('x').softmax(-1))
    if n == 'gc137':
        p, d = (read('p'), read('dp'))
        return shaped(ds=p * (d - (p * d).sum(-1, keepdim=True)))
    if n == 'gc030':
        y, d = (read('y'), read('dy'))
        return shaped(dx=(d - y * (d * y).sum(-1, keepdim=True)) * read('rstd').reshape(-1, 1))
    if n in ('gc031', 'gc033'):
        x = read('x')
        inv = (x.square().sum(-1, keepdim=True) + a['eps']).rsqrt()
        return shaped(y=x * inv, rstd=inv)
    assert n in ('gc017', 'gc024', 'gc027', 'gc034', 'gc035', 'fl006')
    capital = n in ('gc017', 'fl006')
    x = read('X' if capital else 'x')
    mu = x.mean(-1, keepdim=True)
    inv = ((x - mu).square().mean(-1, keepdim=True) + a['eps']).rsqrt()
    y = (x - mu) * inv * read('W' if capital else 'w') + read('B' if capital else 'b')
    if n == 'gc017':
        scale = 127 / y.abs().amax(-1, keepdim=True).clamp_min(1e-05)
        y = (y * scale).round().clamp(-128, 127) / scale
    if n in ('fl006', 'gc024', 'gc027'):
        g = read('Z' if n == 'fl006' else 'g')
        y *= g * g.sigmoid()
    if capital:
        return shaped(Y=y, Mean=mu, Rstd=inv)
    return shaped(y=y, mean=mu, rstd=inv)

def validate(n, torch, refs, slabs, gold, guard, same):
    details = {}
    for key, ref in refs.items():
        value = slabs[key].cpu()[guard:-guard].reshape(ref.shape)
        prior = gold[key][guard:-guard].reshape(ref.shape)
        half = value.dtype == torch.float16
        atol, rtol = (1.2e-07, 0.002) if half else (1e-05, 1e-05)
        v = value.double()
        d = dict(max_ref=float((v - ref).abs().max()), max_f1=float((v - prior.double()).abs().max()), changed=int((v != prior.double()).sum()), rtol=rtol, atol=atol)
        details[key] = d
        for a in (prior.double(), ref):
            torch.testing.assert_close(v, a, rtol=rtol, atol=atol)
    return dict(exact=same, outputs=details)
