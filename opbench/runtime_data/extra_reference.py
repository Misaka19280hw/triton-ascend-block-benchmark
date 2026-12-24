"""Independent CPU references for the selected standard kernels."""


EXTRA_CHECKS = {'fl023', 'fl031', 'fl036', 'fl093', 'fl095', 'fl103', 'fl104', 'gc018', 'gc019', 'gc020', 'gc023', 'gc038', 'gc064', 'gc066', 'gc068', 'gc071', 'gc080', 'gc086', 'gc087', 'gc088', 'gc091', 'gc092', 'gc096', 'gc101', 'gc102', 'gc119', 'gc129', 'gc140', 'sg010', 'sg024', 'vl012', 'vl024'}


"""CPU reference at the RWKV4 *kernel* boundary, FLA 5752e83, float32 calls.

The forward kernel writes T states, without the initial state. The caller
prepends S0. The backward view excludes the last step in its logical shape
but its storage and strides cover all T+1 states, including S_T. Here the
fixture owns that complete backing storage. Gradients of W and U are still
per batch at the kernel boundary.
"""


def _rwkv21_check(n, torch, r, tensor):
    a = r['args']
    b, t, c = tensor('k_ptr').shape
    tile = 32 if c < 32 else (64 if c < 64 else 128)
    assert b > 0 and t > 0 and c > 0
    assert (a['tsz'], a['chans'], a['BLOCK_SIZE_C']) == (t, c, tile)
    assert list(r['grid']) == [b, (c + tile - 1) // tile, 1]
    assert r.get('const', a)['BLOCK_SIZE_C'] == tile
    sequence = (b, t, c)
    single = (b, 3, 1, c)
    shapes = dict(w=(c,), u=(c,), k=sequence, v=sequence)
    if n == 'gc102':
        shapes.update(state=single)
        outputs = dict(wkv=sequence, state_out=(b, 3, t, c))
    elif n == 'gc101':
        shapes.update(state=(b, 3, t + 1, c), gwkv=sequence, gstate_out=single)
        outputs = dict(gw=(b, c), gu=(b, c), gk=sequence, gv=sequence, gstate=single)
    else:
        raise KeyError(n)
    assert set(r['writes']) == {p + '_ptr' for p in outputs}
    shapes.update(outputs)
    for p, shape in shapes.items():
        key = p + '_ptr'
        x, metadata = tensor(key), a[key]
        assert x.dtype == torch.float32 and x.device.type == 'cpu'
        assert metadata.get('storage_offset', 0) == 0
        assert tuple(x.shape) == tuple(metadata['shape']) == shape
        assert x.is_contiguous() and tuple(x.stride()) == tuple(metadata['stride'])
        labels = {1: ('c',), 2: ('b', 'c'), 3: ('b', 't', 'c'),
                  4: ('b', 'abe', 't', 'c')}[len(shape)]
        for dim, stride in zip(labels, x.stride()):
            if dim == 't' and p in ('gstate_out', 'gstate', 'state') and not (
                    n == 'gc101' and p == 'state'):
                continue
            arg = p + '_s_' + dim
            assert a[arg] == stride and r.get('const', a).get(arg, stride) == stride, arg


def _rwkv21_forward(torch, w, u, k, v, initial):
    """Normalized recurrence. Computation dtype is the caller's choice."""
    alpha, beta, eps = initial.unbind(1)
    ys, states = [], []
    for i in range(k.shape[1]):
        key, value = k[:, i], v[:, i]
        score = key + u
        shift = torch.maximum(eps, score)
        left, right = (eps - shift).exp(), (score - shift).exp()
        ys.append((left * alpha + right * value) / (left * beta + right))
        history = eps + w
        eps = torch.maximum(history, key)
        left, right = (history - eps).exp(), (key - eps).exp()
        alpha, beta = left * alpha + right * value, left * beta + right
        states.append(torch.stack((alpha, beta, eps), dim=1))
    return torch.stack(ys, dim=1), torch.stack(states, dim=2)


def prepare_rwkv21(n, torch, r, tensor):
    """Inputs already come from the harness's seeded CPU generator."""
    _rwkv21_check(n, torch, r, tensor)
    w = tensor('w_ptr')
    w.copy_(-w.float().exp())  # FusedRecurrentRWKV4Function.forward
    state = tensor('state_ptr')
    initial = state[:, :, 0]
    initial.zero_()  # FLA vv_operator forward fixture
    if n == 'gc101':
        _, states = _rwkv21_forward(torch, w, tensor('u_ptr'), tensor('k_ptr'),
                                   tensor('v_ptr'), initial)
        state[:, :, 1:].copy_(states)


def reference_rwkv21(n, torch, args, get):
    """FP64 forward or reverse-mode derivative using the actual saved states."""
    w, u, k, v, s = (get(p + '_ptr').double() for p in ('w', 'u', 'k', 'v', 'state'))
    assert args['tsz'] == k.shape[1] and args['chans'] == k.shape[2]
    assert torch.isfinite(w).all() and (w < 0).all()
    y, states = _rwkv21_forward(torch, w, u, k, v, s[:, :, 0])
    if n == 'gc102':
        return dict(wkv_ptr=y, state_out_ptr=states)
    if n != 'gc101':
        raise KeyError(n)
    # Check the complete saved history against a fresh double precision run.
    torch.testing.assert_close(s[:, :, 1:], states, atol=1e-6, rtol=1e-5)
    dy = get('gwkv_ptr').double()
    da, db, de = get('gstate_out_ptr').double()[:, :, 0].unbind(1)
    dw, du = torch.zeros_like(da), torch.zeros_like(da)
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    for i in reversed(range(k.shape[1])):
        a, b, e = s[:, :, i].unbind(1)
        an, bn, en = s[:, :, i + 1].unbind(1)
        key, value = k[:, i], v[:, i]
        # y=(a+exp(u+k-e)*v)/(b+exp(u+k-e)), with a common scale for stability.
        score = key + u
        scale = torch.maximum(e, score)
        l, r = (e - scale).exp(), (score - scale).exp()
        den = b * l + r
        out = (a * l + value * r) / den
        dprev, dcurrent = dy[:, i] * l / den, dy[:, i] * r / den
        dscore = dcurrent * (value - out)
        du += dscore

        # The branch is selected in FP32 by the source (a tie goes to key).
        # All derivative arithmetic uses FP64, including the saved next state.
        history_wins = (get('w_ptr') + get('state_ptr')[:, 2, i]) > get('k_ptr')[:, i]
        p, q = (w + e - en).exp(), (key - en).exp()
        dmax = de - da * an - db * bn
        dhistory = p * (da * a + db * b) + dmax * history_wins
        dw += dhistory
        dk[:, i] = dscore + q * (da * value + db) + dmax * (~history_wins)
        dv[:, i] = dcurrent + q * da
        da, db, de = dprev + p * da, -dprev * out + p * db, dhistory - dscore
    # d(-exp(raw_w))/d(raw_w) = w. The caller reduces gw/gu only after launch.
    return dict(gw_ptr=dw * w, gu_ptr=du, gk_ptr=dk, gv_ptr=dv,
                gstate_ptr=torch.stack((da, db, de), dim=1).unsqueeze(2))


def delta_rule_prepare27(tensor,args):
    # The original backward receives u from the forward, not the unmodified forward v.
    # Provide signed small inputs, scalar beta in (0,1), and both state tensors.
    import numpy as np
    def arr(k):
        return tensor(k).numpy()
    for key in ('q','k','v','do','h0','dht'):
        arr(key)[:] *= .125
    beta=arr('beta')
    beta[:]=1/(1+np.exp(-beta.astype(np.float32)))
    state=arr('h0').copy()
    key=arr('k').astype(np.float32)
    v=arr('v')
    for i in range(args['T']):
        k=key[:,i]
        u=v[:,i].astype(np.float32)-(state*k[...,None]).sum(axis=-2)
        v[:,i]=u
        state+=k[...,None]*(u*beta[:,i,:,None])[...,None,:]


def delta_rule_reference27(torch,args,get):
    """Independent CPU oracle for all five uncollapsed outputs, including the FP16 round-trip."""
    import numpy as np
    assert args['NK']==1 and not args['IS_VARLEN'] and not args['IS_BETA_HEADWISE']
    assert args['USE_INITIAL_STATE'] and args['USE_FINAL_STATE_GRADIENT']
    def val(k):
        return get(k).numpy().astype(np.float64)
    q,k,v,beta,h0,dht,do=map(val,('q','k','v','beta','h0','dht','do'))
    t,bv,V=args['T'],args['BV'],args['V']
    scale=float(np.float32(args['scale']))
    out={name:np.empty(args[name]['shape'],dtype=np.float64) for name in ('dq','dk','dv','db','dh0')}
    def half(x):
        return x.astype(np.float32).astype(np.float16).astype(np.float64)
    for j in range((V+bv-1)//bv):
        cols=slice(j*bv,min(V,(j+1)*bv))
        grad=dht[...,cols].copy()
        for i in range(t-1,-1,-1):
            key,delta,coef=k[:,i],v[:,i,:,cols],beta[:,i,:,None]
            grad+=np.einsum('bhk,bhv->bhkv',q[:,i]*scale,do[:,i,:,cols])
            raw=np.einsum('bhkv,bhk->bhv',grad,key)
            dvalue=raw*coef
            out['db'][j,:,i]=half((raw*delta).sum(-1))
            out['dv'][0,:,i,:,cols]=half(dvalue)
            out['dk'][j,:,i]=half(np.einsum('bhkv,bhv->bhk',grad,delta*coef))
            grad-=np.einsum('bhk,bhv->bhkv',key,dvalue)
        out['dh0'][...,cols]=grad
        state=h0[...,cols].copy()
        for i in range(t):
            # gpu.barrier separates the two loops. F1 reads back the first loop's fp16 stores.
            correction=np.einsum('bhkv,bhv->bhk',state,out['dv'][0,:,i,:,cols])
            out['dk'][j,:,i]=half(out['dk'][j,:,i]-correction)
            state+=np.einsum('bhk,bhv->bhkv',k[:,i],v[:,i,:,cols]*beta[:,i,:,None])
            out['dq'][j,:,i]=half(np.einsum('bhkv,bhv->bhk',state,do[:,i,:,cols])*scale)
    return {name:torch.from_numpy(x) for name,x in out.items()}


def recurrent_prepare28(n,tensor,a):
    # The two backward wrappers take different intermediate values.
    import numpy as np
    def arr(key):
        return tensor(key).numpy()
    for key in ('q','k','v','do')+(('a','b') if n=='gc088' else ('u',)):
        arr(key)[:] *= .125
    if n=='gc108':
        # RWKV w is a log decay. The bonus vector u is shared across batches.
        w=arr('w')
        w[:]=-np.logaddexp(np.float32(0),-w.astype(np.float32))
    else:
        # IPLR backward reads the forward contraction ha before the rank-one update.
        assert n=='gc088' and not a['USE_INITIAL_STATE']
        k,v,alpha,beta=[arr(x).astype(np.float32) for x in ('k','v','a','b')]
        ha=arr('ha')
        state=np.zeros((a['B'],a['H'],a['K'],a['V']),np.float32)
        for i in range(a['T']):
            ha[:,i]=(state*alpha[:,i,:,:,None]).sum(-2)
            state+=beta[:,i,:,:,None]*ha[:,i,:,None,:]+k[:,i,:,:,None]*v[:,i,:,None,:]


def recurrent_reference28(n,torch,a,get):
    """Independent double-precision CPU oracle including unsummed partition buffers."""
    import numpy as np
    def value(key):
        return get(key).numpy().astype(np.float64)
    def half(x):
        return x.astype(np.float32).astype(np.float16).astype(np.float64)
    def rank1(x,y):
        return np.einsum('bhk,bhv->bhkv',x,y)
    def along_v(mat,vec):
        return np.einsum('bhkv,bhv->bhk',mat,vec)
    def along_k(mat,vec):
        return np.einsum('bhkv,bhk->bhv',mat,vec)
    assert not a['IS_VARLEN']
    b,t,h,k,v,bk,bv=[a[x] for x in ('B','T','H','K','V','BK','BV')]
    nk,nv=(k+bk-1)//bk,(v+bv-1)//bv
    q,key,val,do=map(value,('q','k','v','do'))
    scale=float(np.float32(a['scale']))
    fields=('dq','dk','dv','da','db','dha') if n=='gc088' else ('dk','dk1','dv','dh0')
    out={key_:np.full(a[key_]['shape'],np.nan,np.float64) for key_ in fields}
    if n=='gc088':
        assert nk==1 and not any(a[key_] for key_ in ('USE_DHT','USE_DH0','USE_INITIAL_STATE'))
        alpha,beta,ha=map(value,('a','b','ha'))
        for j in range(nv):
            sl=slice(j*bv,min(v,(j+1)*bv))
            grad=np.zeros((b,h,k,sl.stop-sl.start),np.float64)
            for i in range(t-1,-1,-1):
                grad+=rank1(q[:,i]*scale,do[:,i,:,sl])
                out['dk'][j,:,i]=half(along_v(grad,val[:,i,:,sl]))
                out['dv'][:,i,:,sl]=half(along_k(grad,key[:,i]))
                dha=along_k(grad,beta[:,i])
                out['dha'][:,i,:,sl]=dha
                out['db'][j,:,i]=half(along_v(grad,ha[:,i,:,sl]))
                grad+=rank1(alpha[:,i],dha)
            state=np.zeros_like(grad)
            for i in range(t):
                # The first loop stores dha as fp32 and the second loop reloads it.
                dha=out['dha'][:,i,:,sl].astype(np.float32).astype(np.float64)
                out['da'][j,:,i]=half(along_v(state,dha))
                state+=rank1(key[:,i],val[:,i,:,sl])+rank1(beta[:,i],ha[:,i,:,sl])
                out['dq'][j,:,i]=half(along_v(state,do[:,i,:,sl])*scale)
    else:
        assert n=='gc108' and not a['REVERSE'] and a['USE_INITIAL_STATE']
        decay=np.exp(value('w'))
        bonus=value('u')
        for l in range(nk):
            rows=slice(l*bk,min(k,(l+1)*bk))
            for j in range(nv):
                sl=slice(j*bv,min(v,(j+1)*bv))
                grad=np.zeros((b,h,rows.stop-rows.start,sl.stop-sl.start),np.float64)
                for i in range(t-1,-1,-1):
                    delta=rank1(q[:,i,:,rows]*scale,do[:,i,:,sl])
                    adjusted=delta*bonus[None,:,rows,None]
                    vv=val[:,i,:,sl]
                    out['dk1'][j,:,i,:,rows]=along_v(grad,vv)
                    out['dk'][j,:,i,:,rows]=out['dk1'][j,:,i,:,rows]+along_v(adjusted,vv)
                    out['dv'][l,:,i,:,sl]=along_k(grad+adjusted,key[:,i,:,rows])
                    grad=decay[:,i,:,rows,None]*grad+delta
                out['dh0'][:,:,rows,sl]=half(grad)
    assert all(np.isfinite(x).all() for x in out.values())
    return {key_:torch.from_numpy(x) for key_,x in out.items()}


def conv_reference30(torch,a,get):
    """Independent FP64 causal convolution, before an exact update of every cache row."""
    import numpy as np
    assert a['KERNEL_WIDTH']==4 and a['SILU_ACTIVATION'] and a['HAS_BIAS']
    x=get('x_ptr').float().numpy()
    cache=get('conv_state_ptr').float().numpy().copy()
    w=get('w_ptr').float().numpy().astype(np.float64)
    bias=get('bias_ptr').float().numpy()
    slots=get('conv_state_indices_ptr').numpy()
    b,t,d=x.shape
    assert cache.shape==(a['num_cache_lines'],a['state_len'],d)
    assert slots.shape==(b,) and len(set(slots.tolist()))==b and min(slots)>=0 and max(slots)<len(cache)
    accepted=get('num_accepted_tokens_ptr').numpy() if a['IS_SPEC_DECODING'] else np.ones(b,dtype=np.int32)
    assert 1<=min(accepted)<=max(accepted)<=t
    assert a['state_len']==t+2 and (a['IS_SPEC_DECODING'] or t==1)
    offset=accepted[:,None]-1+np.arange(3)[None,:]
    history=cache[slots[:,None],offset,:]
    data=np.concatenate([history,x],axis=1)
    windows=np.lib.stride_tricks.sliding_window_view(data,4,axis=1)
    coeff=windows.astype(np.float16).astype(np.float64)
    z=np.einsum('btdk,kd->btd',coeff,w)+bias
    y=z/(1+np.exp(-z))
    # Input and output of the convolution alias. The state is updated from the original x.
    cache[slots]=data[:,1:,:]
    assert np.isfinite(y).all()
    return {'x_ptr':torch.from_numpy(y),'conv_state_ptr':torch.from_numpy(cache)}


EXTRA_CHECKS.add('gc029')
GRPO_FWD_CHECKPOINTS = {41001: {'loss_ptr': '10e06cfa623df79776c838575e41cbe457e4a31676c01ad225a2cd57475896b5', 'lse_ptr': 'f161a6155f8b8ee48804378c4e2b4b8e3ce090565c60c0ea5fe11100943a291c'}, 41002: {'loss_ptr': 'abdad92dac0d000f6014640a0cd9ed0791461a7f4f564f9eb91a0410742c3e74', 'lse_ptr': 'ca8b8d9ec295cb8452be5deda7ff19cd09e9e10331ea05593b19d23059ee00a9'}}

"""CPU setup for the public GRPO forward. Reference evaluates the full softmax in FP64."""
def prepare41(torch, r, tensor):
    a = r['args']
    b, l, n = a['B'], a['L'], a['N']
    assert a['M'] == b*l and a['start_idx'] > 0 and not r.get('aliases')
    tokens = tensor('input_ids_ptr')
    idx = torch.arange(tokens.numel(), dtype=torch.int64).view_as(tokens)
    tokens.copy_((idx * 37 + idx // 13 + 5) % n)
    ids = tokens[:, a['start_idx']:]
    assert ids.shape == (b, l) and ids.min() >= 0 and ids.max() < n
    mask = torch.arange(l)[None, :] < torch.tensor(r['lengths41'])[:, None]
    tensor('completion_mask_ptr').copy_(mask)
    # The reference policy has the same vocabulary with cyclically shifted tokens.
    x = tensor('logits_ptr')[:, :l].float()
    reference = x.gather(-1, ((ids+1)%n).unsqueeze(-1)).squeeze(-1) - x.logsumexp(dim=-1)
    tensor('ref_logp_ptr').copy_(reference)
    # The upstream wrapper zeroes the first loss half at excluded positions.
    loss = tensor('loss_ptr')
    assert loss.shape == (b*(1+int(a['save_kl'])), l)
    loss.fill_(31.)
    loss[:b].masked_fill_(~mask, 0.)
    tensor('lse_ptr').fill_(-23.)


def reference41(torch, a, get):
    b, l = a['B'], a['L']
    mask = get('completion_mask_ptr').bool()
    y = get('logits_ptr')[:, :l].double()
    normalizer = y.logsumexp(dim=-1)
    ids = get('input_ids_ptr')[:, a['start_idx']:]
    value = y.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    delta = get('ref_logp_ptr').double() - (value - normalizer)
    kl = delta.expm1() - delta
    loss = (a['beta']*kl - get('advantages_ptr').double()[:,None]).masked_fill(~mask, 0.)
    if a['save_kl']:
        loss = torch.cat([loss, kl.masked_fill(~mask, 0.)], dim=0)
    return dict(loss_ptr=loss, lse_ptr=normalizer.masked_fill(~mask, -23.))


def validate41(torch, key, actual, expected, refs):
    assert actual.dtype == torch.float32 and expected.dtype == torch.float64
    skipped = refs['lse_ptr'] == -23.
    if key == 'lse_ptr':
        assert torch.all(actual[skipped] == -23.)
    else:
        assert key == 'loss_ptr'
        assert torch.all(actual.view(-1, *skipped.shape)[:, skipped] == 0.)
    torch.testing.assert_close(actual.double(), expected, rtol=1.e-5, atol=2.e-6)


def prepare21(n, torch, r, tensor):
    if n == 'gc028':
        a = r['args']
        assert (a['B'], a['L'], a['N'], a['start_idx'], a['beta']) == (28, 512, 32, 17, 0.1)
        return prepare40(torch, dict(r, lengths40=[512, 512, 512, 512, 511, 501, 447, 512, 512, 512, 512, 511, 501, 447, 512, 512, 512, 512, 511, 501, 447, 512, 512, 512, 512, 511, 501, 447]), tensor)
    if n == 'gc029':
        a = r['args']
        assert (a['B'], a['L'], a['N'], a['start_idx'], a['save_kl'], a['BLOCK_SIZE']) == (28, 512, 64, 17, True, 1024)
        return prepare41(torch, dict(r, lengths41=[512, 512, 512, 512, 511, 501, 447, 512, 512, 512, 512, 511, 501, 447, 512, 512, 512, 512, 511, 501, 447, 512, 512, 512, 512, 511, 501, 447]), tensor)
    if n=='gc087':
        x=tensor('A_ab')
        bt=r['args']['BT']
        tiles=x.reshape(-1,bt,x.shape[2],bt).transpose(1,2)
        tiles.copy_(tiles.tril(-1)*0.125)
        tensor('A_ab_inv').zero_()
        return
    if n in ('sg010','vl012'):
        tensor('s').mul_(.03125)
        return
    if n=='gc140':
        x=tensor('A'); m=r['args']['H']
        tiles=x.reshape(-1,16,m,16).transpose(1,2)
        tiles.copy_(tiles.tril(-1)*0.125)
        tensor('Ai').zero_()
    if n in ('gc088','gc108'):return recurrent_prepare28(n,tensor,r['args'])
    if n=='gc080':
        for key in ('k','q','v','h0'):
            tensor(key).mul_(0.25)
        tensor('gv').copy_(-tensor('gv').abs())
        tensor('beta').copy_(tensor('beta').float().sigmoid())
    if n=='gc071':return delta_rule_prepare27(tensor,r['args'])
    if n in ('gc086','fl103'):
        for key in ('q','k','v'):tensor(key).mul_(0.25)
        g=tensor('gk' if n=='gc086' else 'g')
        g.copy_(-g.abs())
        if n=='gc086':
            for key in ('a','b','h0'):tensor(key).mul_(0.2)
        else:
            tensor('beta').sigmoid_()
            tensor('o').zero_()
    if n in ('gc091','fl031'):
        for key in ('q','k','v'):tensor(key).mul_(0.25)
        tensor('g').copy_(-tensor('g').abs())
        if n=='gc091':
            tensor('s').copy_(tensor('s').softmax(-1))
    if n=='gc023':
        tensor('lse').copy_(tensor('logits').double().logsumexp(1))
        tensor('loss').zero_()
    if n=='gc018':
        tensor('lse_ptr').copy_(tensor('logits_ptr').double().logsumexp(1))
    if n in ('gc066','gc068','fl023','gc064') and r['args']['USE_G']:
        g=tensor('g')
        chunks=g.reshape(g.shape[0],-1,r['args']['BT'],g.shape[-1])
        chunks.copy_((-0.02*chunks.abs()).cumsum(2))
    if n in ('fl093','fl095'):
        gc=tensor('gc')
        b,t,d=gc.shape
        assert t%128==0 and r['args']['BT']==128
        g=gc.clone() if n=='fl093' else tensor('g')
        g.copy_(-0.05*g.abs())
        if n=='fl093':
            gc.copy_(g.reshape(b,-1,128,d).cumsum(2).reshape_as(g))
            o=tensor('o')
            for j in range(1,t):
                if j%128:o[:,j].add_(o[:,j-1]*g[:,j].exp())
        else:
            dx=tensor('dx')
            for j in range(t-1,-1,-1):
                if j==t-1:gc[:,j].zero_()
                elif j%128==127:gc[:,j].copy_(g[:,j+1])
                else:
                    gc[:,j].copy_(gc[:,j+1]+g[:,j+1])
                    dx[:,j].add_(dx[:,j+1]*g[:,j+1].exp())
    if n in ('gc089','gc119'):
        for x in ('k','v','q','a','b') if n=='gc089' else ('k','v','r'):
            tensor(x).mul_(0.25)
        if n=='gc119':
            tensor('w').copy_(-torch.exp(tensor('w')))
            tensor('a').sigmoid_()
            tensor('kk').copy_(torch.nn.functional.normalize(tensor('kk'),dim=-1))
    if n in ('gc101','gc102'):
        prepare_rwkv21(n,torch,r,tensor)
    if n=='gc092':
        g = tensor('g')
        a = r['args']
        assert a['H']==a['HV'] and a['T']%a['BT']==0
        gates = g.reshape(-1,a['BT'],a['H'],a['K'])
        gates.copy_((-0.125*gates.abs()).cumsum(1))
        tensor('beta').sigmoid_()
    if n=='gc038':
        a = r['args']
        phase = torch.outer(torch.arange(a['T']),10000.**(-torch.arange(0,a['D'],2,dtype=torch.float32)/a['D']))
        tensor('cos').copy_(phase.cos())
        tensor('sin').copy_(phase.sin())
    if n == 'gc096':
        a = r['args']
        g = tensor('g')
        for base in range(0, a['T'], a['BT']):
            region = g[:, base:base+a['BT']]
            region.copy_(region.cumsum(1))
        for key in ('g_prev','q_prev','k_prev','v_prev','level_scales_prev'):
            tensor(key).zero_()


def reference21(n, torch, args, get):
    if n == 'gc028':
        return reference40(torch, args, get)
    if n == 'gc029':
        return reference41(torch, args, get)
    if n=='gc087':
        bt=args['BT']
        assert not args['IS_VARLEN'] and bt in (16,32)
        a=get('A_ab').double().reshape(-1,bt,args['H'],bt).transpose(1,2)
        assert torch.equal(a,a.tril(-1))
        eye=torch.eye(bt,dtype=torch.float64).expand_as(a)
        inv=torch.linalg.solve_triangular(eye-a,eye,upper=False,unitriangular=True)
        return {'A_ab_inv':inv.transpose(1,2).reshape(args['A_ab_inv']['shape'])}
    if n in ('sg024','vl029'):return conv_reference30(torch,args,get)
    if n in ('sg010','vl012'):
        x=get('s').double()
        b,t,h=x.shape
        c=args['CHUNK_SIZE']
        assert t%c==0 and not any(args[k] for k in ('REVERSE','HEAD_FIRST','IS_VARLEN','HAS_SCALE'))
        return {'o':x.reshape(b,t//c,c,h).cumsum(2).reshape(b,t,h)}
    if n=='gc140':
        assert args['BT']==16 and not (args['USE_TMA'] or args['IS_VARLEN'])
        a=get('A').double().reshape(-1,16,args['H'],16).transpose(1,2)
        assert torch.equal(a,a.tril(-1))
        identity=torch.eye(16,dtype=torch.float64).expand_as(a)
        result=torch.linalg.solve_triangular(identity+a,identity,upper=False,unitriangular=True)
        return {'Ai':result.transpose(1,2).reshape(args['Ai']['shape'])}
    if n in ('vl024','sg017'):
        x=get('X').double().reshape(args['M'],-1,args['N'])
        w=get('W').double().reshape(1,-1,args['N'])
        b=get('B').double().reshape_as(w)
        avg=x.mean(-1)
        center=x-avg.unsqueeze(-1)
        inv=(center.square().mean(-1)+args['eps']).rsqrt()
        y=center*inv.unsqueeze(-1)*w+b
        if n=='sg017':
            y*=torch.nn.functional.silu(get('Z').double().reshape_as(y))
        return {'Y':y.reshape(args['Y']['shape']),'Mean':avg.T.contiguous().view(-1),
                'Rstd':inv.T.contiguous().view(-1)}
    if n in ('gc088','gc108'):return recurrent_reference28(n,torch,args,get)
    if n=='gc080':
        assert args['IS_BETA_HEADWISE'] and args['STORE_FINAL_STATE'] and args['USE_INITIAL_STATE']
        assert args['USE_GV'] and args['V']==args['BV'] and args['H']==args['HV']
        assert not (args['USE_Q_L2NORM'] or args['USE_K_L2NORM'] or args['IS_VARLEN'])
        q,k,v,gv,beta,state=[get(key).double() for key in ('q','k','v','gv','beta','h0')]
        y=torch.empty_like(v)
        for step in range(args['T']):
            state=state*gv[:,step].exp().unsqueeze(-2)
            value=v[:,step].unsqueeze(-2)
            coeff=beta[:,step].unsqueeze(-1)
            correction=(k[:,step]-(state*value).sum(-1))*coeff
            state=state+correction.unsqueeze(-1)*value
            y[:,step]=(state*q[:,step].unsqueeze(-1)).sum(-2)*args['scale']
        return {'o':y,'ht':state}
    if n=='gc071':return delta_rule_reference27(torch,args,get)
    if n in ('gc086','fl103'):
        assert not args['IS_VARLEN'] and args['BK']==args['K']
        q,k,v=[get(key).double() for key in ('q','k','v')]
        out=torch.empty_like(v)
        if n=='gc086':
            state=get('h0').double()
            a,b,g=[get(key).double() for key in ('a','b','gk')]
        else:
            state=torch.zeros_like(k[:,0].unsqueeze(-1)*v[:,0].unsqueeze(-2))
            beta,g=get('beta').double(),get('g').double()
            assert not any(args[key] for key in ('IS_BETA_HEADWISE','USE_QK_L2NORM_IN_KERNEL','USE_GATE_IN_KERNEL','APPLY_BETA_SIGMOID','USE_INITIAL_STATE','STORE_FINAL_STATE'))
        for i in range(args['T']):
            decay=g[:,i].exp().unsqueeze(-1)
            key=k[:,i].unsqueeze(-1)
            if n=='gc086':
                previous=(state*a[:,i].unsqueeze(-1)).sum(-2)
                state=state*decay+b[:,i].unsqueeze(-1)*previous.unsqueeze(-2)
                update=v[:,i]
            else:
                state=state*decay
                update=(v[:,i]-(state*key).sum(-2))*beta[:,i].unsqueeze(-1)
            state=state+key*update.unsqueeze(-2)
            out[:,i]=(state*q[:,i].unsqueeze(-1)).sum(-2)*args['scale']
        return {'o':out,'ht':state} if n=='gc086' else {'o':out}
    if n=='fl104':
        h,d=args['H'],args['D']
        x=get('g').double()+get('dt_bias').double().view(h,d)
        return {'yg':-get('A_log').double().exp().view(h,1)*torch.nn.functional.softplus(x)}
    if n=='gc091':
        assert args['NG']==1
        q,k,v,s,g=[get(key)[:,0].double() for key in ('q','k','v','s','g')]
        hk=get('hk0').double()*g.exp().unsqueeze(-2)+k.unsqueeze(-1)*s.unsqueeze(-2)
        hv=get('hv0').double()*g.exp().unsqueeze(-1)+s.unsqueeze(-1)*v.unsqueeze(-2)
        p=((q.unsqueeze(-1)*hk).sum(-2)*args['scale']).softmax(-1)
        return {'hk0':hk,'hv0':hv,'o':(p.unsqueeze(-1)*hv).sum(-2).unsqueeze(1)}
    if n=='fl031':
        assert args['K']==args['BK'] and args['USE_G'] and not args['REVERSE']
        q,k,v,g=[get(key).double() for key in ('q','k','v','g')]
        out=torch.empty_like(v)
        state=torch.zeros_like(k[:,0].unsqueeze(-1)*v[:,0].unsqueeze(-2))
        for i in range(args['T']):
            state=state*g[:,i].exp().unsqueeze(-1).unsqueeze(-1)+k[:,i].unsqueeze(-1)*v[:,i].unsqueeze(-2)
            out[:,i]=(state*q[:,i].unsqueeze(-1)).sum(-2)*args['scale']
        return {'o':out.unsqueeze(0)}
    if n=='gc023':
        assert args['logit_scale']==1 and args['label_smoothing']==0 and args['logit_softcapping'] is None
        labels=get('target')
        valid=labels!=args['ignore_index']
        assert args['total']==valid.sum().item()
        x=get('logits').double()
        loss=torch.nn.functional.cross_entropy(x,labels,reduction='none',ignore_index=args['ignore_index'])
        grad=x.softmax(1)
        grad[valid,labels[valid]]-=1
        grad[~valid]=0
        return {'logits':grad/args['total'],'loss':loss/args['total']}
    if n in ('gc018','gc019'):
        assert not args['HAS_SOFTCAPPING'] and not args['HAS_SMOOTHING']
        assert args['class_start_idx']==args['lse_square_scale']==0 and args['logit_scale']==1
        labels=get('labels_ptr')
        valid=labels!=args['ignore_index']
        x=get('logits_ptr').double()
        if n=='gc019':
            assert not args['SPLIT']
            lse=x.logsumexp(1)
            loss=torch.nn.functional.cross_entropy(x,labels,reduction='none',ignore_index=args['ignore_index'])
            return dict(loss_ptr=loss,lse_ptr=lse,z_loss_ptr=torch.zeros_like(lse))
        prob=x.softmax(1)
        prob[valid,labels[valid]]-=1
        prob[~valid]=0
        return {'dlogits_ptr':get('dloss_ptr').double()[:,None]*prob}
    if n in ('fl023','gc064'):
        assert not (args['IS_VARLEN'] or args['USE_GK'] or args['USE_GV'])
        assert not args.get('STORE_FINAL_STATE') and not args.get('STORE_INITIAL_STATE_GRADIENT')
        key='h' if n=='fl023' else 'dh'
        x=get(key).double()
        y=x.clone()
        bt=args['BT']
        assert x.shape[1]*bt==args['T']
        state=torch.zeros_like(x[:,0])
        indices=range(x.shape[1]) if key=='h' else reversed(range(x.shape[1]))
        for j in indices:
            state+=x[:,j]
            y[:,j]=state
            if args['USE_G']:
                state*=get('g')[:,(j+1)*bt-1].double().exp()[...,None,None]
        return {key:y}
    if n in ('gc066','gc068'):
        assert not (args['IS_VARLEN'] or args['USE_GK'] or args['USE_GV'])
        src,dst,step=('hs','hr',1) if n=='gc066' else ('dhs','dhr',-1)
        ns=args['T']//args['S']
        x=get(src).double().unflatten(0,(-1,ns))
        y=get(dst).double().clone().unflatten(0,(-1,ns))
        state=torch.zeros_like(x[:,0])
        for j in (range(1,ns) if step==1 else range(ns-2,-1,-1)):
            state+=x[:,j-step]
            y[:,j]=state
            if args['USE_G']:
                gates=get('g')[:,j*args['S']:(j+1)*args['S']]
                state*=gates[:,args['BT']-1::args['BT']].double().sum(1).exp()[...,None,None]
        return {dst:y.flatten(0,1)}
    if n in ('fl093','fl095'):
        decay=get('gc').double().exp()
        o=get('o').double().clone()
        if n=='fl093':
            for j in range(128,args['T'],128):
                o[:,j:j+128]+=decay[:,j:j+128]*o[:,j-1:j]
            return {'o':o}
        dx=get('dx').double().clone()
        for j in range(args['T']-128,0,-128):
            dx[:,j-128:j]+=decay[:,j-128:j]*dx[:,j:j+1]
        shifted=torch.zeros_like(o)
        shifted[:,1:]=o[:,:-1]
        return {'dx':dx,'dg':shifted*dx*get('g').double().exp()}
    if n in ('gc089','gc119'):
        q=get('q' if n=='gc089' else 'r').double()*args['scale']
        k,v,a=(get(x).double() for x in ('k','v','a'))
        b,t,h,d=q.shape
        state=torch.zeros(b,h,d,v.shape[-1],dtype=torch.float64)
        o=torch.empty_like(v)
        aux=torch.empty_like(v)
        if n=='gc089':
            u=get('b').double()
        else:
            kk=get('kk').double()
            decay=torch.exp(get('w').double())
        for j in range(t):
            if n=='gc089':
                aux[:,j]=(state*a[:,j,...,None]).sum(2)
                state+=u[:,j,...,None]*aux[:,j,:,None,:]
            else:
                delta=(state*kk[:,j,...,None]).sum(2)
                state=decay[:,j,...,None]*state-(kk[:,j]*a[:,j])[...,None]*delta[:,:,None,:]
            state+=k[:,j,...,None]*v[:,j,:,None,:]
            o[:,j]=(state*q[:,j,...,None]).sum(2)
        return {'o':o,'ha':aux} if n=='gc089' else {'o':o,'ht':state}
    if n in ('gc101','gc102'):
        return reference_rwkv21(n,torch,args,get)
    if n == 'gc092':
        assert not args['IS_VARLEN']
        bc = args['BC']
        q,k,g,beta=(get(key).double() for key in ('q','k','g','beta'))
        aqk,akk = get('Aqk').double().clone(), get('Akk').double().clone()
        # Preserve all untouched columns, including the upper triangle.
        for j in range(bc):
            keys=k[:,j::bc]
            base=g[:,j::bc]
            for i in range(j,bc):
                rows=slice(i,None,bc)
                local=keys*torch.exp2(g[:,rows]-base)
                dots=(q[:,rows]*local).sum(-1)*args['scale']
                aqk[:,rows].scatter_(-1,((torch.arange(i,args['T'],bc)%args['BT']+j-i)
                                          [None,:,None,None]).expand(*dots.shape,1),dots.unsqueeze(-1))
                akk[:,rows,:,j]=((k[:,rows]*local).sum(-1)*beta[:,rows] if i>j else 0.)
        return {'Aqk':aqk,'Akk':akk}
    if n == 'gc020':
        assert args['reduction']=='batchmean'
        logp=get('logits').double().log_softmax(-1)
        logq=get('target_logits').double().log_softmax(-1)
        return {'loss': (logq.exp()*(logq-logp)).sum(-1)/args['N'],
                'logits': (logp.exp()-logq.exp())/args['N']}
    if n == 'gc038':
        assert not any(args[k] for k in ('INTERLEAVED','CONJUGATE','IS_VARLEN','seq_offsets'))
        left,right=get('x').double().chunk(2,dim=-1)
        c,s=(get(key).double()[None,:,None,:] for key in ('cos','sin'))
        return {'y': torch.cat([left*c-right*s,left*s+right*c],dim=-1)}
    if n == 'gc129':
        lengths = torch.diff(get('cu_seqlens')).tolist()
        assert min(lengths)>0 and sum(lengths)==get('y').numel()
        return {'y': torch.cat([torch.arange(length,dtype=torch.int32) for length in lengths])}
    if n == 'gc096':
        out = {}
        tail = args['T'] % args['BT']
        assert tail and args['H']==1
        for key in ('q','k','v','g','level_scales'):
            dest = torch.zeros_like(get(key+'_prev'))
            dest[:, :tail] = get(key)[:, -tail:]
            out[key+'_prev'] = dest
        return out
    if n == 'fl036':
        mat = get('A').clone()
        tile = args['BT']
        for off in range(0, args['T'], tile):
            count = min(tile, args['T']-off)
            mat[..., off:off+count, off:off+count] = get('A_local')[..., off:off+count, :count]
        return {'A': mat}
    raise KeyError(n)


EXTRA_CHECKS.add('gc028')
GRPO_CHECKPOINTS = {40001: '5147fed9a05c100a590c3738f65c79f6d23c41a9e238dff13ef6ae4f7f6c014e', 40002: '303b43aa2c32cd6ebc64dd57215a278662de5ecee56c2987657d07e3d34fa5f4'}


"""Standalone original backward. Set the public input state and preserve the final unused logits row."""
def prepare40(torch,r,tensor):
    a=r['args'];b,l,n=a['B'],a['L'],a['N']
    assert a['BLOCK_SIZE']==min(25384,1<<(n-1).bit_length())
    assert r['aliases']==[['logits_ptr','dlogits_ptr']]
    logits=tensor('logits_ptr')[:,:l].float()
    tokens=tensor('input_ids_ptr')
    offsets=torch.arange(tokens.numel(),dtype=torch.int64).reshape_as(tokens)
    tokens.copy_((offsets*37+offsets//13+5)%n)
    ids=tokens[:,a['start_idx']:]
    tensor('completion_mask_ptr').copy_(torch.arange(l)[None,:]<torch.tensor(r['lengths40'])[:,None])
    mask=tensor('completion_mask_ptr').bool()
    assert ids.shape==mask.shape==(b,l) and ids.min()>=0 and ids.max()<n
    # The upstream forward writes logsumexp only on active rows. All tested N fit its first tile.
    mx=logits.amax(dim=-1)
    normalizer=mx+(logits-mx.unsqueeze(-1)).exp().sum(-1).log()
    lse=tensor('lse_ptr')
    lse.fill_(-23.)
    lse[mask]=normalizer[mask]
    # The reference distribution is a cyclic permutation of the synthetic vocabulary.
    picked=torch.gather(logits,-1,((ids+1)%n).unsqueeze(-1)).squeeze(-1)
    tensor('ref_logp_ptr').copy_(picked-normalizer)

def reference40(torch,a,get):
    n=a['N'];l=a['L']
    y=get('logits_ptr').double().clone()
    x=y[:,:l]
    ids=get('input_ids_ptr')[:,a['start_idx']:]
    valid=get('completion_mask_ptr').bool()
    lse=get('lse_ptr').double()
    norm=x.logsumexp(dim=-1)
    torch.testing.assert_close(lse[valid],norm[valid],rtol=2.e-6,atol=2.e-6)
    assert torch.all(lse[~valid]==-23.)
    logits=x.gather(-1,ids[...,None]).squeeze(-1)
    advantage=get('advantages_ptr').double()[:,None]
    logp=logits-norm
    grad=(a['beta']*(1.-(get('ref_logp_ptr').double()-logp).exp())-advantage)*get('dloss_ptr').double()
    probs=x.softmax(dim=-1)
    tmp=-probs
    tmp.scatter_add_(-1,ids[...,None],torch.ones_like(ids[...,None],dtype=torch.float64))
    x.copy_(torch.where(valid[...,None],tmp*grad[...,None],0.))
    return {'logits_ptr':y}

def validate40(torch,actual,expected):
    assert actual.dtype==torch.bfloat16 and actual.shape==expected.shape
    # Last row remains the input until the caller performs its own zero fill.
    assert torch.equal(actual[:,-1].double(),expected[:,-1])
    skipped=expected[:,:-1].abs().amax(-1)==0
    assert torch.all(actual[:,:-1][skipped]==0)
    torch.testing.assert_close(actual.double(),expected,atol=2.e-6,rtol=.0045)
