"""Independent FP64 equations for ABC slot kernels. All preparation runs before timing."""
def abc_math(n,arrays,xp):
    # For each 64-token chunk C and slot r, W[i,j,r] = L[i,j]*exp(s[j,r]-z[i,r]).
    # L contains the causal lower triangle of the chunk score (or its gradient).
    # Forward and dQ sum W over j. The transpose action multiplies by the incoming gradient.
    s=arrays['k' if n=='gc049' else 'v']
    z=arrays['z']
    weights=xp.tril(arrays['dA' if n=='gc049' else 'A'])
    assert s.shape==z.shape and s.shape[-2]==64 and weights.shape[-2:]==(64,64)
    result={}
    if n in ('gc055','gc049'):
        val=(weights@xp.exp(s))*xp.exp(-z)
        result['o' if n=='gc055' else 'dq']=val.reshape(-1)
    if n in ('gc052','gc049'):
        incoming=arrays['q' if n=='gc049' else 'do']
        val=(weights.swapaxes(-2,-1)@(incoming*xp.exp(-z)))*xp.exp(s)
        result['dv' if n=='gc052' else 'dk']=val.reshape(-1)
    assert result
    return result

def prepare_abc(n,torch,args,buffers,guard):
    def view(key):
        return buffers[key][guard:-guard].view(*args[key]['shape'])
    slot=view('k' if n=='gc049' else 'v')
    assert args['T']==slot.shape[2] and args['T']%64==0 and view('z').dtype==torch.float32
    view('z').copy_(torch.logcumsumexp(slot.float(),dim=2))
    if n=='gc049':
        view('q').copy_(view('q').float().softmax(dim=-1))
    if n=='gc052':
        grad=view('do').float()
        view('do').copy_(grad-grad.mean(dim=-1,keepdim=True))
    keys={'gc055':('v','z','A'),'gc049':('q','k','z','dA'),'gc052':('v','z','A','do')}[n]
    arrays={key:view(key).double().reshape(-1,64,args[key]['shape'][-1])for key in keys}
    return abc_math(n,arrays,torch)

def check_cv24(n,torch,refs,slabs,guard,info,label):
    assert set(refs)=={'gc055':{'o'},'gc049':{'dq','dk'},'gc052':{'dv'}}[n]
    stats=info.setdefault('independent_fp64',{})[label]={}
    for key,target in refs.items():
        found=slabs[key].cpu()[guard:-guard].double()
        torch.testing.assert_close(found,target,atol=5.0e-5,rtol=.002)
        stats[key]=dict(count=target.numel(),max_error=float((found-target).abs().max()),atol=5.e-5,rtol=.002)


def initialize_cv24(n, torch, args, buffers, slabs, guard):
    if n not in ('gc055', 'gc052', 'gc049'):
        return None
    assert args['BT'] == 64 and args['BC'] == 16 and args['NC'] == 4
    dim = 'K' if n == 'gc049' else 'V'
    assert args['B' + dim] == 64 and args[dim] % 64 == 0
    assert args['z']['shape'][-2:] == [args['T'], args[dim]]
    assert guard > 0
    refs = prepare_abc(n, torch, args, buffers, guard)
    changed = {'gc055': ('z',), 'gc049': ('q', 'z'), 'gc052': ('do', 'z')}
    for key in changed[n]:
        slabs[key].copy_(buffers[key])
    return refs
