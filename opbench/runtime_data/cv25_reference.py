"""Independent ABC state equations. Prepare all input changes outside timed launches."""
def state_math(n,args,arrays,xp):
    # Use direct prefixes/suffixes in FP64 instead of the source's running-state loop.
    z=arrays['z'];bt=args['BT'];nt=args['NT']
    if n=='gc046':
        q=arrays['q']
        end=[max(i*bt-1,0) for i in range(nt)]
        den=z[:,end,:].reshape(-1,1,args['K'])
        scaled=(q.reshape(-1,bt,args['K'])*args['scale'])*xp.exp(den-z.reshape(-1,bt,args['K']))
        o=(scaled@arrays['h'].reshape(-1,args['K'],args['V']))+arrays['A'].reshape(-1,bt,bt)@arrays['v'].reshape(-1,bt,args['V'])
        return {'o':o.reshape(-1)}
    pieces=[]
    for j in range(nt):
        if n=='gc044':
            stop=j*bt
            lhs=arrays['k'][:,:stop]
            rhs=xp.exp(arrays['v'][:,:stop]-z[:,max(0,stop-1):max(0,stop-1)+1])
        else:
            assert n=='gc047'
            start=(j+1)*bt
            lhs=(arrays['q'][:,start:]*args['scale'])*xp.exp(z[:,start-1:start]-z[:,start:])
            rhs=arrays['do'][:,start:]
        pieces.append(lhs.swapaxes(-1,-2)@rhs)
    out=xp.stack(pieces,1)
    return {'h' if n=='gc044' else 'dh':out.reshape(-1)}
def initialize_cv25(n,torch,args,buffers,slabs,guard):
    if n not in ('gc044','gc047','gc046'):return None
    assert args['BT']==64 and args['T']==args['NT']*64 and args['NT']>=2
    def view(key):
        shape=args[key]['shape']
        return buffers[key][guard:-guard].view(-1,*shape[-2:])
    z=view('z')
    scores=view('v').float()if n=='gc044' else z.clone().half().float()
    z.copy_(torch.logcumsumexp(scores,dim=1))
    changed=['z']
    if n!='gc044':
        q=view('q')
        q.copy_(q.float().softmax(dim=-1));changed.append('q')
    if n=='gc046':
        # Reconstruct lower-triangular local weights and the causal prefix state for synthetic slots.
        bt=args['BT'];k=args['K']
        lhs=(q.float()*torch.exp(-z)).reshape(-1,bt,k)
        rhs=torch.exp(scores).reshape(-1,bt,k)
        view('A').reshape(-1,bt,bt).copy_((lhs@rhs.transpose(-1,-2)).tril())
        value=view('v').float()
        state=view('h').reshape(-1,args['NT'],k,args['V'])
        state[:,0].zero_()
        for j in range(1,args['NT']):
            stop=j*bt
            keys=torch.exp(scores[:,:stop]-z[:,stop-1:stop])
            state[:,j].copy_(keys.transpose(-1,-2)@value[:,:stop])
        changed+=['h','A']
    for key in changed:slabs[key].copy_(buffers[key])
    keys={'gc044':('k','v','z'),'gc047':('q','do','z'),'gc046':('q','z','v','h','A')}[n]
    return state_math(n,args,{key:view(key).double() for key in keys},torch)
def check_cv25(n,torch,refs,slabs,guard,info,label):
    assert set(refs)=={'gc044':{'h'},'gc047':{'dh'},'gc046':{'o'}}[n]
    stats=info.setdefault('independent_fp64',{})[label]={}
    for key,target in refs.items():
        found=slabs[key].cpu()[guard:-guard].double()
        torch.testing.assert_close(found,target,atol=5.0e-5,rtol=.002)
        stats[key]=dict(count=target.numel(),max_error=float((found-target).abs().max()),atol=5.e-5,rtol=.002)
