"""Independent FP64 slot equations, with a read-modify-write history for gc054."""
def slot_math(n,args,x,xp):
    if n=='gc054':
        s=x['s'];slots=s.shape[-1]
        z=x['z'].reshape(-1,64,slots)
        scaled=x['ss'].reshape(-1,64,slots)*xp.exp(-z)
        tail=xp.flip(xp.flip(scaled,(1,)).cumsum(1),(1,))
        return {'doo':(x['doo'].reshape(-1,64,slots)+xp.exp(s.reshape(-1,64,slots))*tail).reshape(-1)}
    assert n=='gc043'
    v=args['V'];k=args['K'];bt=args['BT']
    q=x['q'].reshape(-1,bt,k)*args['scale']
    a=(q@x['k'].reshape(-1,bt,k).swapaxes(-1,-2))
    output=(q@x['h'].reshape(-1,k,v))
    start=[max(0,j*bt-1)for j in range(args['NT'])]
    output*=xp.exp(x['z'][:,start,:].reshape(-1,1,v)-x['z'].reshape(-1,bt,v))
    return {'A':xp.tril(a).reshape(-1),'o':output.reshape(-1)}

def initialize_cv27(n,torch,args,buffers,slabs,guard):
    if n not in ('gc054','gc043'):return None
    def view(key):return buffers[key][guard:-guard].view(-1,*args[key]['shape'][-2:])
    assert args['BT']==64 and args['T']%64==0
    z=view('z');bt=args['BT']
    scores=view('s').float() if n=='gc054'else z.clone().half().float()
    z.copy_(torch.logcumsumexp(scores,dim=1))
    if n=='gc054':
        # Prefix state produced by the separate inter-chunk dispatch. Restore this slab for each call.
        ss=view('ss')
        doo=view('doo')
        for start in range(0,args['T'],bt):
            stop=start+bt
            later=(ss[:,stop:]*torch.exp(-z[:,stop:])).sum(1,keepdim=True)
            doo[:,start:stop].copy_(torch.exp(scores[:,start:stop])*later)
        change=('z','doo')
        keys=('z','s','ss','doo')
    else:
        state=view('h').view(-1,args['NT'],args['K'],args['V'])
        state[:,0].zero_()
        for j in range(1,args['NT']):
            stop=j*bt
            normalized=torch.exp(scores[:,:stop]-z[:,stop-1:stop])
            state[:,j].copy_(view('k')[:,:stop].float().swapaxes(-1,-2)@normalized)
        change=('z','h')
        keys=('q','k','h','z')
    for name in change:slabs[name].copy_(buffers[name])
    return slot_math(n,args,{key:view(key).double()for key in keys},torch)
def check_cv27(n,torch,refs,slabs,guard,info,label):
    assert set(refs)=={'gc054':{'doo'},'gc043':{'A','o'}}[n]
    stats=info.setdefault('independent_fp64',{})[label]={}
    for key,target in refs.items():
        found=slabs[key].cpu()[guard:-guard].double()
        torch.testing.assert_close(found,target,atol=5.0e-5,rtol=.002)
        stats[key]=dict(count=target.numel(),max_error=float((found-target).abs().max()),atol=5.e-5,rtol=.002)
