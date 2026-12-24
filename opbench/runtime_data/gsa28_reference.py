"""Independent direct triangular matrix formulation of the gated GSA value calculations."""
def gsa_math(n,a,x,xp):
    # Every input is in contiguous B,T,H,D order outside the 64-token calculation.
    h=a['H'];l=a['T']
    def chunks(key):
        return x[key].reshape(-1,l//64,64,h,x[key].shape[-1]).swapaxes(2,3)
    def pack(v):return v.swapaxes(2,3).reshape(-1)
    weights=xp.tril(chunks('A'))
    gate=chunks('g')
    if n=='fl088':
        out=chunks('o')+(weights@(chunks('v')*xp.exp2(-gate)))*xp.exp2(gate)
        return {'o':pack(out)}
    dv=chunks('dv')+(weights.swapaxes(-1,-2)@(chunks('do')*xp.exp2(gate)))*xp.exp2(-gate)
    dg=chunks('o')*chunks('do')-chunks('v')*dv
    return {'dv':pack(dv),'dg':pack(dg)}
def initialize_gsa28(n,torch,args,buffers,slabs,guard):
    if n not in ('fl088','fl091'):return None
    assert args['BT']==64 and args['T']%64==0 and args['H']==args['HQ'] and args['NG']==1 and not args['IS_VARLEN']
    def view(key):return buffers[key][guard:-guard].view(*args[key]['shape'])
    g='g'
    # Form the cumulative gate expected by the target call. Include arbitrary incoming O or dV.
    gate=view(g).view(-1,64,args['H'],args['V'])
    gate.copy_((-gate.abs()).cumsum(1)*1.4426950216)
    slabs[g].copy_(buffers[g])
    keys=('v','g','o','A')if n=='fl088'else ('v','g','o','A','do','dv')
    return gsa_math(n,args,{k:view(k).double()for k in keys},torch)
def check_gsa28(n,torch,refs,slabs,guard,info,label):
    assert set(refs)=={'fl088':{'o'},'fl091':{'dv','dg'}}[n]
    stats=info.setdefault('independent_fp64',{})[label]={}
    for key,target in refs.items():
        found=slabs[key].cpu()[guard:-guard].double()
        torch.testing.assert_close(found,target,atol=5.0e-5,rtol=.002)
        stats[key]=dict(count=target.numel(),max_error=float((found-target).abs().max()),atol=5.e-5,rtol=.002)
