"""Build RWKV6 and GLA intrachunk gradient inputs and an independent FP64 result."""
def dqk_math(n,a,x,xp):
    h=a['H'];l=a['T']
    def chunks(key):
        return x[key].reshape(-1,l//64,64,h,x[key].shape[-1]).swapaxes(2,3)
    def pack(v):return v.swapaxes(2,3).reshape(-1)
    gi=chunks('gi' if n=='fl143' else 'g')
    ge=chunks('ge' if n=='fl143' else 'g')
    weights=xp.tril(chunks('dA'),-1 if n=='fl143'else 0)
    dq=(weights@(chunks('k')*xp.exp2(-gi)))*xp.exp2(ge)
    dk=(weights.swapaxes(-1,-2)@(chunks('q')*xp.exp2(ge)))*xp.exp2(-gi)
    return {'dq':pack(dq),'dk':pack(dk)}
def initialize_dqk28(n,torch,args,buffers,slabs,guard):
    if n not in ('fl143','fl083'):return None
    assert args['BT']==64 and args['T']%64==0 and not args['IS_VARLEN']
    def view(key):return buffers[key][guard:-guard].view(*args[key]['shape'])
    def chunks(key):return view(key).view(-1,64,args['H'],args[key]['shape'][-1])
    gates=('gi','ge')if n=='fl143'else ('g',)
    data=-chunks(gates[0]).abs()
    pref=data.cumsum(1)
    chunks(gates[0]).copy_(pref*1.4426950216)
    if len(gates)==2:chunks('ge').copy_((pref-data)*1.4426950216)
    # Realistic triangular dA from one admissible upstream dO and V with value width 64.
    # These are synthetic inputs. This preparation is shared by all arms before timing.
    do=chunks('q').swapaxes(1,2)[...,:64].float()
    v=chunks('k').swapaxes(1,2)[...,-64:].float()
    da=((do@v.swapaxes(-1,-2))*args['K']**-.5).tril()
    chunks('dA').copy_(da.swapaxes(1,2))
    for k in (*gates,'dA'):slabs[k].copy_(buffers[k])
    keys=('q','k','dA',*gates)
    return dqk_math(n,args,{k:view(k).double()for k in keys},torch)
def check_dqk28(n,torch,refs,slabs,guard,info,label):
    assert n in ('fl143','fl083')and set(refs)=={'dq','dk'}
    stats=info.setdefault('independent_fp64',{})[label]={}
    for key,target in refs.items():
        found=slabs[key].cpu()[guard:-guard].double()
        torch.testing.assert_close(found,target,atol=5.0e-5,rtol=.002)
        stats[key]=dict(count=target.numel(),max_error=float((found-target).abs().max()),atol=5.e-5,rtol=.002)
