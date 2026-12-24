"""Direct dense FP64 score matrices and an independent lower-subchunk write mask."""
def expected34(n,args,x,xp):
    h=args['H'];l=args['T']
    def chunks(key):
        return x[key].reshape(-1,l//64,64,h,x[key].shape[-1]).swapaxes(2,3)
    qi=chunks('k' if n=='fl052'else 'q')
    ki=chunks('k')
    exp=xp.exp if n=='fl052'else xp.exp2
    gleft=chunks('ge' if n=='fl141'else 'g')
    gright=chunks('gi' if n=='fl141'else 'g')
    dense=(qi*exp(gleft))@(ki*exp(-gright)).swapaxes(-1,-2)
    if n=='fl052':dense=dense*x['beta'].reshape(-1,l//64,64,h,1).swapaxes(2,3)
    else:dense=dense*args['scale']
    index=xp.arange(64)//16
    valid=index[:,None]>index[None,:]
    result=xp.where(valid,dense,chunks('A'))
    return {'A':result.swapaxes(2,3).reshape(-1)}
def initialize_tri34(n,torch,args,buffers,slabs,guard):
    if n not in ('fl052','fl079','fl141'):return None
    assert args['T']%64==0 and args['BT']==64 and args['BC']==16 and not args['IS_VARLEN']
    def view(k):return buffers[k][guard:-guard].view(*args[k]['shape'])
    gates=('gi','ge') if n=='fl141'else ('g',)
    def chunks(k):return view(k).view(-1,64,args['H'],args['K'])
    raw=-chunks(gates[0]).abs()
    pref=raw.cumsum(1)
    chunks(gates[0]).copy_(pref if n=='fl052'else pref*1.4426950216)
    if n=='fl141':chunks('ge').copy_((pref-raw)*1.4426950216)
    for k in gates:slabs[k].copy_(buffers[k])
    if n=='fl052':
        # The Oja wrapper uses zeros. GLA/RWKV6 use empty and only write a strict subset.
        view('A').zero_()
        slabs['A'].copy_(buffers['A'])
    keys=('A','k','beta'if n=='fl052'else 'q',*gates)
    return expected34(n,args,{k:view(k).double()for k in keys},torch)
def check_tri34(n,torch,refs,slabs,guard,info,label,args):
    assert n in ('fl052','fl079','fl141')and set(refs)=={'A'}
    actual=slabs['A'].cpu()[guard:-guard].double()
    target=refs['A']
    # The full-buffer digest is checked against the JIT baseline in the worker.
    rows=torch.arange(64)//16
    untouched=rows[:,None]<=rows[None,:]
    def preserved(x):return x.view(-1,64,args['H'],64).transpose(1,2)[...,untouched]
    assert torch.equal(preserved(actual),preserved(target))
    torch.testing.assert_close(actual,target,atol=5.e-5,rtol=.002)
    info.setdefault('independent_fp64',{})[label]={'A':dict(count=target.numel(),written=target.numel()*6//16,
        untouched=target.numel()*10//16,max_error=float((actual-target).abs().max()),atol=5.e-5,rtol=.002)}
