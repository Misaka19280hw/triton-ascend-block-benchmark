"""Global causal attention reference. No chunk sweep or streaming recurrence."""
def simple_math31(args,x,xp):
    q,k,v=[x[key].swapaxes(1,2)for key in ('q','k','v')]
    b,t,h=args['B'],args['T'],args['H']
    g=x['g'].reshape(b,t//128,128,h)
    # Only terminal local prefix sums contribute to subsequent chunks.
    base=g[:,:,-1:,:]
    gate=(g+base.cumsum(1)-base).reshape(b,t,h).swapaxes(1,2)
    weights=xp.tril((q@k.swapaxes(-1,-2))*args['scale']*xp.exp2(gate[...,None]-gate[...,None,:]))
    return {'o':(weights@v).swapaxes(1,2).reshape(-1)}
def initialize_simple31(n,torch,args,buffers,slabs,guard):
    if n!='fl147':return None
    assert args['BT']==128 and args['T']%128==0 and args['BK']==args['K']
    assert args['USE_G'] and not args['OUTPUT_ATTENTIONS'] and not args['IS_VARLEN']
    def view(key):return buffers[key][guard:-guard].view(*args[key]['shape'])
    gate=view('g').view(-1,128,args['H'])
    gate.copy_((-gate.abs()).cumsum(1)*1.4426950216)
    slabs['g'].copy_(buffers['g'])
    return simple_math31(args,{k:view(k).double()for k in ('q','k','v','g')},torch)
def check_simple31(n,torch,refs,slabs,guard,info,label):
    assert n=='fl147' and set(refs)=={'o'}
    target=refs['o']
    found=slabs['o'].cpu()[guard:-guard].double()
    torch.testing.assert_close(found,target,atol=5.0e-5,rtol=.002)
    info.setdefault('independent_fp64',{})[label]={'o':dict(count=target.numel(),max_error=float((found-target).abs().max()),atol=5.e-5,rtol=.002)}
