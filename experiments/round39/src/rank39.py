from model39 import *
from more38 import period
from round18.rank import coefficients
def geometry(p,q):
    # At lambda, every difference d_p + lambda*(d_q-d_p) must be strictly positive.
    x=p[:,:1]-p[:,1:];y=q[:,:1]-q[:,1:]
    hp=(x>0).all(1);hq=(y>0).all(1)
    dominated=((x<=0)&(y<=0)).any(1)
    strict=((x<0)&(y<0)).any(1)
    down=(x<=0)&(y>0)
    up=(x>0)&(y<=0)
    r=x/(x-y)
    low=torch.where(down,r,0.).amax(1)
    high=torch.where(up,r,1.).amin(1)
    ok=(~dominated)&(low<high)
    code=torch.where(hp,torch.where(hq,0,1),torch.where(hq,2,torch.where(ok,3,torch.where(dominated,4,5))))
    below=(x.min(1).values<0)&(y.min(1).values<0)
    near=(~dominated)&((high-low).abs()<1e-10)
    return (code+8*below+16*near+32*strict).byte()
def getmodel(g,s):
    t=flexible_read(OUT/g,f'fit{s}')
    ref=read_fit(g,s)
    assert list(t['methods'])==NEW
    assert np.array_equal(t['old'],coeff(ref))
    for k in ['pool','local','refit']:assert np.max(t[k+'_grad'])<1.e-5
    M=coefficients(ref,'cpu').numpy()[:,[3,4,5,6,7]]
    np.testing.assert_array_equal(t['old'],M[:,[4,3]])
    orig=np.column_stack([M,t['pool_w']])
    aux=np.zeros((31+24,7))
    for c in range(4):
        pos=c if c<3 else 6
        aux[:31,pos]=M[:,-1];aux[13:19,pos]=0.
        aux[31+6*c:37+6*c,pos]=M[13:19,-1]
    v=t['refit_w']
    aux[:13,3:6]=v[:13];aux[19:25,3:6]=v[13:19];aux[31:49,3:6]=v[19:]
    return ref,cuda(orig),cuda(t['local_w']),cuda(aux)
def shuffle(data,ids):
    take=torch.stack([permutation(data.p,ids,3900+i,i==4) for i in (1,2,3,4)],2)
    def pull(x):
        return x.gather(1,take.flatten(1)).view_as(take)
    s=pull(data.survival);d=pull(data.diversity)
    best,second=data.raw.topk(2,dim=1).values.split(1,1)
    rival=torch.where(data.raw==best,second,best)
    protected=corr.divide(data.raw[:,:,None]*s-rival[:,:,None],best[:,:,None])
    changed=(s!=data.survival[:,:,None])|(d!=data.diversity[:,:,None])
    protected=torch.where(s==data.survival[:,:,None],data.protected[:,:,None],protected)
    return protected,s,d,changed
def predict(f,h,a,z,m,fields):
    ref,coef,lc,aux=m
    data=corr.panel(f,z,a)
    x=design(data,h)
    off=offset(data,ref)
    raw=x@coef+off.unsqueeze(-1)
    old=raw[:,:,4]
    first=torch.stack([data.raw,z,corr.fixed_mixture(data,ref['fixed'])],2)
    l=local(data,x)@lc
    post=old.unsqueeze(-1)+.5*torch.tanh(2*l)
    gap,s,d,_=fields
    diff=x[:,:,8:9]
    other=torch.stack((gap,gap*diff,s,d,s*diff,d*diff),3).flatten(2)
    fake_score=x@aux[:31]+other@aux[31:]+off.unsqueeze(-1)
    allscores=torch.cat((first,raw,post,fake_score),2)
    geo=geometry(data.p,data.q)
    return rank(allscores),geo,allscores
def evaluate(f,h,a,z,ids,models,check=False):
    fields=shuffle(corr.panel(f,z[:,0],a),ids)
    ranks=[];groups=[]
    for s,m in enumerate(models):
        r,y,scores=predict(f,h,a,z[:,s],m,fields)
        if check:assert torch.isfinite(scores).all()
        ranks.append(r);groups.append(y)
        del scores
    return torch.stack(ranks,1),torch.stack(groups,1),fields[-1]
def verify(g,model):
    d=OUT/g
    path=d/'earlier.npz'
    if path.exists():return
    rows,ids,f,h,z,a,mask=period(g)
    ii=np.flatnonzero(mask);prior=flexible_read(R38/g,'period')
    assert np.array_equal(rows[ii],prior['rows']) and prior['train']<prior['first']<=prior['last']<prior['test']
    ranks=np.empty((len(ii),5,len(ALL)),'u1')
    codes=np.empty((len(ii),5),'u1')
    for l in range(0,len(ii),8192):
        sl=slice(l,l+8192);i=ii[sl]
        q,b,_=evaluate(*map(cuda,[f[i],h[i],a[i],z[i],ids[i]]),model,l==0)
        ranks[sl]=q.cpu().numpy();codes[sl]=b.cpu().numpy()
    np.testing.assert_array_equal(ranks[:,:,[0,1,7]],prior['rank'][:,:,:3])
    save(path,rank=ranks,geo=codes,block=prior['block'],methods=ALL)
    print(g,'past',len(ii),flush=True)
@torch.inference_mode()
def run(g):
    d=OUT/g
    if (d/'score.json').exists():return
    start=time.time();models=[getmodel(g,s) for s in range(5)]
    verify(g,models)
    e,r,o,m=load(g);n,w=o.shape
    (u,flow,age),hh,zz,ref=common(g)
    paths,output=batches(d,'scores',n,ALL)
    geo=np.empty((2,n,5),'u1')
    diffs=np.zeros((2,8),int);changes=np.zeros((2,3,4))
    batch=8192
    torch.cuda.reset_peak_memory_stats()
    for i in range(0,n,batch):
        sl=slice(i,min(n,i+batch))
        F,A,M=map(cuda,(flow[sl],age[sl],m[sl]))
        for j,p in enumerate(PANELS):
            f=pick(F,j,w);a=pick(A,j,w)
            z=cuda(np.stack([x[sl] for x in zz[j]],axis=1))
            pred,code,c=evaluate(f,cuda(hh[j][sl]),a,z,cuda([o,u][j][sl]),models,i==0)
            changes[j]+=torch.stack([M.double()@v.double() for v in [c.any(1),c[:,0],c.double().mean(1)]]).cpu().numpy()
            y=pred.cpu().numpy();a1=code.cpu().numpy()
            diffs[j]+=(y[:,:,:8]!=ref[j][sl][:,:,[0,1,2,6,7,8,9,10]]).sum((0,1))
            output[j][sl]=y;geo[j,sl]=a1
            assert not ((y[:,:,2]==2)&((a1&7)>=4)).any()
        if i%(batch*40)==0 or sl.stop==n:print(g,sl.stop,n,round(time.time()-start,1),'diff',diffs.tolist(),flush=True)
        if diffs.sum():raise ValueError(diffs)
    flush(paths,output)
    save(d/'geo.npz',data=geo)
    writej(d/'score.json',dict(g=g,n=n,events=int(m.sum()),device=int(os.environ['CUDA_VISIBLE_DEVICES']),methods=ALL,
           seconds=time.time()-start,peak=torch.cuda.max_memory_allocated(),err=diffs.tolist(),changed=(changes/m.sum()).tolist()))
if __name__=='__main__':
    setup()
    for g in sys.argv[1:]:
        while not (OUT/g/'fit4.npz').exists():time.sleep(3)
        run(g);gc.collect();torch.cuda.empty_cache()
