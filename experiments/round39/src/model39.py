"""Frozen A10, matched controls, matched feature interventions and environment objectives."""
from common39 import *
from round18.fit import FIELDS,ALL_FIELDS
from scipy.optimize import minimize
OPS=['full','plain']
POOL=['pool','robust','rescue','both']
NMODELS=[a+'_'+b for a in POOL for b in OPS]
NEW=NMODELS+['local_full','local_plain']+[f'perm{i}' for i in range(1,4)]+[f'refit{i}' for i in range(1,4)]+['broad']
FROZEN=['ppr','sum8','fixed','counts','no_flow','no_margin','A9','A10']
ALL=FROZEN+NEW
def coeff(ref):
    b=np.zeros((31,2))
    for j,key in enumerate(['full','matched']):
        for name,v in ref['models'][key]['coef'].items():b[ALL_FIELDS.index(name),j]=v
    return b
def offset(data,ref):
    return (corr.fixed_mixture(data,ref['fixed'])+corr.EPS).log()
def halves(data):
    hp=data.raw[:,0:1]>data.raw[:,1:].amax(1,keepdim=True)
    hq=data.logits[:,0:1]>data.logits[:,1:].amax(1,keepdim=True)
    return (~(hp|hq)).squeeze(1)
def local(data,x):
    losing=(data.raw<data.raw.amax(1,keepdim=True))&(data.logits<data.logits.amax(1,keepdim=True))
    return torch.cat([x[:,:,13:19],x[:,:,25:31]],2)*losing[:,:,None]
def duplicated(ids):
    z,order=ids.sort(1)
    adj=z[:,1:]==z[:,:-1]
    mark=torch.zeros_like(z,dtype=torch.bool)
    mark[:,1:]|=adj;mark[:,:-1]|=adj
    return torch.zeros_like(mark).scatter_(1,order,mark)
def permutation(p,ids,s,broad=False,legacy=False):
    # Tie breaking is independent of candidate position. Fixed integer hash per target ID.
    u=ids.long()+s*100003
    u=((u^(u>>16))*0x45d9f3b)&0xffffffff
    u=((u^(u>>16))*0x45d9f3b)&0xffffffff
    u=u^(u>>16)
    bucket=(p>0).long() if broad else torch.where(p>0,(-torch.log2(p)).floor().long().clamp(0,2047),2048)
    if not legacy:
        lock=duplicated(ids)
        bucket=bucket.masked_fill(lock,4096)
    ordered=((bucket<<32)+u).argsort(1)
    group=bucket.gather(1,ordered)
    # Rotate each nonempty stratum, with singletons fixed.
    pos=torch.arange(ids.shape[1],device=ids.device)[None,:]
    start=torch.where(group!=group.roll(1,1),pos,0).cummax(1).values
    dest=torch.where((pos+1<ids.shape[1])&(group==group.roll(-1,1)),pos+1,start)
    donor=ordered.gather(1,dest)
    take=torch.empty_like(donor).scatter_(1,ordered,donor)
    return take if legacy else torch.where(lock,pos,take)
def fake(data,ids,s,broad=False):
    take=permutation(data.p,ids,3900+s,broad)
    sur=data.survival.gather(1,take)
    div=data.diversity.gather(1,take)
    margin=corr.gap(data.raw,data.raw*(1-sur))
    delta=corr.divide(data.q-data.p,data.q+data.p)
    return torch.stack([margin,margin*delta,sur,div,sur*delta,div*delta],2)
def masks():
    a=np.ones((31,2))
    a[25:,0]=0;a[13:19,1]=0
    return a
def prepare(d,g):
    root=R17/g
    q=flexible_read(d,'env')
    row=arr(root,'cal_rows')
    assert np.array_equal(row,q['rows'])
    ids=arr(root,'cal_ids')
    def merge(k,y):
        a=arr(root,'cal_'+k)
        H=a.copy();D=a.copy()
        H[:,1:11]=y[:,1:11];D[:,11:21]=y[:,11:21]
        return cuda(np.concatenate([a,H,D],axis=0))
    f,h,a=[merge(k,q[k]) for k in ('flow','counts','age')]
    return row,cuda(ids),q,f,h,a,merge
def precond(x,off,mask):
    n,w,d=x.shape
    p=off.softmax(1)
    center=(p[:,None,:]@x).squeeze(1)
    flat=x.flatten(0,1)
    cov=((flat.T@(p.reshape(-1,1)*flat)-center.T@center)/n).cpu().numpy()
    cov=(cov+cov.T)*.5+np.eye(d)*.001
    T=np.zeros((mask.shape[1],d,d))
    for j,m in enumerate(mask.T):
        ix=np.ix_(m.astype(bool),m.astype(bool))
        T[j][ix]=np.linalg.inv(np.linalg.cholesky(cov[ix])).T
    return cuda(T)
def fit_models(x,off,old,mask,configs,miss,E=3,temp=.02):
    # x is ordered by environment, all methods have independent parameters.
    n,w,d=x.shape;b=n//E;K=len(configs)
    assert n==E*b and mask.shape==(d,K)
    T=precond(x,old,mask)
    V=x.flatten(0,1)
    pen=cuda(mask)
    wt=torch.stack([1.+3.*miss.double() if 'rescue' in key or 'both' in key else torch.ones_like(miss,dtype=torch.float64) for key in configs],1).reshape(E,b,K)
    wt/=wt.sum(1,keepdim=True)
    ref=(-(old.log_softmax(1)[:,0].reshape(E,b,1))*wt).sum(1)
    worst=torch.tensor([('robust' in key or 'both' in key) for key in configs],device=x.device)
    def obj(c,final=False):
        theta=torch.bmm(T,cuda(c).view(K,d,1)).squeeze(2).T
        scores=(V@theta).view(n,w,K)+off[:,:,None]
        lp=scores.log_softmax(1)
        risk=(-lp[:,0].view(E,b,K)*wt).sum(1)
        reg=risk-ref
        weights=torch.where(worst,(reg/temp).softmax(0),1./E)
        out=torch.where(worst,temp*(torch.logsumexp(reg/temp,0)-np.log(E)),reg.mean(0))+.0005*theta.square().sum(0)
        res=lp.exp()
        res[:,0]-=1.
        res*=((weights[:,None,:]*wt).view(n,1,K))
        grad=(V.T@res.flatten(0,1)+.001*theta)*pen
        if final:return dict(w=theta.cpu().numpy(),grad=grad.abs().amax(0).cpu().numpy(),risk=risk.cpu().numpy(),ref=ref.cpu().numpy(),alpha=weights.cpu().numpy())
        chain=torch.bmm(T.transpose(1,2),grad.T.unsqueeze(2))
        return out.sum().item(),chain.cpu().numpy().ravel()
    result=minimize(obj,np.zeros(K*d),method='L-BFGS-B',jac=True,options=dict(ftol=1e-14,gtol=1e-8,maxiter=600,maxls=45,maxcor=25))
    res=obj(result.x,True)
    assert np.isfinite(res['w']).all() and res['grad'].max()<1e-5,(result.message,result.nit,res['grad'])
    return dict(res,it=result.nit)
@torch.inference_mode()
def fit(g):
    d=OUT/g;root=R17/g
    row,ids,q,f,h,a,merge=prepare(d,g)
    n=len(row)
    for s in range(5):
        file=d/f'fit{s}.npz'
        if file.exists():continue
        start=time.time()
        ref=read_fit(g,s)
        z=merge(f'logits_{s}',q['scores'][:,s])
        data=corr.panel(f,z,a)
        off=offset(data,ref);x=design(data,h)
        miss=halves(data)
        old=x@cuda(coeff(ref)[:,0])+off
        pooled=fit_models(x,off,old,np.tile(masks(),4),NMODELS,miss)
        small=fit_models(local(data,x),old,old,np.repeat(np.eye(2),6,0),['both']*2,miss)
        cal=corr.panel(f[:n],z[:n],a[:n])
        feats=torch.cat([x[:n,:,:13],x[:n,:,19:25]]+[fake(cal,ids,j) for j in range(1,4)],2)
        mask=np.vstack([np.ones((19,3)),np.repeat(np.eye(3),6,0)])
        placebo=fit_models(feats,off[:n],old[:n],mask,['U']*3,miss[:n],1)
        models={'pool':pooled,'local':small,'refit':placebo}
        save(file,**{k+'_'+a:v for k,rec in models.items() for a,v in rec.items()},methods=NEW,seed=s,old=coeff(ref),
          rate=miss.double().reshape(3,-1).mean(1).cpu().numpy(),device=int(os.environ['CUDA_VISIBLE_DEVICES']))
        print(g,s,[v['it'] for v in models.values()],max(v['grad'].max() for v in models.values()),round(time.time()-start,2),flush=True)
        del data,x,feats,off,z,cal,old
if __name__=='__main__':
    setup()
    for g in sys.argv[1:]:
        while not (OUT/g/'env.npz').exists():time.sleep(3)
        fit(g);gc.collect();torch.cuda.empty_cache()
