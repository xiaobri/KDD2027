"""Host-side rank and interpolation checks and reproducible case selection."""
import rank39 as R
from rank39 import *
import scipy.stats
def cpu(x):
    return torch.from_numpy(np.array(x,copy=True))
def numeric(p,q):
    a=p.astype(np.longdouble);b=q.astype(np.longdouble)
    x=a[:,1:]-a[:,:1];y=b[:,1:]-b[:,:1]
    # Equivalent two-dimensional separation using odds t=lambda/(1-lambda).
    left=np.zeros_like(x)
    right=np.full_like(x,np.inf)
    np.divide(x,-y,out=left,where=(x>=0)&(y<0))
    np.divide(-x,y,out=right,where=(x<0)&(y>0))
    dom=((x>=0)&(y>=0)).any(1)
    hp=(x<0).all(1);hq=(y<0).all(1)
    ok=left.max(1)<right.min(1)
    return np.select([hp&hq,hp,hq,dom,ok],[0,1,2,4,3],default=5)
def example(g,p,x,candidates,stream,orig,seed,v,ref,ix,ranks,code,m):
    data=corr.panel(v[0],v[3][:,seed],v[2])
    P=data.p.numpy();Q=data.q.numpy()
    win=(P[:,1:]>P[:,:1]+1e-6)&(Q[:,1:]>Q[:,:1]+1e-6)
    valid=win.any(1)&(ranks[:,7]==2)&(ranks[:,6]>2)&(ranks[:,21:24].min(1)>2)&(ranks[:,18:21].min(1)>2)
    if not valid.any():return None
    a=design(data,v[1]).numpy()
    beta=m[1][:,4].numpy()
    off=offset(data,ref).numpy()
    for i in np.flatnonzero(valid):
        for j in np.flatnonzero(win[i])+1:
            u=(a[i,0]-a[i,j])*beta
            origin=off[i,0]-off[i,j]
            delta=origin+u.sum()
            if delta<.001 or delta-u[13:19].sum()>-.001:continue
            return dict(graph=g,panel=p,seed=seed,list_index=int(ix[i]),event_row=int(x[i]),time=int(stream[x[i],2]),
                        src=int(stream[x[i],0]),positive=int(candidates[i,0]),challenger=int(candidates[i,j]),column=int(j),mult=int(orig[i]),
                        p0=P[i,0],q0=Q[i,0],p1=P[i,j],q1=Q[i,j],a9=float(ranks[i,6]/2),a10=1,
                        perm=(ranks[i,18:21]/2).tolist(),refit=(ranks[i,21:24]/2).tolist(),
                        offset=origin,score=u[:13].sum(),protected=u[13:15].sum(),routes=u[15:19].sum(),
                        counts=u[19:25].sum(),margin=delta,without=delta-u[13:19].sum())
@torch.inference_mode()
def run(g):
    d=OUT/g
    if (d/'check.json').exists():return
    e,r,o,m=load(g);n,w=o.shape
    models=[R.getmodel(g,s) for s in range(5)]
    (u,f,a),hh,zz,ref=common(g)
    audits={}
    for j,p in enumerate(PANELS):
        rank=arr(d,p+'_scores')
        geo=np.load(d/'geo.npz')['data'][j]
        ix=np.unique(np.linspace(0,n-1,128,dtype=int))
        ids=[o,u][j]
        def data_at(ii):
            return list(map(cpu,[select(f[ii],p,w),hh[j][ii],select(a[ii],p,w),np.stack([z[ii] for z in zz[j]],1),ids[ii]]))
        v=data_at(ix)
        pred,code,_=R.evaluate(*v,models,check=True)
        diff=int((pred.numpy()!=rank[ix]).sum())
        assert np.array_equal(code.numpy(),geo[ix])
        z1=R.shuffle(corr.panel(v[0],v[3][:,0],v[2]),v[4])
        rev=[a.flip(1) for a in v[:3]]+[v[3].flip(2),v[4].flip(1)]
        z2=R.shuffle(corr.panel(rev[0],rev[3][:,0],rev[2]),rev[4])
        largest=0.
        for s,model in enumerate(models):
            pp=corr.panel(v[0],v[3][:,s],v[2])
            idx=numeric(pp.p.numpy(),pp.q.numpy())
            assert np.array_equal(idx,geo[ix,s]&7)
            res=R.predict(*v[:3],v[3][:,s],model,z1)[2]
            revscore=R.predict(*rev[:3],rev[3][:,s],model,z2)[2].flip(1)
            largest=max(largest,(res-revscore).abs().max().item())
            direct=scipy.stats.rankdata(-res.numpy(),axis=1)[:,0,:]*2
            np.testing.assert_array_equal(direct,pred[:,s].numpy())
        case=None
        for s in range(5):
            if case:break
            val=(geo[:,s]&32)>0
            val&=(rank[:,s,7]==2)&(rank[:,s,6]>2)
            ii=np.flatnonzero(val)[:512]
            if not len(ii):continue
            case=example(g,p,r[ii],ids[ii],e,m[ii],s,data_at(ii),models[s][0],ii,rank[ii,s],geo[ii,s],models[s])
        assert largest<1e-10 and diff==0,(g,p,largest,diff)
        audits[p]=dict(positions=pred.numel(),checks=code.numel(),rank_err=diff,permutation_error=largest,case=case)
    writej(d/'check.json',audits)
    print(g,'rank and odds checks passed',flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    R.cuda=cpu
    for g in sys.argv[1:]:run(g)
