from model39 import *
from rank39 import geometry
HOLD=['U_full','U_plain']+NMODELS+['local_full','local_plain']
@torch.inference_mode()
def run(g):
    d=OUT/g
    if (d/'hold.npz').exists():return
    start=time.time()
    row,ids,q,f,h,a,merge=prepare(d,g)
    ts=np.load(R38/g/'cal.npz')['stamp'];n=len(row)
    assert np.array_equal(row,np.load(R38/g/'cal.npz')['rows']) and (np.diff(ts)>=0).all()
    at=np.searchsorted(ts,ts[n*3//4])
    if at==0:at=np.searchsorted(ts,ts[0],side='right')
    assert ts[at-1]<ts[at]
    ii=np.arange(3*n).reshape(3,n)
    tr=cuda(ii[:,:at].ravel());te=cuda(ii[:,at:].ravel())
    sets=[];ranks=[];codes=[];weights=[];grads=[];alphas=[]
    for s in range(5):
        z=merge(f'logits_{s}',q['scores'][:,s])
        weight=corr.select_weight(corr.panel(f[:at],z[:at],a[:at]),False)
        weights.append(weight)
        data=corr.panel(f,z,a)
        x=design(data,h)
        off=(corr.fixed_mixture(data,weight)+corr.EPS).log()
        miss=halves(data)
        ref=fit_models(x[:at],off[:at],off[:at],masks(),['u','u'],miss[:at],1)
        base=x@cuda(ref['w'])+off[:,:,None]
        old=base[:,:,0]
        large=fit_models(x[tr],off[tr],old[tr],np.tile(masks(),4),NMODELS,miss[tr])
        loc=local(data,x)
        small=fit_models(loc[tr],old[tr],old[tr],np.repeat(np.eye(2),6,0),['both']*2,miss[tr])
        ztest=torch.cat([base[te],x[te]@cuda(large['w'])+off[te][:,:,None],old[te][:,:,None]+.5*torch.tanh(2*(loc[te]@cuda(small['w'])))],2)
        ranks.append(rank(ztest).reshape(3,n-at,-1).cpu().numpy())
        codes.append(geometry(data.p[te],data.q[te]).reshape(3,n-at).cpu().numpy())
        grads.append(max(t['grad'].max() for t in (ref,large,small)))
        alphas.append(large['alpha'])
        sets.append(np.concatenate([ref['w'].ravel(),large['w'].ravel(),small['w'].ravel()]))
        del x,data,base,loc,ztest,old,z
    save(d/'hold.npz',rank=np.stack(ranks,2),geo=np.stack(codes,2),methods=HOLD,at=at,stamp=ts,weights=weights,grad=grads,
         fits=sets,alpha=alphas,device=int(os.environ['CUDA_VISIBLE_DEVICES']))
    print(g,at,n-at,max(grads),round(time.time()-start,1),flush=True)
if __name__=='__main__':
    setup()
    for g in sys.argv[1:]:
        while not (OUT/g/'env.npz').exists():time.sleep(3)
        run(g);gc.collect();torch.cuda.empty_cache()
