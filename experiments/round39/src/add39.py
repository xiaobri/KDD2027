from reduce39 import groups,root,read,prior,ct,np,time,sys
import json
def save(path,**kw):
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**kw);tmp.replace(path)
GATE=['tail_full','tail_robust','tail_plain','tight1','tight2','tight3']
def policy(k,ht):
    tail=(1+np.cumsum(ht[0,::-1])[::-1])/(1+ht[0].sum())
    on=(k>=2)&(tail[k]<=.01)
    return [on]*3
def dist(k):
    return np.stack([np.bincount(x[:,0],minlength=102) for x in k])
def run(d,p):
    path=d/(p+'_extra.npz')
    if path.exists():return
    ptr=ct.c_void_p
    lib=ct.CDLL(str(root/'src/libreduce39.so'))
    lib.reduce39.argtypes=[ct.c_int]*3+[ptr]*9
    lib.reduce39.restype=ct.c_int
    with np.load(d/'seen.npz') as q:seen=q[p];cal=q['cal']
    k=seen[:,0];pos=seen[:,1];n=len(k)
    with np.load(d/'hold.npz') as q:
        at=int(q['at'])
        if p=='period':
            hr=q['rank'];ht=dist(cal[:,:at])
            gates=policy(cal[:,at:,0],ht)
            z=np.stack([np.where(v[:,:,None],hr[:,:,:,src],hr[:,:,:,ref]) for v,src,ref in zip(gates,[2,4,3],[0,0,1])],3)
            save(d/'challenge_tail.npz',rank=z,method=GATE[:3],coverage=np.stack(gates,2).mean(1))
    hist=dist(cal)
    pick=policy(k,hist)
    past=p=='period'
    if past:
        q=np.load(d/'earlier.npz')
        a=q['rank'];geo=q['geo'];dates=q['block']
        w=np.ones(n,'i');flags=np.empty(1,'u1')
    else:
        a=np.load(d/(p+'_scores.npy'),'r')
        geo=np.load(d/'geo.npz')['data'][int(p=='uniform')]
        with np.load(prior/d.name/'profile.npz') as v:
            dates=v['block'];w=v['weights']
            cut=np.load(prior/d.name/(p+'_sums.npz'))['cut']
            from round16.protocol import load
            e,r,_,_=load(d.name)
            flags=np.column_stack([v[p+'_gap'],v['repeat'],e[r,2]>=cut,v['sample']]).astype('u1')
    m=25
    y=np.array(a,copy=True)
    for j,(v,src,ref) in enumerate(zip(pick,[8,10,9],[7,7,6])):
        y[:,:,11+j]=np.where(v[:,None],a[:,:,src],a[:,:,ref])
    tight=np.load(d/(p+'_tight.npy'),'r')
    assert tight.shape==(n,5,3)
    y[:,:,14:17]=tight
    _,ix=np.unique(dates,return_inverse=True)
    ix=np.ascontiguousarray(ix.reshape(-1),'i')
    total=np.zeros((ix.max()+1,5,m,4))
    sub=np.zeros((len(groups),5,m+1,2))
    turn=np.zeros((5,3,m,4))
    x=[y,np.empty(1,'u1'),geo,w,ix,flags,total,sub,turn]
    assert all(z.flags.c_contiguous for z in x)
    err=lib.reduce39(n,m,1,*[z.ctypes.data for z in x])
    assert not err and np.all(sub[0,:,0,0]==w.sum())
    covered=(np.stack(pick,1)*w[:,None]).sum(0)
    valid=k-pos>=1;unseen=np.array([w[valid].sum(),w[valid&(k>=2)].sum(),w[(k>=1)&~valid].sum()])
    assert not ((k>=2)&~valid).any()
    # Exact same-coverage control uses the expected metric if each query is independently switched.
    save(path,total=total[:,:,11:17].copy(),sub=sub[:,:,12:18].copy(),turn=turn[:,:,11:17].copy(),
         method=GATE,coverage=covered/w.sum(),valid=unseen/w.sum(),cal_hist=hist)
    print(d.name,p,covered[1],w.sum(),flush=True)
if __name__=='__main__':
    pending={(d,p) for d in (root/'out').iterdir() if d.is_dir() for p in ['original','uniform','period']}
    while pending:
        for d,p in sorted(pending):
            if all((d/a).exists() for a in ('seen.npz','hold.npz','score.json','tight.json')):
                run(d,p);pending.remove((d,p))
        if pending:time.sleep(3)
