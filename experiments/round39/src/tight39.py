from rank39 import *
def tight(f,h,a,z,ids,src,models,legacy=False):
    first=corr.panel(f,z[:,0],a)
    p=first.p
    special=(ids==src[:,None])|(f[:,:,1]<=0)|(p<=0)
    if not legacy:special|=duplicated(ids)
    a1=(-p.clamp_min(1.e-300).log2()).floor().long().clamp(0,1023)
    raw=first.raw
    best=raw.amax(1,keepdim=True)
    def hashed(seed):
        u=ids.long()+seed*100003
        for _ in range(2):u=((u^(u>>16))*0x45d9f3b)&0xffffffff
        return u^(u>>16)
    rand=torch.stack([hashed(3910+i) for i in range(3)],2)
    pos=torch.arange(p.shape[1],device=ids.device)[None,:,None]
    total=[];counts=[];checks=[]
    for j,(ref,coef,_,_) in enumerate(models):
        data=corr.panel(f,z[:,j],a)
        old=base(data,h,ref)
        b=(-data.q.clamp_min(1.e-300).log2()/2).floor().long().clamp(0,1023)
        cell=(a1*1024+b).masked_fill(special,1048576)
        ordered=((cell[:,:,None]<<32)+rand).argsort(1)
        group=cell[:,:,None].expand(-1,-1,3).gather(1,ordered)
        start=torch.where(group!=group.roll(1,1),pos,0).cummax(1).values
        dest=torch.where((pos+1<ids.shape[1])&(group==group.roll(-1,1)),pos+1,start)
        donor=ordered.gather(1,dest)
        take=torch.where(special[:,:,None],pos,torch.empty_like(donor).scatter_(1,ordered,donor))
        def pull(m):return m[:,:,None].expand(-1,-1,3).gather(1,take)
        ds=pull(first.survival)-first.survival[:,:,None]
        dd=pull(first.diversity)-first.diversity[:,:,None]
        diff=corr.divide(data.q-data.p,data.q+data.p)[:,:,None]
        dm=corr.divide(raw[:,:,None]*ds,best[:,:,None])
        beta=coef[13:19,4]
        change=(beta[0]+beta[1]*diff)*dm+(beta[2]+beta[4]*diff)*ds+(beta[3]+beta[5]*diff)*dd
        changed=(ds!=0)|(dd!=0)
        counts.append(torch.stack([changed.any(1),changed[:,0]],2))
        total.append(rank(old[:,:,None]+change));checks.append(rank(old))
    return torch.stack(total,1),torch.stack(counts,1),torch.stack(checks,1)
@torch.inference_mode()
def run(g):
    d=OUT/g
    if (d/'tight.json').exists():return
    e,r,o,m=load(g);n,w=o.shape
    models=[getmodel(g,s) for s in range(5)]
    start=time.time()
    (u,f,a),hh,zz,ref=common(g)
    rr,ids,fp,hp,zp,ap,mask=period(g)
    ii=np.flatnonzero(mask)
    stats={}
    for j,p in enumerate(['period','original','uniform']):
        path=d/(p+'_tight.npy')
        cnt=len(ii) if not j else n
        store=np.lib.format.open_memmap(path.with_suffix('.tmp.npy'),mode='w+',dtype='u1',shape=(cnt,5,3))
        check=np.load(d/'earlier.npz')['rank'][:,:,7] if not j else ref[j-1][:,:,10]
        mass=np.zeros((3,2))
        for k in range(0,cnt,6144):
            sl=slice(k,min(k+6144,cnt))
            if not j:
                i=ii[sl]
                data=fp[i],hp[i],ap[i],zp[i],ids[i],e[rr[i],0]
                wt=np.ones(len(i))
            else:
                data=select(f[sl],p,w),hh[j-1][sl],select(a[sl],p,w),np.stack([t[sl] for t in zz[j-1]],1),[o,u][j-1][sl],e[r[sl],0]
                wt=m[sl].astype(float)
            pred,exposure,old=tight(*map(cuda,data),models)
            assert np.array_equal(old.cpu().numpy(),check[sl])
            store[sl]=pred.cpu().numpy()
            mass+=(cuda(wt)@exposure.double().mean(1).flatten(1)).reshape(3,2).cpu().numpy()
            if not k%614400 or sl.stop==cnt:print(g,p,sl.stop,cnt,round(time.time()-start,1),flush=True)
        store.flush();path.with_suffix('.tmp.npy').replace(path)
        stats[p]=(mass/(cnt if not j else m.sum())).tolist()
    writej(d/'tight.json',dict(methods=['tight1','tight2','tight3'],coverage=stats,device=int(os.environ['CUDA_VISIBLE_DEVICES']),seconds=time.time()-start))
if __name__=='__main__':
    setup()
    for g in sys.argv[1:]:run(g);gc.collect();torch.cuda.empty_cache()
