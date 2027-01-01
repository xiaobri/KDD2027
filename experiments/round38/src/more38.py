from extra38 import *
from rank38 import read_models
from concurrent.futures import ThreadPoolExecutor
import gc
MEDIA=['Flickr','YouTube','Reddit','LastFM']
def period(g):
    if g in MEDIA:
        d=R16.parent/'round25/checks'/g
        r,ids,flow,h,z,a,mask=[arr(d,k) for k in ('rows','uniform','joint','uniform_count','uniform_logits','ages','fresh')]
        return r,ids,flow[:,101:,:3],h,z,select(a,'uniform',101),mask
    d=R16.parent/'round30/checks'/g/'period'
    r,ids,flow,h,z,a=[arr(d,k) for k in ('rows','ids','flow','counts','logits','age')]
    return r,ids,flow,h,z,a,np.ones(len(r),bool)
def shift(x,m,extv):
    # Candidate population vs marked positives for diagnostics only.
    feats=np.stack((x[:,:,0],x[:,:,1],x[:,:,4],x[:,:,5],x[:,:,12]>0,extv[:,:,:4].max(2)>0),axis=2)
    return np.stack([(feats[:,0]*m[:,None]).sum(0),(feats[:,1:].mean(1)*m[:,None]).sum(0),np.full(6,m.sum())])
def infer(f,z,a,h,x,y,refs,models,s,base_models=None):
    ref=refs[s]
    base,xx,off=features(f,z,a,h,x,ref)
    old=reference(base,off,ref)
    zs=extra_features(base,xx,y)
    extended=more_scores(base,zs,off,old,models[s])
    if base_models is None:return rank(extended),rank(old)
    basic=build(base,xx,off,base_models[s])
    return torch.cat([torch.stack([rank(f[:,:,0]),rank(z),rank(old)],1),rank(basic),rank(extended)],dim=1)
@torch.inference_mode()
def validate(g,index,e,train,test,refs,base_models,models):
    r,ids,f,h,z,a,mask=period(g)
    assert r.min()>=train and r.max()<test and np.array_equal(ids[:,0],e[r,1])
    assert e[r,2].max()<e[test,2] and e[train-1,2]<e[r,2].min()
    ii=np.flatnonzero(mask)
    names=['ppr','sum8','A10',*MODELS,*ADDED]
    scores=np.empty((len(ii),5,len(names)),'u1')
    for l in range(0,len(ii),6144):
        sl=slice(l,l+6144);i=ii[sl]
        x,y=index.query(r[i],ids[i]),index.more(r[i],ids[i])
        flow,age,hist,logits,v,q=map(cuda,(f[i],a[i],h[i],z[i],x,y))
        scores[sl]=torch.stack([infer(flow,logits[:,s],age,hist,v,q,refs,models,s,base_models) for s in range(5)],dim=1).cpu().numpy()
    assert scores.min()>=2 and scores.max()<=202
    save(OUT/g/'period.npz',rank=scores,methods=names,block=blocks(g,e[r[ii],2]),rows=r[ii],
         train=e[train-1,2],first=e[r[ii],2].min(),last=e[r[ii],2].max(),test=e[test,2])
    print('period',g,len(ii),flush=True)
@torch.inference_mode()
def run(g):
    d=OUT/g
    if (d/'extra.json').exists():return
    refs,base_models=read_models(g)
    models=more_models(g)
    e,r,o,m=load(g);n,w=o.shape
    start=time.time()
    index=Context(g,e,e[:,:2].max()+1,18)
    print('index',g,n,round(time.time()-start,2),flush=True)
    if not (d/'period.npz').exists():
        validate(g,index,e,refs[0]['split']['train_end'],int(r.min()),refs,base_models,models)
    ua=arr(R16/g,'uniform_ids');flow=arr(R16/g,'test_flow');age=arr(R16/g,'age')
    hh=[np.load(counts_file(g,p),'c') for p in PANELS]
    zz=[[arr(R17/g,f'{p}_logits_{s}') for s in range(5)] for p in PANELS]
    ref_r=[arr(R18/g,p+'_rank2') for p in PANELS]
    dest=[d/(p+'_extra.npy') for p in PANELS]
    out=[np.lib.format.open_memmap(path.with_suffix('.tmp.npy'),mode='w+',dtype='u1',shape=(n,5,len(ADDED))) for path in dest]
    batchsize=int(os.getenv('BATCH',6144))
    mis=np.zeros((2,5),int)
    stats=np.zeros((3,3,6))
    flags=np.empty((n,3),'u1')
    calrow=arr(R17/g,'cal_rows');calids=arr(R17/g,'cal_ids')
    cal=index.query(calrow,calids)
    assert np.array_equal(cal,np.load(d/'cal.npz')['raw'])
    stats[0]=shift(cal,np.ones(len(calrow)),index.more(calrow,calids))
    torch.cuda.reset_peak_memory_stats()
    def get(i):
        sl=slice(i,min(n,i+batchsize))
        ids=np.column_stack([o[sl],ua[sl,1:]])
        v=index.query(r[sl],ids);u=index.more(r[sl],ids)
        flags[sl,0]=(u[:,0,:4]>0).any(1)
        flags[sl,1]=(u[:,:w,:4]>0).any((1,2))
        flags[sl,2]=(u[:,w:,:4]>0).any((1,2))|flags[sl,0]
        stats[1]+=shift(v[:,:w],m[sl],u[:,:w])
        stats[2]+=shift(select(v,'uniform',w),m[sl],select(u,'uniform',w))
        return sl,v,u
    checkpoint=0
    with ThreadPoolExecutor(1) as pool:
        future=pool.submit(get,0)
        for i in range(0,n,batchsize):
            sl,v,u=future.result()
            if sl.stop<n:future=pool.submit(get,sl.stop)
            gf,ga,gv,gu=map(cuda,(flow[sl],age[sl],v,u))
            for j,p in enumerate(PANELS):
                def panel(z):
                    return z[:,:w] if j==0 else torch.cat((z[:,:1],z[:,w:]),dim=1)
                f,a,x,y=map(panel,(gf,ga,gv,gu))
                h=cuda(hh[j][sl])
                batch=[infer(f,cuda(zz[j][s][sl]),a,h,x,y,refs,models,s) for s in range(5)]
                output,base=zip(*batch)
                out[j][sl]=torch.stack(output,1).cpu().numpy()
                mis[j]+=(torch.stack(base,1).cpu().numpy()!=ref_r[j][sl,:,10]).sum(0)
            if sl.stop>=checkpoint or sl.stop==n:
                print('progress',g,sl.stop,n,'s',round(time.time()-start,1),'mismatch',mis.sum(),flush=True)
                checkpoint=sl.stop+300000
    index.close()
    for q,path in zip(out,dest):
        q.flush();path.with_suffix('.tmp.npy').replace(path)
    save(d/'shifts.npz',sums=stats,flags=flags)
    (d/'extra.json').write_text(json.dumps(dict(g=g,n=n,diff=mis.tolist(),methods=ADDED,device=int(os.environ['CUDA_VISIBLE_DEVICES']),
            seconds=time.time()-start,peak=torch.cuda.max_memory_allocated()),indent=2))
if __name__=='__main__':
    setup()
    for g in sys.argv[1:]:
        while not (OUT/g/'morefit_4.npz').exists():time.sleep(2)
        run(g);gc.collect();torch.cuda.empty_cache()
