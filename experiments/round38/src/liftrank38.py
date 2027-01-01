from lift38 import *
from more38 import period
from rank38 import read_models
from concurrent.futures import ThreadPoolExecutor
import gc
ADDED=NAMES_L
def infer(f,z,a,h,x,refs,models,s):
    X,old=buildlift(f,z,a,h,x,refs[s])
    return rank(old.unsqueeze(-1)+.5*torch.tanh(2*(X@models[s]))),rank(old)
@torch.inference_mode()
def validate(g,index,e,train,test,refs,base_models,models):
    r,ids,f,h,z,a,mask=period(g)
    assert r.min()>=train and r.max()<test and np.array_equal(ids[:,0],e[r,1])
    assert e[r,2].max()<e[test,2] and e[train-1,2]<e[r,2].min()
    ii=np.flatnonzero(mask)
    names=ADDED
    scores=np.empty((len(ii),5,len(names)),'u1')
    for l in range(0,len(ii),6144):
        sl=slice(l,l+6144);i=ii[sl]
        x=index.raw(r[i],ids[i])
        flow,age,hist,logits,v=map(cuda,(f[i],a[i],h[i],z[i],x))
        scores[sl]=torch.stack([infer(flow,logits[:,s],age,hist,v,refs,models,s)[0] for s in range(5)],dim=1).cpu().numpy()
    assert scores.min()>=2 and scores.max()<=202
    save(OUT/g/'period_lift.npz',rank=scores,methods=names,block=blocks(g,e[r[ii],2]),rows=r[ii],
         train=e[train-1,2],first=e[r[ii],2].min(),last=e[r[ii],2].max(),test=e[test,2])
    print('period',g,len(ii),flush=True)
@torch.inference_mode()
def run(g):
    d=OUT/g
    if (d/'lift.json').exists():return
    refs,base_models=read_models(g)
    models=[cuda(np.load(d/f'liftfit_{s}.npz')['w']) for s in range(5)]
    e,r,o,m=load(g);n,w=o.shape
    start=time.time()
    index=Lift(g,e,e[:,:2].max()+1,14)
    print('index',g,n,round(time.time()-start,2),flush=True)
    if not (d/'period_lift.npz').exists():
        validate(g,index,e,refs[0]['split']['train_end'],int(r.min()),refs,base_models,models)
    ua=arr(R16/g,'uniform_ids');flow=arr(R16/g,'test_flow');age=arr(R16/g,'age')
    hh=[np.load(counts_file(g,p),'c') for p in PANELS]
    zz=[[arr(R17/g,f'{p}_logits_{s}') for s in range(5)] for p in PANELS]
    ref_r=[arr(R18/g,p+'_rank2') for p in PANELS]
    dest=[d/(p+'_lift.npy') for p in PANELS]
    out=[np.lib.format.open_memmap(path.with_suffix('.tmp.npy'),mode='w+',dtype='u1',shape=(n,5,len(ADDED))) for path in dest]
    batchsize=int(os.getenv('BATCH',6144))
    mis=np.zeros((2,5),int)
    calrow=arr(R17/g,'cal_rows');calids=arr(R17/g,'cal_ids')
    cal=index.raw(calrow,calids)[:,:,:18]
    assert np.array_equal(cal,np.load(d/'cal.npz')['raw'])

    torch.cuda.reset_peak_memory_stats()
    def get(i):
        sl=slice(i,min(n,i+batchsize))
        ids=np.column_stack([o[sl],ua[sl,1:]])
        return sl,index.raw(r[sl],ids)
    checkpoint=0
    with ThreadPoolExecutor(1) as pool:
        future=pool.submit(get,0)
        for i in range(0,n,batchsize):
            sl,v=future.result()
            if sl.stop<n:future=pool.submit(get,sl.stop)
            gf,ga,gv=map(cuda,(flow[sl],age[sl],v))
            for j,p in enumerate(PANELS):
                def panel(z):
                    return z[:,:w] if j==0 else torch.cat((z[:,:1],z[:,w:]),dim=1)
                f,a,x=map(panel,(gf,ga,gv))
                h=cuda(hh[j][sl])
                batch=[infer(f,cuda(zz[j][s][sl]),a,h,x,refs,models,s) for s in range(5)]
                output,base=zip(*batch)
                out[j][sl]=torch.stack(output,1).cpu().numpy()
                mis[j]+=(torch.stack(base,1).cpu().numpy()!=ref_r[j][sl,:,10]).sum(0)
            if sl.stop>=checkpoint or sl.stop==n:
                print('progress',g,sl.stop,n,'s',round(time.time()-start,1),'mismatch',mis.sum(),flush=True)
                checkpoint=sl.stop+300000
    index.close()
    for q,path in zip(out,dest):
        q.flush();path.with_suffix('.tmp.npy').replace(path)

    (d/'lift.json').write_text(json.dumps(dict(g=g,n=n,diff=mis.tolist(),methods=ADDED,device=int(os.environ['CUDA_VISIBLE_DEVICES']),
            seconds=time.time()-start,peak=torch.cuda.max_memory_allocated()),indent=2))
if __name__=='__main__':
    setup()
    for g in sys.argv[1:]:
        while not (OUT/g/'liftfit_4.npz').exists():time.sleep(2)
        run(g);gc.collect();torch.cuda.empty_cache()
