from model38 import *
from history38 import Index
from round18.rank import coefficients
import gc
def read_models(g,tag='opt'):
    refs=[read_fit(g,s) for s in range(5)]
    models=[]
    for s in range(5):
        with np.load(OUT/g/f'{tag}_{s}.npz') as f:
            assert tuple(f['methods'])==tuple(MODELS) and f['fixed']==refs[s]['fixed']
            assert f['grad'].max()<1e-5 and not np.any(f['w']*(1-masks()))
            models.append({a:cuda(f[a]) for a in ('mu','sd','w')})
    return refs,models

def check(g,mode,s,sl,ref_scores,b,z,off,ref):
    fitted=coefficients(ref,'cuda')
    old=(b@fitted)+off.unsqueeze(2)
    test=rank(old)
    return (test!=ref_scores[:,3:]).sum().item()

@torch.inference_mode()
def run(g):
    d=OUT/g
    if (d/'result.json').exists():return
    refs,models=read_models(g)
    start=time.time()
    e,r,o,m=load(g)
    n,w=o.shape
    idx=Index(g,e,int(e[:,:2].max())+1,threads=18)
    print('index',g,n,round(time.time()-start,1),flush=True)
    ua=arr(R16/g,'uniform_ids')
    flow=arr(R16/g,'test_flow');age=arr(R16/g,'age')
    hh=[np.load(counts_file(g,p),'c') for p in PANELS]
    zz=[[arr(R17/g,f'{p}_logits_{s}') for s in range(5)] for p in PANELS]
    ref_r=[arr(R18/g,p+'_rank2') for p in PANELS]
    repeat=arr(R17/g,'repeat')
    dest=[d/(p+'_new.npy') for p in PANELS]
    out=[np.lib.format.open_memmap(path.with_suffix('.tmp.npy'),mode='w+',dtype='u1',shape=(n,5,len(MODELS))) for path in dest]
    context=np.zeros((n,4),'u1')
    err=np.zeros((2,5),int);mis=np.zeros((2,5),int)
    batchsize=int(os.environ.get('BATCH','6144'))
    checkpoint=0;cpu=0.
    torch.cuda.reset_peak_memory_stats()
    for i in range(0,n,batchsize):
        sl=slice(i,min(i+batchsize,n))
        tt=time.time()
        ids=np.column_stack((o[sl],ua[sl,1:]))
        v=idx.query(r[sl],ids)
        assert np.array_equal(v[:,0,5]>0,repeat[sl])
        context[sl,0]=v[:,0,12]>0
        context[sl,1]=v[:,0,15]>0
        context[sl,2]=v[:,:w,12].max(1)>0
        context[sl,3]=np.maximum(v[:,0,12],v[:,w:,12].max(1))>0
        cpu+=time.time()-tt
        gf,ga,gv=cuda(flow[sl]),cuda(age[sl]),cuda(v)
        for j,p in enumerate(PANELS):
            def panel(x):
                return x[:,:w] if not j else torch.cat([x[:,:1],x[:,w:]],dim=1)
            f,a,raw=map(panel,(gf,ga,gv))
            h=cuda(hh[j][sl])
            ranks,refcheck=[],[]
            for seed,(ref,model) in enumerate(zip(refs,models)):
                z=cuda(zz[j][seed][sl])
                b,x,off=features(f,z,a,h,raw,ref)
                pred=build(b,x,off,model)
                ranks.append(rank(pred))
                refcheck.append(rank(reference(b,off,ref)))
                if i==0:
                    err[j,seed]=check(g,p,seed,sl,cuda(ref_r[j][sl,seed]),b,z,off,ref)
                    assert torch.isfinite(pred).all()
                del pred,x,b,off
            out[j][sl]=torch.stack(ranks,dim=1).cpu().numpy()
            mis[j]+=(torch.stack(refcheck,1).cpu().numpy()!=ref_r[j][sl,:,10]).sum(0)
        if sl.stop>=checkpoint or sl.stop==n:
            print('progress',g,sl.stop,n,'s',round(time.time()-start,2),'history',round(cpu,2),
                  'mem',round(torch.cuda.max_memory_allocated()/2**30,2),'A10 mismatches',mis.sum(),flush=True)
            checkpoint=sl.stop+200000
    idx.close()
    for q,t in zip(out,dest):
        q.flush()
        t.with_suffix('.tmp.npy').replace(t)
    save(d/'context.npz',flags=context)
    result=dict(g=g,n=n,events=int(m.sum()),seconds=time.time()-start,history=cpu,methods=list(MODELS),
                peak=torch.cuda.max_memory_allocated(),device=int(os.environ['CUDA_VISIBLE_DEVICES']),
                control_diff=mis.tolist(),sample_diff=err.tolist(),batch=batchsize)
    (d/'result.json').write_text(json.dumps(result,indent=2))
    print('complete',g,round(result['seconds'],2),flush=True)

if __name__=='__main__':
    setup()
    for g in sys.argv[1:]:
        while not (OUT/g/"opt_4.npz").exists(): time.sleep(2)
        run(g);gc.collect();torch.cuda.empty_cache()
