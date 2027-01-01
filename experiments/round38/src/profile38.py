from common38 import *
from round18.rank import check_panel
from round18.fit import gaps,bins
@torch.inference_mode()
def profile(g):
    t0=time.time()
    d=OUT/g;d.mkdir(exist_ok=True)
    path=d/'profile.npz'
    if path.exists():return
    n,w,m=check_panel(g)
    e,r,a,_=load(g)
    rep=arr(R17/g,'repeat')
    index=np.load(R21/g/'idx.npy')
    mask=np.zeros(n,bool);mask[index]=1
    f=arr(R16/g,'test_flow')
    info=dict(weights=m.astype('i'),repeat=rep.astype(bool),sample=mask,block=blocks(g,e[r,2]).astype('i'),device=int(os.environ['CUDA_VISIBLE_DEVICES']))
    for mode in PANELS:
        flags=np.zeros((n,5),np.uint8)
        old=arr(R18/g,mode+'_rank2')
        raw=arr(R17/g,mode+'_rank2')
        assert np.array_equal(raw,old[:,:,[0,1,2,10]])
        hist=arr(R18/g,mode+'_group')
        limit=read_fit(g,0)['limits']
        z=[arr(R17/g,f'{mode}_logits_{i}') for i in range(5)]
        for i in range(0,n,32768):
            sl=slice(i,min(n,i+32768))
            v=select(f[sl],mode,w)[:,:,0].copy()
            p=cuda(v)
            ref=cuda(raw[sl])
            assert torch.equal(rank(p),ref[:,0,0])
            assert np.array_equal(bins(gaps(v),limit),hist[sl])
            top=p==p.amax(1,keepdim=True)
            tied=(top.sum(1)>1).byte()
            for s in range(5):
                q=cuda(z[s][sl])
                assert torch.equal(rank(q),ref[:,s,1])
                win=q==q.amax(1,keepdim=True)
                # Flags use only unlabelled sets of leaders.
                flags[sl,s]=((top&win).any(1).byte()+2*tied+4*(win.sum(1)>1).byte()).cpu().numpy()
        info[mode]=flags
        info[mode+'_gap']=hist
        print(g,mode,n,'rank check ok',time.time()-t0,flush=True)
    save(path,**info)
if __name__=='__main__':
    setup()
    for g in sys.argv[1:]:profile(g)
