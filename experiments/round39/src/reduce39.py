from pathlib import Path
import os,sys,time,json,ctypes as ct
import numpy as np
root=Path(__file__).resolve().parents[1]
prior=Path(os.environ.get('LP_ROOT',root.parent.parent))/'runs/round38/out'
groups=['all','any_hit','both','ppr_only','sum_only','neither','mixable','blocked','dominated','hull','strict_dom','strict_miss','strict_blocked','near',
        'low','mid','high','zero','first','repeat','early','late','sample','blocked_low','safe_blocked']
def read(f):
    return json.loads(f.read_text())
def run(d,p):
    path=d/(p+'_stats.npz')
    if path.exists():return
    past=p=='period'
    ptr=ct.c_void_p
    lib=ct.CDLL(str(root/'src/libreduce39.so'))
    lib.reduce39.argtypes=[ct.c_int]*3+[ptr]*9
    lib.reduce39.restype=ct.c_int
    def matrix(f):return np.load(d/(p+'_'+f+'.npy'),'r')
    methods=read(d/'score.json')['methods']
    if past:
        with np.load(d/'earlier.npz') as v:
            a=v['rank'];geo=v['geo'];dates=v['block'];z=np.empty(1,'u1')
            assert list(v['methods'])==methods
        w=np.ones(len(a),'i');flags=np.empty(1,'u1')
    else:
        a=matrix('scores');z=matrix('swap')
        methods+=read(d/'swap.json')['methods']
        geo=np.load(d/'geo.npz')['data'][int(p=='uniform')]
        with np.load(prior/d.name/'profile.npz') as v:
            dates=v['block'];w=v['weights']
            # Reuse the exact Round38 half-split, without separating a timestamp.
            cut=np.load(prior/d.name/(p+'_sums.npz'))['cut']
            from round16.protocol import load
            e,r,_,wt=load(d.name)
            assert np.array_equal(wt,w)
            flags=np.column_stack([v[p+'_gap'],v['repeat'],e[r,2]>=cut,v['sample']]).astype('u1')
        assert flags[:,0].max()<=3 and flags[:,1:].max()<=1 and z.shape==(len(a),5,7)
    dates=np.asarray(dates)
    labels,ix,count=np.unique(dates,return_inverse=True,return_counts=True)
    ix=np.ascontiguousarray(ix.reshape(-1),'i')
    count=np.bincount(ix,weights=w)
    m=len(methods)
    total=np.zeros((len(count),5,m,4))
    sub=np.zeros((len(groups),5,m+1,2))
    turn=np.zeros((5,3,m,4))
    assert m==(25 if past else 32) and a.shape==(len(a),5,25) and geo.shape==(len(a),5)
    assert w.dtype==np.int32 and a.dtype==z.dtype==geo.dtype==flags.dtype==np.uint8
    x=[a,z,geo,w,ix,flags,total,sub,turn]
    assert all(v.flags.c_contiguous for v in x)
    err=lib.reduce39(len(a),m,int(past),*[v.ctypes.data for v in x])
    assert not err,err
    partitions=[[1,5],[2,3,4,6,8,9]]
    if not past:partitions.extend([[14,15,16,17],[18,19],[20,21]])
    for k in partitions:np.testing.assert_allclose(sub[k].sum(0),sub[0],rtol=2.e-9)
    np.testing.assert_allclose(total.sum(0)[:,:,:2],sub[0,:,1:,:],rtol=2.e-9)
    np.testing.assert_array_equal(total.sum(0)[:,:,2],sub[7,:,1:,1])
    assert (sub[0,:,0,0]==count.sum()).all() and (sub[10,:,0,0]<=sub[8,:,0,0]).all()
    if not past:
        v=np.load(prior/d.name/(p+'_sums.npz'))
        np.testing.assert_array_equal(count,v['count'])
        np.testing.assert_allclose(total[:,:,[0,1,2,6,7],0],v['total'][:,:,:5],atol=1e-8,rtol=1.e-10)
    tmp=d/(p+'_tmp.npz')
    np.savez_compressed(tmp,group=groups,method=methods,labels=labels,total=total,sub=sub,turn=turn,count=count,n=len(a))
    tmp.replace(path)
    print(d.name,p,len(a),np.round(total.sum(0).mean(0)[[6,7],2]/count.sum(),7),flush=True)
if __name__=='__main__':
    pending={(d,p) for d in (root/'out').iterdir() if d.is_dir() for p in ['original','uniform','period']}
    assert len(pending)==42
    while pending:
        for d,p in sorted(pending):
            if (d/'score.json').exists() and (d/'swap.json').exists():
                run(d,p);pending.remove((d,p))
        if pending:time.sleep(4)
