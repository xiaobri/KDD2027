"""Only update the placebo columns on lists containing repeated candidate IDs."""
from tight39 import *
import rank39 as R
@torch.inference_mode()
def run(g):
    d=OUT/g
    if (d/'patch.json').exists():return
    ii=np.flatnonzero(np.load(d/'duplicates.npz')['dup'])
    assert not np.load(d/'duplicates.npz')['positive'].any()
    if not len(ii):
        writej(d/'patch.json',dict(rows=0,updated=0));return
    e,r,o,m=load(g)
    (_,f,a),h,z,_=common(g)
    models=[getmodel(g,s) for s in range(5)]
    tmp=d/'patch.npz'
    if not tmp.exists():
        orig=np.load(d/'original_scores.npy','r')[ii];tight0=np.load(d/'original_tight.npy','r')[ii]
        y=orig.copy();t=tight0.copy();diff=np.zeros((3,4));dt=np.zeros((3,2))
        regular=R.permutation
        for i in range(0,len(ii),4096):
            sl=slice(i,i+4096);v=ii[sl]
            args=list(map(cuda,[f[v,:101],h[0][v],a[v,:101],np.stack([b[v] for b in z[0]],1),o[v]]))
            wt=cuda(m[v].astype(float));src=cuda(e[r[v],0])
            for k in [-1,1]:
                R.permutation=regular if k==1 else lambda *a:regular(*a,legacy=True)
                q,_,c=R.evaluate(*args,models,check=True)
                q2,ch,_=tight(*args,src,models,legacy=k<0)
                diff+=k*torch.stack([wt@v0.double() for v0 in (c.any(1),c[:,0],c.double().mean(1))]).cpu().numpy()
                dt+=k*(wt@ch.double().mean(1).flatten(1)).reshape(3,2).cpu().numpy()
                if k<0:
                    np.testing.assert_array_equal(orig[sl],q.cpu().numpy())
                    np.testing.assert_array_equal(tight0[sl],q2.cpu().numpy())
                else:y[sl]=q.cpu().numpy();t[sl]=q2.cpu().numpy()
        np.testing.assert_array_equal(y[:,:,:18],orig[:,:,:18])
        save(tmp,ii=ii,y=y,t=t,diff=diff,dt=dt,orig=orig,tight0=tight0,
             score=np.array(readj(d/'score.json')['changed']),tight=np.array(readj(d/'tight.json')['coverage']['original']))
    v=flexible_read(d,'patch')
    for name,k in [('original_scores','y'),('original_tight','t')]:
        store=np.load(d/(name+'.npy'),'r+')
        store[ii]=v[k];store.flush()
    s=readj(d/'score.json');s['changed'][0]=(v['score'][0]+v['diff']/m.sum()).tolist();writej(d/'score.json',s)
    b=readj(d/'tight.json');b['coverage']['original']=(v['tight']+v['dt']/m.sum()).tolist();writej(d/'tight.json',b)
    for kind in ['stats','extra','gate']:
        p=d/('original_'+kind+'.npz')
        before=d/('dev_'+kind+'.npz')
        if p.exists() and not before.exists():p.replace(before)
    delta=int((v['y']!=v['orig']).sum()+(v['t']!=v['tight0']).sum())
    writej(d/'patch.json',dict(rows=len(ii),updated=delta))
    print(g,len(ii),delta,flush=True)
if __name__=='__main__':
    setup()
    for g in sys.argv[1:]:run(g)
