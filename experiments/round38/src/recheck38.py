"""CPU scoring and list-order audit. Inputs are independent of main inference batches."""
import pandas as pd
from lift38 import *
from more38 import MEDIA, period
from scipy.stats import rankdata
def tensors(obj,fields,prefix=''):
    return {k:torch.tensor(obj[prefix+k]) for k in fields}
def init(d,s):
    with np.load(d/f'opt_{s}.npz') as q:primary=tensors(q,['w','mu','sd'])
    with np.load(d/f'morefit_{s}.npz') as q:more=[tensors(q,['w','mu','sd'],p) for p in ('e','s')]
    with np.load(d/f'liftfit_{s}.npz') as q:lift=torch.tensor(q['w'])
    return primary,more,lift
def evaluate(f,z,a,h,x,y,ref,params):
    primary,more,lift=params
    base,zs,off=features(f,z,a,h,x[:,:,:18],ref)
    old=reference(base,off,ref)
    lp,old2=buildlift(f,z,a,h,x,ref)
    torch.testing.assert_close(old,old2)
    return torch.cat([old.unsqueeze(-1),build(base,zs,off,primary),
        more_scores(base,extra_features(base,zs,y),off,old,more),
        old.unsqueeze(-1)+.5*torch.tanh(2*(lp@lift))],2)
@torch.inference_mode()
def recheck(g):
    d=OUT/g
    if (d/'recheck.json').exists():return
    e,r,o,m=load(g)
    n,w=o.shape
    ii=np.unique(np.linspace(0,n-1,128,dtype=int))
    u=arr(R16/g,'uniform_ids')
    candidates=np.column_stack([o[ii],u[ii,1:]])
    stream=e[:r[ii].max()+1]
    num=int(max(stream[:,:2].max(),candidates.max()))+1
    ix=Context(g,stream,num,10)
    y=ix.more(r[ii],candidates)
    raw=ix.query(r[ii],candidates)
    ix.close();del ix
    ix=Lift(g,stream,num,10)
    x=ix.raw(r[ii],candidates);ix.close();del ix
    np.testing.assert_array_equal(raw,x[:,:,:18])
    flow=arr(R16/g,'test_flow')[ii];age=arr(R16/g,'age')[ii]
    stats={}
    for p in PANELS:
        f,a,v,q=[select(val,p,w) for val in (flow,age,x,y)]
        h=np.load(counts_file(g,p),'c')[ii]
        diff=0;maxerr=0
        for s in range(5):
            ref=read_fit(g,s);params=init(d,s)
            args=[torch.tensor(k) for k in (f,arr(R17/g,f'{p}_logits_{s}')[ii],a,h,v,q)]
            a1=evaluate(*args,ref,params)
            a2=evaluate(*[k.flip(1) for k in args],ref,params).flip(1)
            maxerr=max(maxerr,(a1-a2).abs().max().item())
            obs=2*rankdata(-a1.numpy(),axis=1)[:,0,:]
            pred=np.column_stack([arr(R18/g,p+'_rank2')[ii,s,10]]+[arr(d,p+'_'+k)[ii,s] for k in ('new','extra','lift')])
            diff+=int((obs!=pred).sum())
        stats[p]=dict(lists=len(ii),rank_diff=diff,score_error=maxerr,rank_checks=int(pred.size)*5)
    earlier=np.load(d/'period.npz')
    rr=earlier['rank']
    if g in MEDIA:
        path=R16.parent/'round25/checks'/g
        mask=arr(path,'fresh')
        old=np.load(path/'val_uniform.npz')
        np.testing.assert_array_equal(rr[:,:,2],old['ranks'][mask,:,1,0])
        pp=old['ppr'][mask]
    else:
        path=R16.parent/'round30/checks'/g/'period'
        pp=np.load(path/'panel_0.npz')['rank'][:,0]
    assert (rr[:,:,0]==pp[:,None]).all()
    stats['period']=len(rr)
    (d/'recheck.json').write_text(json.dumps(stats,indent=2))
    print(g,stats,flush=True)
if __name__=='__main__':
    torch.set_num_threads(1)
    pending={p.parent.name for p in OUT.glob('*/result.json') if not (p.parent/'recheck.json').exists()}
    while pending:
        for g in sorted(pending):
            if all((OUT/g/(k+'.json')).exists() for k in ['extra','lift']):
                recheck(g);pending.remove(g)
        if pending:time.sleep(4)
