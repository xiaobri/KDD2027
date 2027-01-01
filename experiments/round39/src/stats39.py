"""Recreate score and contrast tables without GPU, older source trees, or raw candidate data."""
from pathlib import Path
import os,json,math,sys
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
dest=root/'final'
dest.mkdir(exist_ok=True)
out=root/'out'
dirs=sorted(p.parent for p in out.glob('*/score.json'))
assert len(dirs)==14
panels=['original','uniform','period']
DRAWS=10000
def unpack(f):
    with np.load(f) as a:return dict(a)
def read(j):
    return json.loads(j.read_text())
def draw(y,count,k):
    b=len(count)
    seeds=np.random.default_rng(1717+k).integers(5,size=(DRAWS,5))
    rng=np.random.default_rng(717+k)
    y=np.ascontiguousarray(y.reshape(b,-1))
    res=np.empty((DRAWS,y.shape[1]//5))
    for start in range(0,DRAWS,256):
        sl=slice(start,start+256)
        fit=seeds[sl]
        ii=np.arange(len(fit))[:,None]
        ix=rng.integers(b,size=(len(fit),b))+ii*b
        wt=np.bincount(ix.ravel(),minlength=len(fit)*b).reshape(-1,b).astype(float)
        sums=(wt@y).reshape(len(fit),5,-1)
        res[sl]=sums[ii,fit].mean(1)/(wt@count)[:,None]
    return res
graphs=pd.read_csv(root/'prior/graphs.csv').set_index('code')
metrics=['mrr','h1','blocked_h1','h10']
def write(name,t):
    pd.DataFrame(t).to_csv(dest/(name+'.csv'),index=False,float_format='%.13g')
def macro(name,rows,keys):
    t=pd.DataFrame(rows)
    avg=t.groupby(keys,as_index=False).mean(numeric_only=True)
    write(name,pd.concat((t,avg.assign(graph='all14')),ignore_index=True))
def sign(v):
    up=(v>1e-12).sum();dn=(v<-1e-12).sum()
    return min(1.,2*sum(math.comb(up+dn,i) for i in range(min(up,dn)+1))/2**(up+dn))
def contrast(v):
    counts=(v>1e-12).sum(1);diff=v.mean(1)
    rng=np.random.default_rng(3927)
    gci=np.quantile(diff[rng.integers(14,size=(DRAWS,14))].mean(1),[.025,.975])
    i=np.argmax(diff);loo=(diff.sum()-diff)/13
    return dict(delta=diff.mean(),graphs=int((diff>1e-12).sum()),losses=int((diff< -1e-12).sum()),seeds=int(counts.sum()),
        all5=int((counts==5).sum()),graph_lo=gci[0],graph_hi=gci[1],median=np.median(diff),best=graphs.loc[dirs[i].name].graph,
        worst_without_best=loo[i],sign_p=sign(diff),seed_min=v.mean(0).min(),seed_max=v.mean(0).max(),
        **{'no_'+d.name:loo[j] for j,d in enumerate(dirs)})
def get(d,p):
    a,b,c=[unpack(d/(p+'_'+s+'.npz')) for s in ('stats','gate','extra')]
    m=list(a['method'])+list(b['method'])+list(c['method'])
    total=np.concatenate([v['total'] for v in (a,b,c)],axis=2)
    sub=np.concatenate([v['sub'] for v in (a,b,c)],axis=2)
    turn=np.concatenate([v['turn'] for v in (a,b,c)],axis=2)
    def add(v,key):
        nonlocal total,sub,turn
        total=np.concatenate([total,(total*v[None,None,:,None]).sum(2,keepdims=True)],2)
        sub=np.concatenate([sub,(sub[:,:,1:]*v[None,None,:,None]).sum(2,keepdims=True)],2)
        turn=np.concatenate([turn,(turn*v[None,None,:,None]).sum(2,keepdims=True)],2)
        m.append(key)
    for key in ['perm','refit','shuf','retrain','tight']:
        if key+'1' not in m:continue
        w=np.array([int(v in [key+str(k) for k in [1,2,3]]) for v in m])/3.
        assert w.sum()==1
        add(w,key)
    v=np.zeros(len(m));rate=b['coverage'][1]
    v[7]=1-rate;v[8]=rate
    add(v,'random2')
    assert len(set(m))==len(m)
    assert np.allclose(total.sum(0)[:,:,:2],sub[0,:,1:,:],rtol=1e-8)
    return m,total,sub,turn,a,b,c
pairs={'A10':'A9 ppr sum8 fixed counts no_flow no_margin perm refit broad tight',
       'TL':'shuf retrain','pool_full':'pool_plain A10','robust_full':'A10 pool_full robust_plain',
       'rescue_full':'A10 pool_full rescue_plain','both_full':'A10 robust_full both_plain',
       'local_full':'A10 local_plain','gate2':'A10 gate1 gate_plain pool_full random2',
       'gate_robust':'A10 robust_full','gate_ratio':'A10 gate2','tail_full':'A10 gate2 tail_plain','tail_robust':'A10 robust_full'}
def generate():
    scores=[];raw=[];policies=[];compare=[];pergraph=[];turns=[];exposure=[];joins=[]
    ref=pd.read_csv(root/'prior/contrasts.csv')
    pri=pd.read_csv(root/'prior/scores.csv').set_index(['panel','graph','method'])
    for p in panels:
        labels=[];point=[];draws=[];events=[]
        for d in dirs:
            gr=graphs.loc[d.name];g=gr.graph;labels.append(g)
            names,total,sub,turn,a,b,c=get(d,p)
            count=a['count'];n=count.sum();events.append(n)
            if p!='period':assert n==gr.events and a['n']==gr.lists
            else:assert n==gr.period_lists
            t=total.sum(0)/n
            for k in ('ppr','sum8','A10')+(() if p=='period' else ('A9','fixed','TL')):
                np.testing.assert_allclose(t[:,names.index(k),:].mean(0)[[0,1,3]],pri.loc[p,g,k][['mrr','hits1','hits10']].to_numpy(float),atol=1e-10,rtol=0)
            point.append(t)
            draws.append(draw(total[:,:,:,:3],count,int(gr.gid)).reshape(DRAWS,len(names),3))
            for i,key in enumerate(a['group']):
                if 14<=i<24 and p=='period':continue
                denom=sub[i,:,0,0]
                rr=sub[i,:,1:,:]
                cond=rr/np.maximum(denom[:,None,None],1.)
                for j,name in enumerate(names):
                    if 14<=i<24 and name not in a['method']:continue
                    mu=cond[denom>0,j].mean(0) if np.any(denom) else (np.nan,np.nan)
                    raw.append(dict(graph=g,panel=p,group=key,method=name,share=denom.mean()/n,rr=mu[0],hr=mu[1],
                        rr_mass=rr[:,j,0].mean()/n,hit_mass=rr[:,j,1].mean()/n))
            for i,anchor in enumerate(['A10','A9','pool_full']):
                for j,name in enumerate(names):
                    x=turn[:,i,j].mean(0)/n
                    np.testing.assert_allclose(x[0]-x[1],(t[:,j,1]-t[:,names.index(anchor),1]).mean(),atol=1e-12)
                    turns.append(dict(panel=p,graph=g,method=name,ref=anchor,H1up=x[0],H1down=x[1],rank_up=x[2],rank_down=x[3]))
            policies.append(dict(graph=g,panel=p,gate1=b['coverage'][0],gate2=b['coverage'][1],ratio=b['coverage'][4],tail=c['coverage'][0],
                                 known_negative=b['valid'][0],certified=b['valid'][1],false_single=b['valid'][2]))
            tight=read(d/'tight.json')
            ex=np.mean(tight['coverage'][p],0)
            exposure.append(dict(graph=g,panel=p,method='tight',affected=ex[0],positive=ex[1]))
            if p!='period':
                ex=np.array(read(d/'score.json')['changed'][int(p=='uniform')])
                for k,cols in [('perm',slice(0,3)),('broad',slice(3,4))]:
                    exposure.append(dict(graph=g,panel=p,method=k,affected=ex[0,cols].mean(),positive=ex[1,cols].mean()))
                w=read(d/'swap.json')
                share=np.array(w['stats']).mean(0)
                c=np.array(w['exposure'][int(p=='uniform')]).mean(0)
                joins.append(dict(graph=g,panel=p,transitions=share[0],eligible=share[1]/share[0],changed=share[2]/share[0],changed_with_time=share[3]/share[0],lists=c[0],positive=c[1]))
        X=np.stack(point);z=np.mean(draws,axis=0)
        for label,v in zip(labels+['all14'],[*point,X.mean(0)]):
            for k,name in enumerate(names):
                scores.append(dict(graph=label,panel=p,method=name,sd=v[:,k,0].std(ddof=1),
                           **{q:v[:,k,i].mean() for i,q in enumerate(metrics)},**{q+'_'+str(s):v[s,k,i] for i,q in enumerate(metrics) for s in range(5)}))
        for m,against in pairs.items():
            for r in against.split():
                if m not in names or r not in names:continue
                i=names.index(m);j=names.index(r)
                for u,metric in enumerate(metrics[:3]):
                    v=X[:,:,i,u]-X[:,:,j,u];y=z[:,i,u]-z[:,j,u]
                    lo,hi=np.quantile(y,[.025,.975])
                    tag=dict(panel=p,method=m,ref=r,metric=metric)
                    compare.append(dict(**tag,lo=lo,hi=hi,micro=np.average(v.mean(1),weights=events),**contrast(v)))
                    for k,g in enumerate(labels):
                        q=draws[k][:,i,u]-draws[k][:,j,u]
                        a,b=np.quantile(q,[.025,.975])
                        pergraph.append(dict(**tag,graph=g,delta=v[k].mean(),lo=a,hi=b,seeds=(v[k]>1e-12).sum()))
                    if m=='A10' and r=='A9' and u==0 and p!='period':
                        row=ref.query('graph=="all14" and panel==@p and group=="all" and metric=="mrr" and comparison=="full-matched"')
                        np.testing.assert_allclose([v.mean(),lo,hi],row[['delta','low','high']].values[0],rtol=0,atol=2e-10)
        print(p,len(names),int(sum(events)),'verified',flush=True)
    write('scores',scores);write('contrasts',compare);write('by_graph',pergraph)
    macro('groups',raw,['panel','group','method']);macro('switches',policies,['panel'])
    macro('changes',turns,['panel','method','ref']);macro('exposure',exposure,['panel','method']);macro('rewiring',joins,['panel'])
if __name__=='__main__':generate()
