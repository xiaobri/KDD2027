"""Turn the held-out interventions and audit records into portable tables."""
from stats39 import *
def main():
    records=[]; cases=[];check=[];env=[];acc=[];cert=[];C=[];names0=[]
    for d in dirs:
        g=graphs.loc[d.name].graph
        s=read(d/'score.json');b=read(d/'swap.json');f=read(d/'tight.json')
        assert s['device']==b['device']==f['device'] and s['device'] in (0,2,6)
        assert not np.any(s['err']) and not np.any(b['err'])
        z=read(d/'check.json')
        if (d/'patch.json').exists():
            cov=read(d/'patch.json')
        else:
            with np.load(d/'duplicates.npz') as dup:
                assert not dup['positive'].any()
                cov=dict(rows=int(dup['dup'].sum()),updated=0)
        m=unpack(d/'hold.npz')
        pos=m['at'].item()
        assert m['stamp'][pos-1]<m['stamp'][pos] and m['grad'].max()<1e-5
        with np.load(d/'env.npz') as a: st=a['stats']
        for p in panels[:2]:
            ck=z[p]
            assert ck['rank_err']==0 and ck['permutation_error']<1e-10
            if ck['case']:
                v=ck['case']
                assert v['p1']>v['p0'] and v['q1']>v['q0'] and v['margin']>0 and v['without']<0
                cases.append(v)
            for source in ['cert','noself']:
                q=unpack(d/(source+'.npz'))
                for k,scheme in enumerate(['loose','main','strict']):
                    a=q[p+str(k)]
                    n=a[:,:,:,0]
                    weights=n.min(2)
                    unpaired=n.sum(1)
                    eligible=weights.sum(1)
                    for target,h in [(1,'PPR'),(2,'SUM8'),(3,'gap')]:
                        raw=a[:,:,:,target].sum(1)/np.maximum(unpaired,1)
                        cond=a[:,:,:,target]/np.maximum(n,1.)
                        paired=(weights[:,:,None]*cond).sum(1)/np.maximum(eligible[:,None],1.)
                        cert.append(dict(graph=g,panel=p,scope=source,scheme=scheme,target=h,eligible=eligible.mean(),min_pairs=eligible.min(),
                            available=unpaired.sum(1).mean(),eligible_graph=int(eligible.min()>=100),
                            raw0=raw[:,0].mean(),raw1=raw[:,1].mean() if np.all(unpaired[:,1]) else np.nan,
                            match0=paired[:,0].mean() if eligible.min()>0 else np.nan,match1=paired[:,1].mean() if eligible.min()>0 else np.nan))
        fit=[unpack(d/f'fit{i}.npz') for i in range(5)]
        grade=max(q[k+'_grad'].max() for q in fit for k in ['pool','local','refit'])
        assert grade<1e-5 and all(q['device']==s['device'] for q in fit)
        check.append(dict(graph=g,gpu=s['device'],queries=s['n'],events=s['events'],period=graphs.loc[d.name].period_lists,
            train=len(st),heldout=len(st)-pos,max_gradient=grade,base_err=np.sum(s['err']),swap_err=np.sum(b['err']),
            cpu_ranks=sum(m0['positions'] for m0 in z.values()),geometry=sum(m0['checks'] for m0 in z.values()),
            permutation_max=max(m0['permutation_error'] for m0 in z.values()),duplicates=cov['rows'],changed=cov['updated'],peak=s['peak']))
        with np.load(d/'seen.npz') as v:cal=v['cal']
        assert cal.shape[1]==len(st) and (cal[1,:,0]>=st[:,0]+cal[1,:,1]).all()
        alpha=np.stack([q['pool_alpha'][:,2] for q in fit]).mean(0)
        for j,en in enumerate('UHD'):
            env.append(dict(graph=g,env=en,rows=len(st),seen=(cal[j,:,0]-cal[j,:,1]).mean()/100,k=cal[j,:,0].mean(),
                injected=st[:,0].mean() if j==1 else 10. if j==2 else 0.,
                gap=st[:,3].mean() if j==2 else st[:,2].mean(),miss=np.mean([q['rate'][j] for q in fit]),alpha=alpha[j]))
        a=unpack(d/'challenge.npz');t=unpack(d/'challenge_tail.npz')
        ranks=np.concatenate([m['rank'],a['rank'],t['rank']],3)
        names=list(m['methods'])+list(a['method'])+list(t['method'])
        assert ranks.min()>=2 and ranks.max()<=202 and len(names)==20
        cov=np.concatenate([a['coverage'],t['coverage']],1)
        v=(2./ranks).mean(1)
        C.append(v)
        for j,en in enumerate('UHD'):
            for i,model in enumerate(names):
                value=v[j,:,i]
                records.append(dict(graph=g,env=en,method=model,mrr=value.mean(),h1=(ranks[j,:,:,i]==2).mean(),
                                    switch=cov[j,i-12] if i>=12 else np.nan,**{f'seed_{k}':x for k,x in enumerate(value)}))
    y=np.stack(C)
    for i,m in enumerate(names):
        for r in ['U_full','pool_full','pool_plain','robust_full','gate2']:
            if m==r:continue
            j=names.index(r)
            for k,v in enumerate(list(y.transpose(1,0,2,3))+[y.mean(1),None]):
                z=(v[:,:,i]-v[:,:,j]).mean(1) if k<4 else y[:,:,:,i].mean(2).min(1)-y[:,:,:,j].mean(2).min(1)
                rng=np.random.default_rng(3991)
                ci=np.quantile(z[rng.integers(14,size=(10000,14))].mean(1),[.025,.975])
                acc.append(dict(env=['U','H','D','avg','worst'][k],method=m,ref=r,delta=z.mean(),graphs=int((z>1e-12).sum()),lo=ci[0],hi=ci[1],sign_p=sign(z)))
    write('heldout_contrasts',acc)
    tab=[]
    for j,m in enumerate(names):
        v=y[:,:,:,j].mean(2)
        tab.append(dict(method=m,U=v[:,0].mean(),H=v[:,1].mean(),D=v[:,2].mean(),avg=v.mean(),worst=v.min(1).mean(),
                      worst_wins=(v.min(1)>y[:,:,:,0].mean(2).min(1)+1e-12).sum()))
    write('heldout',tab);write('heldout_graph',records)
    write('cases',cases);write('audit',check)
    macro('calibration',env,['env'])
    t=pd.DataFrame(cert)
    t['difference']=t.match1-t.match0
    write('certificate_graph',t)
    result=[]
    for (p,co,s,h),v in t.groupby(['panel','scope','scheme','target']):
        ok=v[v.eligible_graph==1]
        x=ok.difference.to_numpy()
        if len(x):
            low,high=np.quantile(x[np.random.default_rng(3912).integers(len(x),size=(10000,len(x)))].mean(1),[.025,.975])
        else:low=high=np.nan
        result.append(dict(panel=p,scope=co,scheme=s,target=h,graphs=len(ok),up=(x>0).sum(),matched_pairs=ok.eligible.sum(),
            rate0=ok.match0.mean(),rate1=ok.match1.mean(),difference=ok.difference.mean(),lo=low,hi=high))
    write('certificate',result)
    assert np.isclose(sum(x['train'] for x in check),94208)
    print(len(cases),'illustrations',sum(x['cpu_ranks'] for x in check),'independent rank checks',flush=True)
if __name__=='__main__':main()
