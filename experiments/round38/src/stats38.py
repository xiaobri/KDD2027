"""Recreate score and contrast tables without GPU, older source trees, or raw candidate data."""
from pathlib import Path
import os,json,math,sys
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
dest=root/'final'
dest.mkdir(exist_ok=True)
out=root/'out'
dirs=sorted(p.parent for p in out.glob('*/result.json'))
assert len(dirs)==14
panels=['original','uniform','period']
DRAWS=10000
pairs={
'A10':'A9 fixed sum8 ppr','directed':'A10 matched clock ordered symmetric reverse additive history no_history',
'ordered':'A10 matched directed','rich_order':'rich_plain rich_sym A10','multi':'A10 rich_plain rich_order bi backward self_ok freshness untimed intervening',
'extra_multi':'extra_plain extra_bi rich_order','capped_F':'A10 capped_P capped_T capped_B capped_U capped_A capped_I capped_S capped_J free_F',
'capped_T':'A10 capped_P','L':'A10 O U R capped_T capped_P','O':'A10 capped_T capped_P','TL':'A10 capped_T TP TX TH TO TU TR TG',
'TO':'A10 capped_T TP TX TH','TG':'TG0 TP A10','TP':'A10','TX':'A10','TH':'A10','free_F':'A10 free_P'}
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
def period(d):
    a=unpack(d/'period.npz');b=unpack(d/'period_lift.npz')
    for k in ['train','first','last','test','rows','block']:np.testing.assert_array_equal(a[k],b[k])
    assert a['train']<a['first']<=a['last']<a['test']
    dates=a['block'];idx=np.r_[0,1+np.flatnonzero(np.diff(dates))]
    assert np.all(np.diff(dates)>=0) and len(np.unique(a['rows']))==len(dates)
    count=np.diff(np.r_[idx,len(dates)])
    tt=[];hh=[]
    for z in [a,b]:
        r=z['rank']
        assert r.shape==(len(dates),5,len(z['methods'])) and r.max()<=202 and r.min()>=2
        score=np.zeros((len(count),5,r.shape[2]))
        for start in range(0,len(dates),32768):
            q=slice(start,start+32768)
            br=np.r_[0,1+np.flatnonzero(np.diff(dates[q]))]
            score[np.searchsorted(dates[idx],dates[q][br])]+=np.add.reduceat(2./r[q],br,axis=0)
        tt.append(score);hh.append(np.stack([score.sum(0),(r==2).sum(0),(r<=20).sum(0)])/len(dates))
    return dict(methods=np.r_[a['methods'],b['methods']],total=np.concatenate(tt,2),point=np.concatenate(hh,2),count=count,**{k:int(a[k]) for k in ['train','first','last','test']})
def full(d,p,first=False):
    a=unpack(d/f'{p}_sums.npz')
    if not first:
        for suffix in ['adds','lift']:
            b=unpack(d/f'{p}_{suffix}.npz')
            for k in ['count','groups','block','graph','graph_id','sample_rows','cut','oracle']:np.testing.assert_array_equal(a[k],b[k])
            for k in ['total','point','trans','sub','hit']:
                n=5+int(k=='sub')
                np.testing.assert_allclose(a[k][:,:,:n],b[k][:,:,:n],rtol=2e-11,atol=1e-10)
                a[k]=np.concatenate([a[k],b[k][:,:,n:]],axis=2)
            a['methods']=np.r_[a['methods'],b['methods'][5:]]
    return a
def write(name,df):
    if not isinstance(df,pd.DataFrame):df=pd.DataFrame(df)
    df.to_csv(dest/(name+'.csv'),index=False,float_format='%.13g')
def coeffcheck(d):
    peaks=[0.]*4
    for s in range(5):
        for j,(stem,k) in enumerate([('opt',''),('morefit','e'),('morefit','s'),('liftfit','')]):
            with np.load(d/f'{stem}_{s}.npz') as z:
                gr=z[k+'grad'];w=z[k+'w']
                assert np.isfinite(w).all() and np.isfinite(gr).all() and gr.max()<1e-5
                peaks[j]=max(peaks[j],gr.max())
    return dict(zip(('main_grad','multi_grad','capped_grad','lift_grad'),peaks))
def audit(d,a,b):
    x,y,z=[read(d/(k+'.json')) for k in ('result','extra','lift')]
    assert x['n']==y['n']==z['n'] and x['events']==a['count'].sum()
    assert list(a['methods'][5:])==x['methods']+y['methods']+z['methods']
    assert list(b['methods'])==[k for k in a['methods'] if k not in ('A9','fixed')]
    err=[np.sum(v) for v in (x['control_diff'],x['sample_diff'],y['diff'],z['diff'])]
    assert sum(err)==0 and x['device']==y['device']==z['device']
    return dict(graph=str(a['graph']),code=d.name,lists=x['n'],events=x['events'],blocks=len(a['count']),sample_lists=int(a['sample_rows']),
        sample_events=int(a['sub'][6,0,0]),original_width=21 if d.name in ['flight','coin'] else 101,
        period_lists=int(b['count'].sum()),period_blocks=len(b['count']),**{k:b[k] for k in ['train','first','last','test']},
        gpu=x['device'],main_err=err[0],check_err=err[1],extra_err=err[2],lift_err=err[3],**coeffcheck(d),
        **{n+'_'+f:rec[f] for n,rec in zip(['main','extra','lift'],[x,y,z]) for f in ['seconds','peak']})
def generate():
    audits=[];shifts=[];metrics=[];cores=[];changes=[];groups=[];comps=[];comparisons=[];graph_comps=[];heldout=[]
    refs=pd.read_csv(root/'prior/contrasts.csv')
    for p in panels:
        tab=[];labels=[];all_draws=[];events=[];sampling=[]
        for d in dirs:
            a=full(d,'original' if p=='period' else p)
            g=str(a['graph']);labels.append(g)
            k=int(a['graph_id'])
            if p=='period':
                b=period(d);audits.append(audit(d,a,b));a=b
                with np.load(d/'shifts.npz') as z:sm=z['sums']
                for cut,x in zip(['cal','original','uniform'],sm):
                    for var,v in zip(['target_log','target_age','edge_log','seen','transition','other_source'],(x[:2]/x[2]).T):
                        shifts.append(dict(graph=g,split=cut,feature=var,pos=v[0],neg=v[1],gap=v[0]-v[1]))
            names=list(a['methods']);m=a['point'];tab.append(m)
            n=int(a['count'].sum());events.append(n)
            assert np.all(a['count']>0) and np.all(np.isfinite(m))
            np.testing.assert_allclose(a['total'].sum(0)/n,m[0],rtol=1e-11)
            y=draw(a['total'],a['count'],k)
            all_draws.append(y)
            if p=='period':continue
            core=a['oracle'].mean(0)/n
            cores.append(dict(graph=g,panel=p,oracle_mrr=core[0],oracle_hits1=core[1],both_unique_separate=core[2],any_tie=core[3],best_branch=m[0,:,:2].mean(0).max()))
            for j,ref in enumerate(['ppr','A10']):
                for name,v in zip(names,a['trans'][j].mean(0)/n):
                    changes.append(dict(graph=g,panel=p,ref=ref,method=name,gain_h1=v[0],lose_h1=v[1],rank_up=v[2],rank_down=v[3]))
            for h,group in enumerate(a['groups']):
                denom=a['sub'][h,:,0]
                sums=a['sub'][h,:,1:]
                cond=np.divide(sums,denom[:,None],out=np.full_like(sums,np.nan),where=denom[:,None]>0)
                if group=='sample':sampling.append(cond)
                for name,u,t in zip(names,cond.T,sums.T):
                    groups.append(dict(graph=g,panel=p,group=group,method=name,share=denom.mean()/n,events=denom.mean(),
                        mrr=np.nanmean(u) if np.any(denom) else np.nan,contribution=t.mean()/n))
        Y=np.stack(tab);D=np.stack(all_draws)
        assert len(names)==(53 if p=='period' else 55) and len(names)==len(set(names))
        avg=Y.mean(0);br=D.mean(0)
        for g,m in zip(labels+['all14'],[*tab,avg]):
            for name,v in zip(names,m.transpose(2,0,1)):
                metrics.append(dict(graph=g,panel=p,method=name,mrr=v[0].mean(),sd=v[0].std(ddof=1),hits1=v[1].mean(),hits10=v[2].mean(),
                     **{f'{met}_{s}':x for met,r in zip(['mrr','hits1','hits10'],v) for s,x in enumerate(r)}))
        rng=np.random.default_rng(3827)
        graph_idx=rng.integers(14,size=(DRAWS,14))
        for one in names:
            for two in dict.fromkeys((pairs.get(one,'')+' A10').split()):
                if one==two or two not in names:continue
                h=names.index(one);j=names.index(two)
                v=Y[:,0,:,h]-Y[:,0,:,j];val=v.mean(1);main=val.mean()
                diff=br[:,h]-br[:,j]
                lo,hi=np.quantile(diff,[.025,.975])
                gl,gh=np.quantile(val[graph_idx].mean(1),[.025,.975])
                largest=int(val.argmax())
                cnt=int((val>0).sum());ties=int((val==0).sum())
                minn=min(cnt,len(val)-ties-cnt);n0=len(val)-ties
                psign=min(1.,2*sum(math.comb(n0,i) for i in range(minn+1))/2**n0)
                remove=(val.sum()-val)/13
                core=dict(panel=p,method=one,ref=two)
                comps.append(dict(**core,delta=main,lo=lo,hi=hi,graphs=cnt,ties=ties,seeds=(v>0).sum(),all_seeds=(v.min(1)>0).sum(),median=np.median(val),
                    graph_lo=gl,graph_hi=gh,sign_p=psign,largest=labels[largest],no_largest=remove[largest],no_review=remove[labels.index('tgbl-review')],
                    no_lastfm=remove[labels.index('LastFM')],no_taobao=remove[labels.index('Taobao')],micro=np.average(val,weights=events),
                    dh1=(avg[1,:,h]-avg[1,:,j]).mean(),dh10=(avg[2,:,h]-avg[2,:,j]).mean(),
                    **({'sample':np.mean(np.stack(sampling)[:,:,h]-np.stack(sampling)[:,:,j])} if sampling else {}),
                    **{f'seed_{s}':x for s,x in enumerate(v.mean(0))}))
                c=np.quantile(D[:,:,h]-D[:,:,j],[.025,.975],axis=1)
                for u,g in enumerate(labels):
                    graph_comps.append(dict(**core,graph=g,delta=val[u],lo=c[0,u],hi=c[1,u],seeds=(v[u]>0).sum(),
                        **{f'seed_{s}':x for s,x in enumerate(v[u])}))
                    heldout.append(dict(**core,excluded=g,delta=remove[u]))
                if one=='A10' and two=='A9':
                    row=refs.query('graph=="all14" and panel==@p and group=="all" and metric=="mrr" and comparison=="full-matched"')
                    np.testing.assert_allclose([main,lo,hi],row[['delta','low','high']].values[0],atol=1e-10,rtol=0)
        print('verified',p,len(names),sum(events),flush=True)
    for name,arr in [('audit',audits),('distribution',shifts),('scores',metrics),('paired',comps),('graph_paired',graph_comps),('leave_one_out',heldout)]:write(name,arr)
    for name,arr,cols in [('branch',cores,['panel']),('changes',changes,['panel','ref','method']),('groups',groups,['panel','group','method'])]:
        df=pd.DataFrame(arr)
        sub=df.groupby(cols,as_index=False)
        agg=sub.mean(numeric_only=True)
        if name=='groups':
            agg['graphs']=sub['mrr'].count().mrr
            agg['events']=sub['events'].sum().events
            df['graphs']=df.mrr.notna().astype(int)
        write(name,pd.concat([df,agg.assign(graph='all14')],ignore_index=True))
    print('completed',len(metrics),'score rows',len(comps),'contrasts')
if __name__=='__main__':generate()
