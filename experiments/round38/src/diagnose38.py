"""Additional subgroup and capacity checks using portable files only."""
from stats38 import *
def diagnose():
    rescue=[];sanity=[];meta=[]
    scores=pd.read_csv(dest/'scores.csv').set_index(['graph','panel','method'])
    for d in dirs:
        g=str(unpack(d/'original_sums.npz')['graph'])
        auditcheck=read(d/'recheck.json')
        for p in panels[:2]:
            z=unpack(d/f'{p}_rescue.npz')
            allrows=z['values'][6,:,0].sum()
            x=auditcheck[p]
            assert x['rank_diff']==0 and x['score_error']<1e-10
            sanity.append(dict(graph=g,panel=p,**x))
            for i,grp in enumerate(z['groups']):
                v=z['values'][i]
                for j,name in enumerate(z['methods']):
                    correct=v[:,1+j];n=v[:,0]
                    if grp=='all':np.testing.assert_allclose(correct.sum()/allrows,scores.loc[g,p,name].hits1,atol=2e-12)
                    for k,lab in enumerate(z['labels']):
                        rescue.append(dict(graph=g,panel=p,method=name,group=grp,label=lab,
                            group_share=n[k]/allrows,hits1=correct[k]/n[k] if n[k] else np.nan,
                            recovered=correct[k]/allrows,miss=(n[k]-correct[k])/allrows))
    a=pd.DataFrame(rescue)
    agg=a.groupby(['panel','method','group','label'],as_index=False).mean(numeric_only=True)
    write('rescue',pd.concat([a,agg.assign(graph='all14')],ignore_index=True))
    write('recheck',sanity)
    change=pd.read_csv(dest/'changes.csv')
    for p in panels[:2]:
        for m in z['methods']:
            s=agg.query('panel==@p and method==@m and group=="all"')
            np.testing.assert_allclose(s.recovered.sum(),scores.loc['all14',p,m].hits1,atol=2e-12)
    for block,items in [
        ('ref',{'ppr':0,'sum8':0,'fixed':0,'A9':25,'A10':25}),
        ('primary',{'history':'H','matched':'HTP','clock':'HCP','ordered':'HTO','directed':'HCO',
           'symmetric':'HCU','reverse':'HCR','no_history':'CO','clock_only':'HC','order_only':'HO',
           'rich_plain':'HTCPX','rich_order':'HTCPO','rich_sym':'HTCPU','additive':'HCO',
           'marginal':'TP','count_time':'HT'}),
        ('multi',dict(zip(['multi','backward','bi','untimed','freshness','self_ok','intervening','extra_plain','extra_multi','extra_bi'],
                          ['HTCP'+x for x in ('F','B','U','I','A','S','J','OX','OF','OU')]))),
        ('residual',{f'{k}_{t}':t for k,v in [('capped','PTFBUIASJ'),('free','FP')] for t in v}),
        ('lift',{k:k for k in ['L','O','U','R','TL','TP','TX','TH','TO','TU','TR','TG','TG0']})]:
        for m,x in items.items():
            if block=='ref':n=x;f=0
            elif block in ['primary','multi']:
                n=25+(len(x)+x.count('H'))*(4 if m=='additive' else 8);f=0
            else:n=8 if len(x)==1 else 16;f=25
            meta.append(dict(method=m,stage=block,blocks=x if block!='ref' else '-',coefficients=n,frozen_coefficients=f))
    assert len(meta)==55
    d=pd.DataFrame(meta)
    t=pd.read_csv(dest/'scores.csv').query('graph=="all14"')
    s=t.pivot(index='method',columns='panel',values='mrr').reset_index()
    assert set(d.method)==set(s.method)
    write('models',d.merge(s,on='method'))
    paired=pd.read_csv(dest/'paired.csv')
    pre=paired.query('panel!="period" and method=="directed" and ref in ["A10","matched"]').copy()
    pre['pass']=(pre.graphs>=8)&(pre.lo>0)
    assert len(pre)==4
    write('primary_gate',pre)
    print('CPU and GPU agree on',sum(k['rank_checks'] for k in sanity),'sample ranks. Primary gate',pre['pass'].tolist())
if __name__=='__main__':diagnose()
