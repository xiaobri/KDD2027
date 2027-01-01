"""Evaluate only the frozen final fits, with the Round18 history, tie and event semantics."""
import argparse
import csv
import json

import numpy as np
from round15.extension import NAMES
from round15.flow import GRAPHS
from round16.effects import blocks
from round16.ppr import label
from prepare import RUN, R16, R17, R18, digest, load, PANELS, PUBLISHED
from run import CODE
from models import METHODS, GATE

DEST=RUN/'final'
DRAWS=10000
GROUPS=('all','first','repeat','low','mid','high','zero')
PAIRS=((13,4),(13,14),(13,15),(13,16),(13,11),(13,12),(12,10),(11,6),(11,4),
       (10,9),(10,8),(10,7),(10,2),(9,2),(8,2),(7,2),(6,4),(6,5),(5,4),(4,2),(13,0),(13,1))
COHORTS={'all14':tuple(PUBLISHED),'without_Taobao':tuple(k for k in PUBLISHED if k!='Taobao'),
         'media4':('Flickr','YouTube','LastFM','Reddit'),
         'complete8':('Wikipedia','UCI','Flickr','YouTube','LastFM','Reddit','GoogleLocal','Flights')}
METRICS=('mrr','hits1','hits10')


def write(name,rows,folder=DEST):
    with (folder/name).open('w',newline='') as stream:
        out=csv.DictWriter(stream,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def read(js):
    return json.loads(js.read_text())


def bootstrap(name,totals,counts):
    # totals: nonempty blocks x seeds x arms. Same draws for all arms.
    g=(*GRAPHS,*NAMES).index(name)
    rng=np.random.default_rng(717+g)
    seeds=np.random.default_rng(1717+g).integers(5,size=(DRAWS,5))
    b=len(counts)
    out=np.empty((DRAWS,len(METHODS)))
    for start in range(0,DRAWS,256):
        sl=slice(start,start+256)
        n=len(seeds[sl])
        ii=np.arange(n)[:,None]
        idx=rng.integers(b,size=(n,b))+ii*b
        weight=np.bincount(idx.ravel(),minlength=n*b).reshape(n,b).astype(float)
        sampled=(weight@totals.reshape(b,-1)).reshape(n,5,-1)
        out[sl]=sampled[ii,seeds[sl]].mean(1)/(weight@counts)[:,None]
    return out


def auc(x,y,mult):
    # Probability that a correct prediction has a larger margin, ties half.
    order=np.argsort(x)
    start=np.r_[0,np.flatnonzero(np.diff(x[order]))+1]
    pos=np.add.reduceat((mult*y)[order],start).astype(float)
    neg=np.add.reduceat((mult*~y)[order],start).astype(float)
    return float(pos@(neg.cumsum()-.5*neg)/(pos.sum()*neg.sum()))


def rate(mask,weights,cond):
    denom=weights[cond].sum()
    return float(weights[mask&cond].sum()/denom) if denom else None


def graph_panel(name,panel,info,idx,dates,mult,repeat):
    folder=DEST/name
    check=read(folder/f'{panel}_checks.json')
    assert (check['code']==CODE and check['methods']==list(METHODS) and
            check['gates']==list(GATE) and check['events']==int(mult.sum()))
    with np.load(folder/f'{panel}.npz') as vals:
        r,conf,weights=[vals[k] for k in ('ranks','confidence','weights')]
    assert digest(r)==check['rank_sha256']
    np.testing.assert_array_equal(r[:,:,:5],np.load(R18/name/f'{panel}_rank2.npy','r')[idx][:,:,[0,1,2,9,10]])
    bands=np.load(R18/name/f'{panel}_group.npy','r')[idx]
    ppr=r[:,0,0]==2
    unique=conf[:,0]>1.e-12
    old=conf[:,1]>1.e-12
    joint=conf[:,2]>1.e-12
    assert np.all(conf[:,2]>=conf[:,1]-1e-8) and np.all(conf[:,2]<=conf[:,0]+1e-8)
    assert not (old & ~joint & (conf[:,1]>1e-10)).any()
    extra=joint&~old
    changed=conf[:,2]-conf[:,1]>1e-8
    diag=dict(graph=label(name),panel=panel,full=info['full'],lists=len(idx),events=int(mult.sum()),
              blocks=len(np.unique(dates)),old_n=int(mult[old].sum()),joint_n=int(mult[joint].sum()),
              added_n=int(mult[extra].sum()),changed_n=int(mult[changed].sum()),
              overlap_n=int(mult[conf[:,3]>1e-8].sum()),unique_n=int(mult[unique].sum()),
              old_acc=rate(ppr,mult,old),joint_acc=rate(ppr,mult,joint),
              added_acc=rate(ppr,mult,extra),remaining_acc=rate(ppr,mult,unique&~joint),
              auc_gap=auc(conf[:,0],ppr,mult),auc_bound=auc(conf[:,1],ppr,mult),
              auc_joint=auc(conf[:,2],ppr,mult))
    diag.update(rank_checks=check['reference_ranks'],cpu_permutation=check['permutation_lists_seeds'])
    # Only compare branch choices on examples whose reciprocal ranks differ.
    gate_rows=[]
    different=r[:,:,0]!=r[:,:,1]
    q_wins=r[:,:,1]<r[:,:,0]
    n_diff=float((mult[:,None]*different).sum())
    for i,j in enumerate(GATE):
        w=weights[:,:,i]
        chosen=(w>.5)==q_wins
        acc=((mult[:,None]*chosen*different).sum()/n_diff if n_diff else None)
        gate_rows.append(dict(graph=label(name),panel=panel,method=f'B{j}',events=int(mult.sum()),
                              disagreement_events=n_diff/5.,choice_accuracy=acc,
                              q_better_fraction=float((mult[:,None]*q_wins).sum()/n_diff) if n_diff else None,
                              mean_q_weight=float(np.average(w.mean(1),weights=mult))))
    corr_rows=[]
    for j in range(17):
        hit=r[:,:,j]==2
        for k in [0,4]:
            base=(r[:,:,k]==2)
            fixed=(mult[:,None]*(hit&~base)).sum()/5
            broken=(mult[:,None]*(~hit&base)).sum()/5
            n_correct=(mult[:,None]*base).sum()/5
            corr_rows.append(dict(graph=label(name),panel=panel,method=f'B{j}',base=f'B{k}',
                                  events=int(mult.sum()),base_correct=n_correct,corrected=fixed,broken=broken,
                                  net=fixed-broken,damage=broken/n_correct,repaired=fixed/(mult.sum()-n_correct)))
    totals={}
    for group,mask in zip(GROUPS,[np.ones(len(r),bool),~repeat,repeat,*[bands==i for i in range(4)]]):
        if not mask.any():continue
        rr=r[mask]
        w=mult[mask].astype(np.float64)
        start=np.r_[0,np.flatnonzero(np.diff(dates[mask]))+1]
        count=np.add.reduceat(w,start)
        def sums(metric):
            return np.add.reduceat(metric*w[:,None,None],start,axis=0)
        mrr=sums(2./rr)
        scores=np.stack([mrr.sum(axis=0),sums(rr==2).sum(axis=0),sums(rr<=20).sum(axis=0)])/w.sum()
        draws=bootstrap(name,mrr,count) if group=='all' else None
        totals[group]=(int(w.sum()),scores,draws)
    assert sum(totals[k][0] for k in ('first','repeat') if k in totals)==mult.sum()
    assert sum(totals[k][0] for k in GROUPS[3:] if k in totals)==mult.sum()
    return totals,diag,corr_rows,gate_rows


def summarize(graphs):
    records,diagnostics,changes,decisions,comparisons,optimization=[],[],[],[],[],[]
    tables={}
    def collect(graph,panel,group,items):
        if not items:return
        scores=np.stack([v[1] for v in items])
        macro=scores.mean(0)
        events=sum(v[0] for v in items)
        common=dict(graph=graph,panel=panel,group=group,graphs=len(items),events=events)
        for j,method in enumerate(METHODS):
            metrics={key:float(macro[k,:,j].mean()) for k,key in enumerate(METRICS)}
            records.append(dict(**common,method=f'B{j}',model=method,**metrics,
                mrr_sd=float(macro[0,:,j].std(ddof=1)),
                **{f'mrr_seed_{s}':float(macro[0,s,j]) for s in range(5)}))
        if group!='all':return
        draws=np.mean([v[2] for v in items],axis=0)
        for j,k in PAIRS:
            delta=scores[:,0,:,j]-scores[:,0,:,k]
            lo,hi=np.quantile(draws[:,j]-draws[:,k],[.025,.975])
            graph_delta=delta.mean(1)
            comparisons.append(dict(**common,contrast=f'B{j}-B{k}',mean=float(delta.mean()),
                lo=lo,hi=hi,win_graphs=int((graph_delta>0).sum()),tie_graphs=int((graph_delta==0).sum()),
                win_seeds=int((delta>0).sum()),total_seeds=delta.size))
    for name in graphs:
        idx=np.load(RUN/name/'idx.npy')
        info=read(RUN/name/'test.json')['input']
        assert digest(idx)==info['idx_sha256'] and info==read(RUN/name/'cal.json')['input']
        ev,rows,_,mult=load(name)
        dates=blocks(name,ev[rows,2])[idx]
        rep=np.load(R17/name/'repeat.npy','r')[idx]
        for s in range(5):
            fit=read(DEST/name/f'fit_{s}.json')
            assert fit['code']==CODE and fit['split']==info['split'] and fit['seed']==s
            for cat in ('gates','residuals'):
                for j,item in fit[cat].items():
                    optimization.append(dict(graph=label(name),seed=s,stage=cat,method='B'+j,
                        dimension=len(item['coef']),iterations=item['iterations'],gradient=item['grad'],
                        loss=item['loss'],fixed=fit['fixed']))
        for mode in PANELS:
            result,diag,corr,gate=graph_panel(name,mode,info,idx,dates,mult[idx],rep)
            diagnostics.append(diag)
            changes.extend(corr)
            decisions.extend(gate)
            tables[name,mode]=result
            for group,item in result.items():
                collect(label(name),mode,group,[item])
            a=result['all'][1][0].mean(0)
            print(name,mode,'A10 / new / old ctrl',*[round(a[j],6) for j in (4,13,14)],flush=True)
    for mode in PANELS:
        for group in GROUPS:
            for cohort,keys in COHORTS.items():
                if not set(keys).issubset(graphs): continue
                collect(cohort,mode,group,[tables[g,mode][group] for g in keys if group in tables[g,mode]])
    for mode in PANELS:
        for j in range(17):
            for base in ('B0','B4'):
                items=[r for r in changes if r['panel']==mode and r['method']==f'B{j}' and r['base']==base]
                totals={k:sum(row[k] for row in items) for k in ('events','base_correct','corrected','broken','net')}
                changes.append(dict(graph='all14' if len(graphs)==14 else 'partial',panel=mode,method=f'B{j}',
                    base=base,**totals,damage=totals['broken']/totals['base_correct'],
                    repaired=totals['corrected']/(totals['events']-totals['base_correct'])))
    previous=list(csv.DictReader((R18/'seeds.csv').open()))
    refs={(r['graph'],r['panel'],r['method']):float(r['mean']) for r in previous
          if r['metric']=='mrr' and r['group']=='all' and r['graphs']=='1'}
    for r in records:
        if r['group']=='all' and r['graph'] in COHORTS['complete8'] and int(r['method'][1:])<5:
            key={'A9':'matched','A10':'full'}.get(r['model'],r['model'])
            assert abs(r['mrr']-refs[r['graph'],r['panel'],key])<1.e-10
    folder=DEST if len(graphs)==14 else RUN/'partial'
    folder.mkdir(exist_ok=True)
    for data,file in [(records,'scores'),(comparisons,'contrasts'),(diagnostics,'stability'),
                      (changes,'changes'),(decisions,'gate'),(optimization,'fits')]:
        write(file+'.csv',data,folder)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--partial',action='store_true')
    args=p.parse_args()
    names=[g for g in PUBLISHED if all((DEST/g/f'{m}_checks.json').exists() for m in PANELS)]
    assert args.partial or len(names)==14
    print('Complete graphs',len(names),flush=True)
    summarize(names)
