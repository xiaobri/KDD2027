"""Independent weighted midrank histograms and paired contrast check against Round 18."""
from pathlib import Path
import csv
import json
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'final'
OLD=ROOT.parent/'round18'


def table(file):
    with file.open() as stream:
        return list(csv.DictReader(stream))


def export(file,rows):
    with file.open('w',newline='') as stream:
        f=csv.DictWriter(stream,fieldnames=list(rows[0]))
        f.writeheader()
        f.writerows(rows)


def main():
    scores={(r['graph'],r['panel'],r['method']):r for r in table(OUT/'scores.csv') if r['group']=='all'}
    contrasts={(r['graph'],r['panel'],r['contrast']):r for r in table(OUT/'contrasts.csv')}
    previous={(r['graph'],r['panel']):r for r in table(OLD/'contrasts.csv')
        if r['metric']=='mrr' and r['comparison']=='full-fixed' and r['group']=='all'}
    full={(r['graph'],r['panel']):r for r in table(OLD/'seeds.csv')
        if r['metric']=='mrr' and r['method']=='full' and r['group']=='all'}
    hits={(r['graph'],r['panel'],r['method']):float(r['net']) for r in table(OUT/'changes.csv')
          if r['base']=='B4'}
    records=[]
    for manifest in sorted(ROOT.glob('*/test.json')):
        meta=json.loads(manifest.read_text())['input']
        name=meta['name']
        graph='tgbl-'+name if name in ['flight','coin','review'] else name
        idx=np.load(manifest.parent/'idx.npy')
        assert np.all(np.diff(idx)>0) and len(idx)==meta['selected'] and np.all(idx<meta['queries'])
        raw=ROOT.parent/'round7'/name/'test_mult.npy'
        w=np.load(raw,mmap_mode='r')[idx] if graph.startswith('tgbl-') else np.ones(len(idx))
        assert w.sum()==meta['events']
        for panel in ('original','uniform'):
            r=np.load(OUT/name/f'{panel}.npz')['ranks']
            assert r.shape==(len(idx),5,17) and np.all(r>=2)
            mid=np.arange(1,203)*.5
            values=np.stack([1./mid,mid<=1.,mid<=10.],axis=1)
            hist=np.stack([np.bincount(col,weights=w,minlength=203)[1:] for col in
                         r.transpose(2,1,0).reshape(85,len(w))]).reshape(17,5,202)
            metric=hist@values/w.sum()
            err=0.
            for i in range(17):
                key=(graph,panel,'B'+str(i))
                row=scores[key]
                mean=np.array([float(row[k]) for k in ('mrr','hits1','hits10')])
                seeds=np.array([float(row['mrr_seed_'+str(s)]) for s in range(5)])
                err=max(err,np.abs(metric[i].mean(0)-mean).max(),np.abs(metric[i,:,0]-seeds).max())
                assert abs(hits[key]-w.sum()*(metric[i,:,1]-metric[4,:,1]).mean())<1.e-6
            assert err<1.e-10, (graph,panel,err)
            eq=None
            if meta['full']:
                old=previous[graph,panel]
                new=contrasts[graph,panel,'B4-B2']
                eq=max(abs(float(old[k])-float(new[j])) for k,j in
                       [('low','lo'),('high','hi'),('delta','mean')])
                assert eq<1.e-10
            baseline=metric[4,:,0].mean()
            pop=float(full[graph,panel]['mean'])
            records.append(dict(graph=graph,panel=panel,full=meta['full'],population_lists=meta['queries'],
                lists=len(w),population_events=meta['population'],events=int(w.sum()),metric_error=err,
                interval_error=eq,B4_selected=baseline,B4_population=pop,B4_displacement=baseline-pop,
                B13_selected=metric[13,:,0].mean(),B14_selected=metric[14,:,0].mean()))
    assert len(records)==28
    for panel in ('original','uniform'):
        for j in range(17):
            for metric in ('mrr','hits1','hits10'):
                group=[float(row[metric]) for (g,p,k),row in scores.items()
                        if row['graphs']=='1' and p==panel and k=='B'+str(j)]
                assert len(group)==14 and abs(np.mean(group)-float(scores['all14',panel,'B'+str(j)][metric]))<1.e-12
    export(OUT/'audit.csv',records)
    print('Checked 14 graphs x 2 panels x 5 seeds x 17 methods, score error',
          max(r['metric_error'] for r in records),'16 full-panel B4-B2 interval checks, error',
          max(r['interval_error'] or 0. for r in records))
    for panel in ('original','uniform'):
        records_p=[r for r in records if r['panel']==panel]
        print(panel, 'mean old full score',np.mean([r['B4_population'] for r in records_p]),
              'mean sample shift',np.mean([r['B4_displacement'] for r in records_p]))


if __name__=='__main__':
    main()
