"""Descriptive follow-up using frozen ranks. No fitting or selection of new models."""
import csv
import json
from pathlib import Path

import numpy as np
from audit import ROOT, OUT, export, table

NAMES=('all','old_stable','newly_stable','still_unstable','nonunique_or_tiny','first','repeat')
TARGETS=(0,1,4,5,6,9,10,11,13,14,15,16)
PAIRS=((13,4),(13,11),(13,14),(15,14),(13,15),(10,9),(5,4),(6,4))


def measure(r,w):
    values={}
    for j in TARGETS:
        rr=r[:,:,j]
        values[f'mrr_B{j}']=np.average((2./rr).mean(axis=1),weights=w)
        values[f'hit_B{j}']=np.average((rr==2).mean(axis=1),weights=w)
    for j,k in PAIRS:
        tj,tk=r[:,:,j]==2,r[:,:,k]==2
        values[f'fixed_B{j}_B{k}']=np.average((tj&~tk).mean(1),weights=w)
        values[f'broken_B{j}_B{k}']=np.average((tk&~tj).mean(1),weights=w)
        values[f'delta_B{j}_B{k}']=values[f'mrr_B{j}']-values[f'mrr_B{k}']
    return values


def main():
    results=[]
    st={(row['graph'],row['panel']):row for row in table(OUT/'stability.csv')}
    for manifest in sorted(ROOT.glob('*/test.json')):
        meta=json.loads(manifest.read_text())['input']
        name=meta['name']
        label='tgbl-'+name if name in ('coin','flight','review') else name
        idx=np.load(manifest.parent/'idx.npy')
        w=(np.load(ROOT.parent/'round7'/name/'test_mult.npy','r')[idx] if label.startswith('tgbl-')
            else np.ones(len(idx)))
        repeat=np.load(ROOT.parent/'round17'/name/'repeat.npy','r')[idx]
        for mode in ('original','uniform'):
            file=np.load(OUT/name/(mode+'.npz'))
            ranks,conf=file['ranks'],file['confidence']
            positive=conf[:,0]>1.e-12
            old=conf[:,1]>1.e-12
            new=conf[:,2]>1.e-12
            assert not np.any(old&~new) and not np.any(new&~positive)
            assert w[new&~old].sum()==int(st[label,mode]['added_n'])
            groups=(np.ones(len(w),bool),old,new&~old,positive&~new,~positive,~repeat,repeat)
            assert (np.stack(groups[1:5]).sum(0)==1).all()
            for title,mask in zip(NAMES,groups):
                if not mask.any(): continue
                results.append(dict(graph=label,panel=mode,group=title,scope='within_graph',
                     graphs=1,lists=int(mask.sum()),events=int(w[mask].sum()),
                     **measure(ranks[mask],w[mask])))
    raw=list(results)
    fields=list(raw[0])[7:]
    for mode in ('original','uniform'):
        for group in NAMES:
            selected=[r for r in raw if r['group']==group and r['panel']==mode]
            for avg in ('event_weighted','graph_equal'):
                weight=[r['events'] if avg=='event_weighted' else 1 for r in selected]
                values={key:np.average([r[key] for r in selected],weights=weight) for key in fields}
                results.append(dict(graph='all14',panel=mode,group=group,scope=avg,
                    graphs=len(selected),lists=sum(r['lists'] for r in selected),
                    events=sum(r['events'] for r in selected),**values))
                if avg=='event_weighted':
                    print(mode,group,results[-1]['events'],'PPR H1',round(values['hit_B0'],5),
                         'B13 minus B4/B11/B14 and B10 minus B9 (x1k)',
                         *(round(values[k]*1000,4) for k in ('delta_B13_B4','delta_B13_B11',
                                                              'delta_B13_B14','delta_B10_B9')))
    export(OUT/'diagnostics.csv',results)


if __name__=='__main__':main()
