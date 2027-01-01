"""Top-one decomposition, stratified by label-free branch leader agreement."""
from common38 import *
def main(g):
    d=OUT/g
    paths=[d/f'{p}_rescue.npz' for p in PANELS]
    if all(x.exists() for x in paths):return
    with np.load(d/'profile.npz') as q:prof=dict(q)
    w=prof['weights']
    methods=['ppr','sum8','fixed','A9','A10','matched','directed','symmetric','capped_T','capped_F','TL','TP','TX','TO','TU','TG','TG0']
    names=['ppr','sum8','fixed','A9','A10']+sum([json.loads((d/(s+'.json')).read_text())['methods'] for s in ('result','extra','lift')],[])
    for j,p in enumerate(PANELS):
        if paths[j].exists():continue
        ref=arr(R18/g,p+'_rank2')
        others=[arr(d,p+'_'+k) for k in ['new','extra','lift']]
        cats=['both','ppr','sum8','neither']
        useful=['overlap','separate','low','mid','high','zero','all','separate_low','separate_high']
        tall=np.zeros((len(useful),len(cats),len(methods)+1))
        for i in range(0,len(w),65536):
            sl=slice(i,i+65536)
            mask=np.concatenate([ref[sl][:,:,[0,1,2,9,10]]]+[v[sl] for v in others],axis=2)
            hit=mask[:,:,[names.index(m) for m in methods]]==2
            x=hit[:,:,0];y=hit[:,:,1]
            label=(~x)*2+(~y).astype(int)
            seen=(prof[p][sl]&1)>0
            band=prof[p+'_gap'][sl,None]
            vals=np.concatenate((np.ones((*hit.shape[:2],1),bool),hit),2).reshape(-1,len(methods)+1).astype(float)
            for k,gate in enumerate([seen,~seen,band==0,band==1,band==2,band==3,True,(~seen)&(band==0),(~seen)&(band==2)]):
                a=(np.arange(4)[:,None,None]==label)*gate*w[sl][None,:,None]
                tall[k]+=a.reshape(4,-1)@vals
        assert tall[6,:,0].sum()==5*w.sum()
        np.testing.assert_array_equal(tall[0]+tall[1],tall[6])
        np.testing.assert_array_equal(tall[2:6].sum(0),tall[6])
        assert tall[1,0,0]==0
        save(paths[j],values=tall,methods=methods,groups=useful,labels=cats)
    print('done',g,flush=True)
if __name__=='__main__':
    pending={p.parent.name for p in OUT.glob('*/result.json')}
    while pending:
        for g in sorted(pending):
            if all((OUT/g/(k+'.json')).exists() for k in ['extra','lift']):
                main(g);pending.remove(g)
        if pending:time.sleep(3)
