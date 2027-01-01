"""Build portable sufficient statistics. Keep graph and seed identities, multiplicities and ties."""
from lift38 import *
ADDED=NAMES_L
MODELS=dict.fromkeys(ADDED)
METHODS=METHODS[:5]+ADDED
from round15.extension import NAMES
from round15.flow import GRAPHS
from round18 import METHODS as OLD_METHODS
import pandas as pd
CONST=('first','repeat','low','mid','high','zero','sample','early','late','transfer_list','no_transfer_list',
       'forward_positive','no_forward_positive')
VAR=('sum_better','ppr_better','rr_tie','leaders_overlap','leaders_separate','both_hit1','ppr_only','sum_only','neither')
def reduce(g):
    d=OUT/g
    info=json.loads((d/'lift.json').read_text())
    assert info['methods']==list(MODELS)
    with np.load(d/'profile.npz') as f: prof=dict(f)
    ctx=np.load(d/'context.npz')['flags']
    n=info['n'];m=prof['weights'];rep=prof['repeat'];dates=prof['block']
    e,r,ori,wt=load(g)
    assert np.array_equal(m,wt)
    stamp=e[r,2].astype('i8')
    split=stamp[n//2]
    if split==stamp[0]:split=stamp[stamp>split][0]
    bidx=np.r_[0,1+np.flatnonzero(np.diff(dates))]
    name=label(g)
    means=pd.read_csv(ROOT/'prior/seeds.csv')
    subset=means[(means.graph==name)&(means.group=='all')]
    for j,p in enumerate(PANELS):
        path=d/(p+'_lift.npz')
        if path.exists():continue
        ref=arr(R18/g,p+'_rank2')
        new=arr(d,p+'_lift')
        assert len(m)==n and new.shape==(n,5,len(MODELS))
        conf=prof[p+'_gap'];flags=prof[p]
        static=np.stack([~rep,rep,conf==0,conf==1,conf==2,conf==3,prof['sample'],stamp<split,stamp>=split,
                         ctx[:,2+j]==1,ctx[:,2+j]==0,ctx[:,0]==1,ctx[:,0]==0],1)
        a=len(METHODS);b=len(bidx)
        totals=np.zeros((b,5,a))
        hit=np.zeros((2,5,a))
        sub=np.zeros((len(CONST)+len(VAR),5,a+1))
        trans=np.zeros((2,5,a,4))
        oracle=np.zeros((5,4))
        for i in range(0,n,65536):
            sl=slice(i,min(i+65536,n))
            w=m[sl].astype(float)
            ix=np.concatenate([ref[sl][:,:,[0,1,2,9,10]],new[sl]],axis=2)
            assert ix.min()>=2 and ix.max()<=(42 if not j and g in ('flight','coin') else 202)
            rr=2./ix
            br=np.r_[0,np.flatnonzero(np.diff(dates[sl]))+1]
            idx=np.searchsorted(dates[bidx],dates[sl][br])
            totals[idx]+=np.add.reduceat(rr*w[:,None,None],br,axis=0)
            first=ix==2
            for k,t in enumerate([first,ix<=20]):hit[k]+=(w@t.reshape(len(w),-1)).reshape(5,a)
            for k,base in enumerate([0,4]):
                h=first[:,:,base:base+1];q=ix[:,:,base:base+1]
                for x,v in enumerate([first&~h,h&~first,ix<q,ix>q]):
                    trans[k,:,:,x]+=(w@v.reshape(len(w),-1)).reshape(5,a)
            pc=first[:,:,0];qc=first[:,:,1];over=(flags[sl]&1)>0
            px=ix[:,:,0];qx=ix[:,:,1]
            mask=np.stack([qx<px,qx>px,qx==px,over,~over,pc&qc,pc&~qc,qc&~pc,~(pc|qc)],2)
            for c,t in enumerate([np.maximum(rr[:,:,0],rr[:,:,1]),pc|qc,
                  ((flags[sl]&6)==0)&~over,flags[sl]>1]):oracle[:,c]+=w@t
            x=np.concatenate((np.ones((*ix.shape[:2],1)),rr),axis=2)
            sub[:len(CONST)]+=((static[sl]*w[:,None]).T@x.reshape(len(w),-1)).reshape(len(CONST),5,-1)
            sub[len(CONST):]+=((mask*w[:,None,None]).transpose(1,2,0)@x.transpose(1,0,2)).transpose(1,0,2)
        count=np.add.reduceat(m.astype('i8'),bidx)
        assert count.sum()==m.sum()
        point=np.stack([totals.sum(0),*hit])/count.sum()
        for k,metric in enumerate(['mrr','hits1','hits10']):
            for ii,method in enumerate(['ppr','sum8','fixed','matched','full']):
                row=subset[(subset.metric==metric)&(subset.method==method)&(subset.panel==p)]
                assert len(row)==1,(g,p,metric,method,len(row))
                np.testing.assert_allclose(point[k,:,ii],row[[f'seed_{s}' for s in range(5)]].values[0],atol=3e-11,rtol=0)
        for block in [('early','late'),('first','repeat'),('ppr_only','sum_only','both_hit1','neither'),('low','mid','high','zero'),('sum_better','ppr_better','rr_tie')]:
            v=sub[[(CONST+VAR).index(t) for t in block]].sum(0)
            np.testing.assert_allclose(v[:,1:],totals.sum(0),rtol=2e-10)
            assert np.all(v[:,0]==count.sum())
        save(path,g=g,graph=name,methods=METHODS,block=dates[bidx],count=count,total=totals,hit=hit,
             groups=CONST+VAR,sub=sub,oracle=oracle,trans=trans,point=point,
             graph_id=(*GRAPHS,*NAMES).index(g),sample_rows=prof['sample'].sum(),cut=split)
        print(g,p,n,'TL vs A10/TP/TX/TO',np.round(point[0].mean(0)[9]-point[0].mean(0)[[4,10,11,13]],6),flush=True)
if __name__=='__main__':
    for g in sys.argv[1:]:reduce(g)
