"""Frozen Round17 inputs, train-only calibration, then sampled or full dual-panel ranking."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from scipy.stats import rankdata

from round10.run import init_device
from round15 import correction as corr
from round15.experiment import arrays, batch, save_json
from round17.predict import counts_file
from round17.calibrate import verify_inputs
from round17.rank import select
from round18.fit import read_fit, bins, gaps
from prepare import PANELS, PUBLISHED, RUN, R16, R17, R18, digest
import models

SEEDS=range(5)
CODE=sha256(Path(models.__file__).read_bytes()).hexdigest()


def read_features(name,mode):
    dest=RUN/name
    stage='cal' if mode=='cal' else 'test'
    manifest=json.loads((dest/f'{stage}.json').read_text())
    x=np.load(dest/f'{mode}_joint.npy','c')
    if digest(x)!=manifest['checks'][mode]['sha256']:
        raise ValueError('altered side input')
    return x,manifest['input']


def train(name,start):
    dest=RUN/'final'/name
    dest.mkdir(exist_ok=True)
    side,meta=read_features(name,'cal')
    split=meta['split']
    root=R17/name
    verify_inputs(split,json.loads((root/'cal_flow.json').read_text()))
    hist=np.load(root/'cal_counts.npy','c')
    dev='cuda'
    history=torch.from_numpy(hist).to(dev)
    extra=torch.from_numpy(side).to(dev)
    for seed in SEEDS:
        path=dest/f'fit_{seed}.json'
        ref=read_fit(name,seed)
        assert ref['split']==split and digest(hist)==ref['history_sha256']
        source=arrays(root,'cal',seed)
        assert [digest(x) for x in source]==ref['cal_sha256']
        if path.exists():
            assert json.loads(path.read_text())['code']==CODE
            continue
        data=batch(source,slice(None),dev)
        assert corr.select_weight(data,False)==ref['fixed']
        result=models.fit(data,history,extra,ref['fixed'])
        save_json(path,dict(**result,seed=seed,name=name,code=CODE,
                            calibration_sha256=ref['cal_sha256'],split=split,
                            fixed_checkpoint=ref['checkpoint_sha256']))
        print(name,'fit',seed,'max grad',max(x['grad'] for key in ('gates','residuals')
            for x in result[key].values()),'elapsed',round(time.monotonic()-start,1),flush=True)


@torch.no_grad()
def audit_sample(f,a,h,z,x,fit,ref,expected):
    n=min(len(f),24)
    flow,age,hist,logits,joint=[torch.as_tensor(t[:n].copy()) for t in (f,a,h,z,x)]
    data=corr.panel(flow,logits,age)
    s,w=models.score(data,hist,joint,fit,ref)
    np.testing.assert_array_equal(2*rankdata(-s.numpy(),axis=1)[:,0,:],expected[:n])
    rng=np.random.default_rng(2121)
    idx=torch.as_tensor(rng.permutation(s.shape[1]))
    other=corr.panel(flow[:,idx],logits[:,idx],age[:,idx])
    t,v=models.score(other,hist[:,idx],joint[:,idx],fit,ref)
    torch.testing.assert_close(s[:,idx],t,atol=1.e-10,rtol=1.e-10)
    for j in w:
        torch.testing.assert_close(w[j],v[j],atol=1.e-11,rtol=1.e-11)


@torch.no_grad()
def rank(name,mode,start):
    dest=RUN/'final'/name
    dest.mkdir(exist_ok=True)
    side,meta=read_features(name,mode)
    assert meta==json.loads((RUN/name/'cal.json').read_text())['input']
    idx=np.load(RUN/name/'idx.npy')
    assert digest(idx)==meta['idx_sha256']
    n=len(idx)
    width=21 if name in ('coin','flight') else 101
    k=width if mode=='original' else 101
    check=dest/f'{mode}_checks.json'
    if check.exists() and json.loads(check.read_text())['code']==CODE:
        return
    fits=[json.loads((dest/f'fit_{s}.json').read_text()) for s in SEEDS]
    refs=[read_fit(name,s) for s in SEEDS]
    for s in SEEDS:
        assert fits[s]['name']==name and fits[s]['seed']==s and fits[s]['code']==CODE
        assert fits[s]['fixed']==refs[s]['fixed'] and fits[s]['split']==meta['split']
    flow=np.load(R16/name/'test_flow.npy','r')
    age=np.load(R16/name/'age.npy','r')
    hist=np.load(counts_file(name,mode),'r')
    z=[np.load(R17/name/f'{mode}_logits_{s}.npy','r') for s in SEEDS]
    expected=np.load(R18/name/f'{mode}_rank2.npy','r')
    prev=np.load(R17/name/f'{mode}_rank2.npy','r')
    band=np.load(R18/name/f'{mode}_group.npy','r')
    assert side.shape==(n,k,2) and hist.shape==(len(flow),k,3)
    assert expected.shape==(len(flow),5,11) and all(v.shape==hist.shape[:2] for v in z)
    output=np.empty((n,5,len(models.METHODS)),np.uint8)
    # Per-list diagnostics use symmetric averages if the top is tied.
    confidence=np.empty((n,4),np.float64)
    weights=np.empty((n,5,len(models.GATE)),np.float32)
    size=4096
    audits=0
    for i in range(0,n,size):
        sl=slice(i,min(i+size,n))
        pick=idx[sl]
        f=select(flow[pick],mode,width)
        a=select(age[pick],mode,width)
        h=hist[pick]
        x=side[sl]
        np.testing.assert_array_equal(bins(gaps(f[:,:,0]),refs[0]['limits']),band[pick])
        ht,xt,ft,at=[torch.as_tensor(t,device='cuda') for t in (h,x,f,a)]
        for seed in SEEDS:
            logits=z[seed][pick]
            data=corr.panel(ft,torch.as_tensor(logits,device='cuda'),at)
            if seed==0:
                top=(data.raw==data.raw.amax(1,keepdim=True)).double()
                feats=torch.stack((corr.gap(data.raw),data.protected,xt[:,:,0],xt[:,:,1]),dim=2)
                confidence[sl]=((top[:,:,None]*feats).sum(1)/top.sum(1,keepdim=True)).cpu().numpy()
            scores,gate=models.score(data,ht,xt,fits[seed],refs[seed])
            if not torch.isfinite(scores).all(): raise ValueError('nonfinite scores')
            output[sl,seed]=models.ranks(scores).cpu().numpy()
            weights[sl,seed]=torch.stack(list(gate.values()),1).cpu().numpy()
            if i==0 or sl.stop==n:
                audit_sample(f,a,h,logits,x,fits[seed],refs[seed],output[sl,seed])
                audits+=min(24,len(pick))
        np.testing.assert_array_equal(output[sl,:,:5],expected[pick][:,:,[0,1,2,9,10]])
        np.testing.assert_array_equal(output[sl,:,[0,1,2,4]],prev[pick])
        if i%(size*16)==0:
            print(name,mode,sl.stop,n,'elapsed',round(time.monotonic()-start,1),flush=True)
    assert output.min()>=2 and output.max()<=2*k
    file=dest/f'{mode}.npz'
    np.savez(file,ranks=output,confidence=confidence,weights=weights)
    save_json(check,dict(name=name,mode=mode,code=CODE,rank_sha256=digest(output),lists=n,
                         events=meta['events'],methods=models.METHODS,gates=list(models.GATE),
                         reference_ranks=n*5*5,permutation_lists_seeds=audits,
                         elapsed=time.monotonic()-start))
    print(name,mode,'finished',n,'peak GiB',round(torch.cuda.max_memory_allocated()/2**30,2),
          'elapsed',round(time.monotonic()-start,1),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('names',nargs='+',choices=tuple(PUBLISHED))
    parser.add_argument('--stage',choices=('train','rank','both'),default='both')
    args=parser.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','2','6')
    init_device()
    torch.backends.cuda.matmul.allow_tf32=False
    for name in args.names:
        start=time.monotonic()
        if args.stage!='rank':
            train(name,start)
        if args.stage!='train':
            for mode in PANELS:
                rank(name,mode,start)


if __name__=='__main__': main()
