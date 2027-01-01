"""Round 21: fixed panels and exact coupled last-hop perturbations."""
import argparse
import ctypes as ct
import json
import os
import time
from pathlib import Path

import numpy as np
from round13.ppr import CONFIGS
from round15.extension import for_diffusion, SMALL
from round15.flow import GRAPHS
from round16.protocol import PUBLISHED, digest, load, OUT as R16

RUN = Path(os.environ["R"])
R17 = R16.parent / 'round17'
R18 = R16.parent / 'round18'
GPU = ('WikiLink','Yelp','coin','review')
PANELS = ('original','uniform')
NATIVE = ct.CDLL(str(RUN/'src/joint.so'))
INT, PTR, DBL = ct.c_int, ct.c_void_p, ct.c_double
NATIVE.joint.argtypes = [PTR]*3 + [INT]*5 + [DBL, DBL, ct.c_bool, INT, PTR]
NATIVE.joint.restype = None
NATIVE.reduce_lists.argtypes = [INT]*5 + [PTR]*5
NATIVE.reduce_lists.restype = None


def inputs(name):
    events, rows, ori, mult = load(name)
    src, r17 = R16/name, R17/name
    uni = np.load(src/'uniform_ids.npy','r')
    info = json.loads((src/'uniform.json').read_text())
    for key, x in [('history',events),('rows',rows),('ids',uni),('original',ori)]:
        if info[key] != digest(x):
            raise ValueError((name,key))
    split = json.loads((r17/'split.json').read_text())
    n = len(rows)
    full = name in GRAPHS + SMALL
    idx = np.arange(n) if full else np.sort(np.random.default_rng(
        21000 + tuple(PUBLISHED).index(name)).choice(n, min(16384,n), replace=False))
    calrows, calids = [np.load(r17/f'cal_{f}.npy') for f in ('rows','ids')]
    if (digest(events[:split['train_end']])!=split['stream_sha256']
            or digest(calrows)!=split['cal_rows_sha256'] or digest(calids)!=split['cal_ids_sha256']
            or calrows[0]<split['fit_end'] or calrows[-1]>=split['train_end']
            or not np.array_equal(uni[:,0],ori[:,0]) or not np.array_equal(calids[:,0],events[calrows,1])):
        raise ValueError('calibration/test mismatch')
    ids = np.column_stack((ori[idx],uni[idx,1:]))
    meta = dict(name=name, queries=n, selected=len(idx), events=int(mult[idx].sum()),
                population=int(mult.sum()), idx_sha256=digest(idx), test=info, split=split,
                test_ids_sha256=digest(ids), full=full)
    # Process calibration and test independently. Strict prefix separately checked above.
    return events,idx,meta,[(calrows,calids,101),(rows[idx],ids,ori.shape[1])]


def compute(name,events,rows,ids,first,threads,ref):
    if name in GRAPHS:
        cfg = CONFIGS[name]
    else:
        events, cfg = for_diffusion(name,events)
    assert rows.dtype == np.int64 and events.dtype == np.int32 and ids.dtype == np.int32
    # TGB coalesces by (time,source,destination); row ids can decrease within a tie.
    assert np.all(np.diff(events[rows,2])>=0) and np.array_equal(ids[:,0],events[rows,1])
    if name not in ('review','coin','flight'):
        assert np.all(np.diff(rows)>0)
    assert ids.shape[1] in (101,121,201) and first in (21,101)
    nodes = int(max(events[:,:2].max(),ids.max()))+1
    assert min(events[:,:2].min(),ids.min())>=0
    if name in GPU:
        from gpu import compute_gpu
        return compute_gpu(name,events,rows,ids,first,threads,cfg,nodes)
    out = np.empty((len(rows),ids.shape[1]+int(first<ids.shape[1]),5),np.float64)
    if name=='flight':
        # All incoming mass comes from one common source, restart survives.
        for start in range(0,len(rows),2048):
            sl=slice(start,start+2048)
            for side,off in enumerate([0,first] if first<ids.shape[1] else [0]):
                src=ref[sl,:first] if not side else np.column_stack([ref[sl,:1],ref[sl,first:]])
                v=out[sl,off:off+src.shape[1]]
                v[...,:3]=src
                val,peak=src[:,:,0],src[:,:,1]
                def rival(x):
                    top=np.partition(x,-2,axis=1)[:,-2:]
                    return np.where(x==top[:,1:],top[:,:1],top[:,1:])
                surviving=val-peak
                assert np.allclose(surviving, np.where((ids[sl,:first] if not side else
                    np.column_stack((ids[sl,:1],ids[sl,first:])))==events[rows[sl],:1],cfg.restart,0.))
                v[:,:,3]=np.minimum(val-rival(val),surviving-rival(surviving))/np.where(
                    val.max(axis=1,keepdims=True)>0,val.max(axis=1,keepdims=True),1.)
                v[:,:,4]=np.minimum(peak,rival(peak))/np.where(val>0,val,1.)
        return out
    half = np.inf if cfg.half_life_days is None else cfg.half_life_days*86400.
    assert all(a.flags.c_contiguous for a in [events,rows,ids,out])
    NATIVE.joint(events.ctypes.data, rows.ctypes.data,ids.ctypes.data,nodes,len(rows),
                 ids.shape[1],first,cfg.steps,cfg.restart,half,cfg.aggregate=='sum',threads,out.ctypes.data)
    return out


def run(name,threads):
    start = time.monotonic()
    dest = RUN/name
    dest.mkdir(exist_ok=True)
    events, idx, meta, work = inputs(name)
    print(name, 'queries', len(idx), 'events',meta['events'], 'threads',threads, flush=True)
    np.save(dest/'idx.npy',idx)
    for stage,(rows,ids,first) in zip(('cal','test'),work):
        marker=dest/f'{stage}.json'
        if marker.exists():
            if json.loads(marker.read_text())['input']!=meta: raise ValueError('Existing panel changed')
            continue
        is_cal=stage=='cal'
        ref=(np.load(R17/name/'cal_flow.npy','r') if is_cal else np.load(R16/name/'test_flow.npy','r'))
        if not is_cal and not meta['full']: ref=ref[idx]
        values=compute(name,events[:meta['split']['train_end']] if is_cal else events,
                       rows,ids,first,threads,ref)
        checks={}
        for p,offset in ([('cal',0)] if is_cal else [('original',0),('uniform',first)]):
            width=101 if p!='original' else first
            fields=values[:,offset:offset+width]
            error=np.zeros(3)
            for i in range(0,len(rows),4096):
                sl=slice(i,i+4096)
                x=fields[sl]
                old=ref[sl,:width] if not offset else np.column_stack((ref[sl,:1],ref[sl,first:]))
                np.testing.assert_allclose(x[:,:,:3],old,rtol=1e-8,atol=1e-29)
                error=np.maximum(error,np.abs(x[:,:,:3]-old).max(axis=(0,1)))
                raw,largest=old[:,:,0],old[:,:,1]
                top=np.partition(raw,-2,axis=1)[:,-2:]
                rival=np.where(raw==top[:,1:],top[:,:1],top[:,1:])
                best=np.where(top[:,1:]>0,top[:,1:],1.)
                if (not np.isfinite(x).all() or x[:,:,4].min() < 0 or x[:,:,4].max()>1.+1e-9
                        or (x[:,:,3]<(raw-largest-rival)/best-1e-8).any()
                        or (x[:,:,3]>(raw-rival)/best+1e-8).any()):
                    raise ValueError((p,'impossible joint gap or overlap',i))
            # Store only the new features. Reuse all old scores, including ties.
            side=np.ascontiguousarray(fields[:,:,3:],dtype=np.float64)
            side[np.abs(side)<1e-13]=0.
            np.save(dest/f'{p}_joint.npy',side)
            checks[p]=dict(max_abs=error.tolist(),sha256=digest(side),shape=side.shape)
            print(name,p,checks[p],round(time.monotonic()-start,2),'s',flush=True)
            del side
        del fields,values
        marker.write_text(json.dumps(dict(input=meta,checks=checks),indent=2)+'\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('names',nargs='+',choices=tuple(PUBLISHED))
    parser.add_argument('--threads',type=int,default=16)
    args=parser.parse_args()
    for key in args.names: run(key,args.threads)
