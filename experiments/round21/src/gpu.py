"""CUDA walks for long/dense cases, batched output of sparse last-hop vectors."""
import ctypes as ct
import os
import time

import numpy as np

from round15.long import index
from round16.long import groups
from prepare import INT, PTR, DBL, NATIVE, RUN


def ptrs(*arrays):
    assert all(x.flags.c_contiguous for x in arrays)
    return [x.ctypes.data for x in arrays]


def compute_gpu(name,events,rows,ids,first,threads,cfg,nodes):
    import torch
    dev=os.environ['CUDA_VISIBLE_DEVICES']
    assert dev in ('0','2','6') and torch.cuda.device_count()==1
    free=torch.cuda.mem_get_info()[0]/2**30
    if free<26: raise RuntimeError(f'low memory on {dev}, {free}')
    start=time.monotonic()
    long=name in ('coin','review')
    times=events[rows,2]
    sources=events[rows,0]
    order,bounds=groups(times,sources)
    src,cut=[a[order[bounds[:-1]]] for a in (sources,times)]
    lib=ct.CDLL(str(RUN/'src'/('long.so' if long else 'medium.so')))
    width=ids.shape[1]
    out=np.empty((len(rows),width+int(width!=first),5))
    print('GPU',dev,name,'free',round(free,2),'GiB, queries',len(src),flush=True)
    if long:
        layout=index(events,cut,nodes,cfg.half_life_days*86400.)
        degree=np.diff(layout[4])
        lib.collect.argtypes=[INT]*8+[DBL]+[PTR]*14
    else:
        lib.medium_init.argtypes=[PTR,INT,INT,PTR,INT,DBL,DBL]
        lib.medium_init.restype=PTR
        lib.medium_free.argtypes=[PTR]
        lib.medium_free.restype=None
        lib.degrees.argtypes=[PTR,PTR]
        lib.collect.argtypes=[PTR]+[INT]*4+[PTR]*8
        u,v=events[:,:2].T
        keys=np.minimum(u,v).astype(np.int64)*nodes+np.maximum(u,v)
        ix=np.argsort(keys,kind='stable').astype(np.int32)
        del keys
        handle=lib.medium_init(events.ctypes.data,len(events),nodes,ix.ctypes.data,int(cut[0]),
                               cfg.restart,(cfg.half_life_days or 0)*86400.)
        if not handle: raise MemoryError(name)
        degree=np.empty(nodes,np.int32)
        assert not lib.degrees(handle,degree.ctypes.data)
        bipartite=int(v.max()<u.min() and ids.max()<u.min())
    try:
        a=0
        while a<len(src):
            b=min(a+4096,len(src))
            while True:
                pos=order[bounds[a]:bounds[b]]
                subset=ids[pos]
                offsets=np.r_[0,degree[subset].ravel().cumsum()]
                if offsets[-1]<95000000: break
                if b-a<2: raise MemoryError('one large source')
                b=a+(b-a)//2
            slots=offsets.astype(np.int32)
            who=np.empty(slots[-1],np.int32)
            mass=np.empty(slots[-1],np.float64)
            starts=(bounds[a:b+1]-bounds[a]).astype(np.int32)
            mapping=np.repeat(np.arange(b-a,dtype=np.int32),np.diff(starts))
            vec=ptrs(starts,mapping,subset,slots,who,mass)
            if long:
                status=lib.collect(nodes,len(layout[0])-1,len(layout[1]),len(layout[5]),a,b-a,
                    width,cfg.steps,cfg.restart,*ptrs(*layout,src[a:b]),*vec)
            else:
                status=lib.collect(handle,b-a,width,cfg.steps,bipartite,*ptrs(src[a:b],cut[a:b]),*vec)
            if status or who.min()<0 or who.max()>=nodes or mass.min()<0 or not np.isfinite(mass).all():
                raise ValueError('bad GPU outputs')
            restart=cfg.restart*(sources[pos,None]==subset)
            reduced=np.empty((len(pos),out.shape[1],5))
            NATIVE.reduce_lists(nodes,len(pos),width,first,threads,*ptrs(slots,who,mass,restart,reduced))
            out[pos]=reduced
            print(name,b,len(src),'cells',len(who),'elapsed',round(time.monotonic()-start,2),flush=True)
            del who,mass,reduced
            a=b
    finally:
        if not long: lib.medium_free(handle)
    return out
