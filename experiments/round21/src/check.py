"""Independent brute-force and permutation checks for joint scores, ranks and gate labels."""
import unittest

import numpy as np
import torch
from round15 import correction as corr
from prepare import NATIVE
from models import predictor_inputs, protect_strength, protect_loss


def reduced(masses,restarts):
    n,k,h=masses.shape
    offsets=np.arange(n*k+1,dtype=np.int32)*h
    who=np.tile(np.arange(h,dtype=np.int32),n*k)
    out=np.empty((n,k,5))
    assert all(z.flags.c_contiguous for z in [offsets,who,masses,restarts,out])
    NATIVE.reduce_lists(h,n,k,k,2,*(z.ctypes.data for z in (offsets,who,masses,restarts,out)))
    return out


def brute(masses,restarts):
    raw=masses.sum(-1)+restarts
    cuts=np.concatenate((raw[...,None],raw[...,None]-masses),2)
    margin=np.zeros_like(raw)
    share=np.zeros_like(raw)
    for i in range(raw.shape[1]):
        rivals=np.arange(raw.shape[1])!=i
        margin[:,i]=(cuts[:,i]-cuts[:,rivals].max(1)).min(1)
        share[:,i]=np.minimum(masses[:,i],masses[:,rivals].max(1)).sum(-1)
    peak=raw.max(1,keepdims=True)
    return np.stack([raw,masses.max(-1),(masses**2).sum(-1),
                     margin/np.where(peak>0,peak,1.),share/np.where(raw>0,raw,1.)],-1)


class JointTests(unittest.TestCase):
    def test_two_examples(self):
        x=np.array([[[.06,.04,0.,0.],[.055,.035,0.,0.]],
                    [[.06,.04,0.,0.],[0.,0.,.055,.035]]])
        scores=reduced(x,np.zeros((2,2)))
        np.testing.assert_allclose(scores[:,0,3],[.05,-.5])
        np.testing.assert_allclose(scores[:,0,4],[.9,0])
        np.testing.assert_array_equal(scores[0,:,:3],scores[1,:,:3])

    def test_sparse_and_tied(self):
        rng=np.random.default_rng(2021)
        for k in (2,7,21,101):
            x=rng.integers(0,6,(48,k,13)).astype(float)*.01
            x[rng.random(x.shape)<.83]=0.
            x[0]=0.
            x[1,:,0]=.15
            x[2]=.03
            x[3,0]=x[3,1]
            restart=np.zeros(x.shape[:2])
            restart[5:,1]=.2
            out=reduced(x,restart)
            np.testing.assert_allclose(out,brute(x,restart),rtol=1.e-11,atol=1.e-12)
            perm=rng.permutation(k)
            alt=reduced(np.ascontiguousarray(x[:,perm]),np.ascontiguousarray(restart[:,perm]))
            np.testing.assert_allclose(out[:,perm],alt,atol=1.e-12)

    def test_cpu_repeated_edges_ties_and_cutoff(self):
        e=np.array([[0,1,1],[0,1,2],[0,2,2],[1,3,3],[1,4,3],[2,3,3],[2,2,3],
                    [0,3,4],[0,2,4],[0,4,5],[3,1,6]],np.int32)
        rows=np.array([7,8,9,10],np.int64)
        ids=np.tile(np.array([0,1,2,3,4,4],np.int32),(4,1))
        n=5
        for steps in (3,5,9):
            for aggregate in (True,False):
                alpha=.15
                got=np.empty((len(rows),ids.shape[1],5))
                NATIVE.joint(e.ctypes.data,rows.ctypes.data,ids.ctypes.data,n,len(rows),6,6,
                             steps,alpha,172800.,aggregate,2,got.ctypes.data)
                for r,query in enumerate(rows):
                    u,v,t=e[query]
                    weights=np.zeros((n,n))
                    for a,b,ts in e:
                        if ts>=t or a==b: continue
                        w=2.**((ts-1)/172800.)
                        weights[a,b]=weights[b,a]=w+(weights[a,b] if aggregate else 0.)
                    deg=weights.sum(1,keepdims=True)
                    trans=weights/np.where(deg>0,deg,1)
                    start=np.eye(n)[u]
                    p=start.copy()
                    for _ in range(steps-1):
                        p=(1-alpha)*(p@trans)+alpha*start
                    contrib=(1-alpha)*(p[:,None]*trans).T
                    want=brute(contrib[ids[r]][None],alpha*start[ids[r]][None])
                    np.testing.assert_allclose(got[r],want[0],atol=1.e-13)

    def test_column_invariance_and_zero(self):
        torch.manual_seed(2101)
        x=torch.rand(9,8,3,dtype=torch.float64)
        x[0]=0.
        x[1,:3]=1.
        x[2,:2]=1.
        flow=torch.stack((x.sum(2),x.amax(2),x.square().sum(2)),-1)
        side=torch.from_numpy(brute(x.numpy(),np.zeros((9,8)))[:,:,3:])
        h=torch.rand_like(x)
        z=torch.rand_like(x[:,:,0])
        a=torch.rand_like(z)
        z[0]=0.
        perm=torch.randperm(8)
        f=corr.panel(flow,z,a)
        f2=corr.panel(flow[:,perm],z[:,perm],a[:,perm])
        _,features,queries=predictor_inputs(f,h,side)
        _,other,g=predictor_inputs(f2,h[:,perm],side[:,perm])
        for key in queries:
            torch.testing.assert_close(queries[key],g[key])
        for key in features:
            torch.testing.assert_close(features[key][:,perm],other[key])
        self.assertEqual(float(protect_strength(f)[0]),0.)
        torch.testing.assert_close(corr.mixture(f,.25)[0],f.q[0])
        self.assertEqual(float(protect_loss(z[:1],protect_strength(f)[:1])),0.)


if __name__=='__main__': unittest.main(verbosity=2)
