"""Tiny independent prefix oracle, including simultaneous and repeated observations."""
import math
import unittest
from lift38 import *
MASK=(1<<64)-1
def mix(u):
    v=(int(u)+0x9e3779b97f4a7c15)&MASK
    v=(v^(v>>30))*0xbf58476d1ce4e5b9&MASK
    v=(v^(v>>27))*0x94d049bb133111eb&MASK
    return v^(v>>31)
def oracle(e,r,w,scale):
    u,_,t=e[r]
    prev=e[:r][e[:r,2]<t].tolist()
    hist={}
    for s,d,b in prev:
        hist.setdefault(s,{}).setdefault(b,[]).append(d)
    def anchors(s,h):
        return [(min(hist[s][b],key=mix),b) for b in sorted(hist.get(s,{}),reverse=True) if b<h]
    transitions={}
    for s,d,b in prev:
        a=anchors(s,b)
        if a:
            v,l=a[0]
            transitions.setdefault((v,d),[]).append((s,b,b-l))
    z=np.zeros(18);extra=np.zeros(24)
    L=lambda d:math.log1p(d/scale)
    for j in (0,4):
        stamps=[b for s,d,b in prev if d==w and (not j or s==u)]
        if stamps:
            z[j]=math.log1p(len(stamps))
            times=sorted(set(stamps),reverse=True)
            b=times[0]
            if j:
                z[5]=1
                z[6]=L(t-b)
                for k,m in enumerate((sum(s==u and h>b for s,d,h in prev),sum(d==w and h>b for s,d,h in prev))):
                    z[8+k]=math.log1p(m);z[10+k]=1/(1+m)
            else:z[1]=L(t-b)
            if len(times)>1:
                z[7 if j else 2]=L(b-times[1])
                if not j:z[3]=math.exp(-abs(z[1]-z[2]))
    for j,(v,at) in enumerate(anchors(u,t)[:4]):
        for rev,pair in enumerate(((v,w),(w,v))):
            witnesses=transitions.get(pair,[])
            if not witnesses:continue
            if not j:
                k=12+3*rev
                s,b,duration=witnesses[-1]
                z[k:k+3]=[math.log1p(len(witnesses)),1/(1+L(t-b)),math.exp(-abs(L(t-at)-L(duration)))]
            def kernel(wits):
                s,b,duration=max(wits,key=lambda x:(x[1],-mix(x[0])))
                f=1/(1+L(t-b))
                return f/(1+abs(math.log((t-at)/duration))),f,b>at
            if not rev:extra[16+j]=kernel(witnesses)[0]
            others=[h for h in witnesses if h[0]!=u]
            if others:
                val,f,after=kernel(others)
                extra[4*rev+j]=val
                if not rev:extra[8+j],extra[12+j],extra[20+j]=1,f,after
    gain=[0.,0.]
    a=anchors(u,t)
    if a:
        v=a[0][0]
        edges=[(y,z) for (y,z),ws in transitions.items() for _ in ws]
        for k,(v1,v2) in enumerate([(v,w),(w,v)]):
            if edges:
                expected=sum(y==v1 for y,z0 in edges)*sum(z0==v2 for y,z0 in edges)/len(edges)
                gain[k]=max(0,math.log1p(edges.count((v1,v2)))-math.log1p(expected))
    return z,extra,gain
class RoundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gen=np.random.default_rng(38)
        x=gen.integers(0,5,(130,2))
        t=1_600_000_000+np.repeat(np.cumsum(gen.integers(1,180000,26)),5)
        cls.e=np.column_stack([x,t])
        cls.r=np.arange(len(x))
        cls.a=np.tile(np.arange(6),(len(x),1)).astype('i4')
    def test_all_prefixes(self):
        e,r,a=self.e,self.r,self.a
        ind=Index('UCI',e,6,1);ex=Context('UCI',e,6,2)
        z=ind.query(r,a)
        np.testing.assert_array_equal(z,ex.query(r,a))
        y=ex.more(r,a)
        lift=Lift('UCI',e,6,1)
        raw=lift.raw(r,a)
        np.testing.assert_array_equal(z,raw[:,:,:18])
        lift.close()
        for i in r:
            for j in a[i]:
                expected,more,gain=oracle(e,i,j,86400.)
                np.testing.assert_allclose(z[i,j],expected,atol=5e-7)
                np.testing.assert_allclose(raw[i,j,18:],gain,atol=5e-7)
                np.testing.assert_allclose(y[i,j],more,atol=5e-7)
        ind.close();ex.close()
    def test_ms_and_permutation(self):
        e,r,a=self.e.copy(),self.r,self.a
        x=Context('UCI',e,6,2)
        z=x.query(r,a);y=x.more(r,a)
        x.close()
        e[:,2]*=1000
        b=Context('Reddit',e,6,1)
        np.testing.assert_array_equal(b.more(r,a[:,::-1])[:,::-1],y)
        np.testing.assert_array_equal(b.query(r,a[:,::-1])[:,::-1],z)
        b.close()
    def test_same_time_and_future(self):
        e,r,a=self.e.copy(),self.r[60:61],self.a[60:61]
        x=Context('UCI',e,6,1)
        z=x.query(r,a);y=x.more(r,a);x.close()
        e[60:,1]=5;e[61:,0]=4
        b=Context('UCI',e,6,1)
        np.testing.assert_array_equal(z,b.query(r,a))
        np.testing.assert_array_equal(y,b.more(r,a));b.close()
    def test_rank_and_masks(self):
        z=torch.tensor([[3.,2.,1.],[1.,1.,2.],[3.,3.,3.]])
        self.assertEqual(rank(z).tolist(),[2,5,4])
        self.assertTrue(np.all(masks().sum(0)[1:7]==57))
        self.assertEqual(masks().sum(0)[10:13].tolist(),[73]*3)
        self.assertEqual(extra_masks().sum(0).tolist(),[73]*7+[81]*3)
        self.assertEqual(small_mask().sum(0).tolist(),[8]*9)
        self.assertEqual(lift_masks().sum(0).tolist(),[8]*4+[16]*9)
        z=torch.arange(112).reshape(1,1,112)
        self.assertEqual(small_matrix(z)[0,0,::8].tolist(),[24,16,56,64,72,80,88,96,104])
if __name__=='__main__':unittest.main(verbosity=2)
