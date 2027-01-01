import unittest
from rank39 import *
from env39 import sampler
from seen39 import History
from swap39 import Switch
from recheck39 import numeric
from lift38 import Lift
from gate39 import policy
class Tests(unittest.TestCase):
    def test_exact_cases(self):
        p=torch.tensor([[6,4,1],[1,4,2],[4,5,1],[2,5,1],[2,4,1],[2,2,2],[3,5,1]],dtype=torch.double)
        q=torch.tensor([[6,1,4],[5,1,1],[4,1,5],[2,4,1],[2,1,4],[2,2,2],[3,1,5]],dtype=torch.double)
        obs=geometry(p,q).numpy()&7
        self.assertEqual(obs.tolist(),[0,2,3,4,5,4,5])
        np.testing.assert_array_equal(obs,numeric(p.numpy(),q.numpy()))
    def test_mixtures(self):
        r=np.random.default_rng(1939)
        p=r.random((1024,21));q=r.random(p.shape)
        p/=p.sum(1,keepdims=True);q/=q.sum(1,keepdims=True)
        code=geometry(torch.tensor(p),torch.tensor(q)).numpy()&7
        np.testing.assert_array_equal(code,numeric(p,q))
        for w in np.linspace(0,1,201):
            t=(1-w)*p+w*q
            assert not ((code>=4)&(t[:,0]>t[:,1:].max(1))).any()
    def test_identity(self):
        ids=torch.tensor([[7,8,7,9,3,6,12],[2,5,6,1,3,1,3]])
        p=torch.tensor([[.14,.12,.14,.12,.16,.16,.16],[.2,.1,.1,.2,.1,.2,.1]],dtype=torch.double)
        for s in [3901,3902,3903,3904]:
            a=permutation(p,ids,s,s==3904)
            order=ids.gather(1,a)
            b=permutation(p.flip(1),ids.flip(1),s,s==3904)
            torch.testing.assert_close(order,ids.flip(1).gather(1,b).flip(1))
            torch.testing.assert_close(order.sort(1).values,ids.sort(1).values)
            torch.testing.assert_close(order[duplicated(ids)],ids[duplicated(ids)])
    def test_negatives(self):
        events=np.array([[k%5,10+k,1+k//8] for k in range(500)]+[[0,503,99],[0,504,99],[0,311,100]])
        rows=np.array([500,501])
        ids=np.array([[503]+list(range(10,110)),[504]+list(range(10,110))],'i4')
        a,st=sampler(events,rows,ids)
        assert np.all(st[:,0]==10)
        for i in range(2):
            assert not {503,504}.intersection(a[i,1:])
            assert set(a[i,1:11]).issubset(set(events[:500:5,1]))
        e=events.copy();e[502,1]=87
        np.testing.assert_array_equal(sampler(e,rows,ids)[0],a)
    def test_history(self):
        e=np.array([[1,0,0],[1,2,1],[1,3,1],[2,0,2],[1,3,3]])
        a=np.array([[2,3,0,4],[2,3,0,4],[2,3,0,4]])
        h=History(e)
        y=h.query([1,2,4],a)
        np.testing.assert_array_equal(y,[[1,0],[1,0],[3,1]])
        np.testing.assert_array_equal(h.query([1,2,4],a[:,::-1])[:,0],y[:,0])
        h.close()
        self.assertEqual(policy(np.array([0,1,2,3]),np.ones((2,102)))[1].tolist(),[False,False,True,True])
    def test_switch(self):
        rng=np.random.default_rng(39)
        e=np.column_stack([rng.integers(0,6,(200,2)),np.repeat(np.arange(20)*900,10)])
        row=np.arange(150);a=np.tile(np.arange(6),(150,1))
        h=Switch('UCI',e,6);x=h.query(row,a)
        q=Lift('UCI',e,6,2);z=q.raw(row,a)
        np.testing.assert_allclose(x[:,:,:8],z[:,:,[4,5,6,7,18,19,13,14]],atol=1e-7)
        assert np.all(h.stat[:,1]>=h.stat[:,2]) and np.all(h.stat[:,2]>0)
        h.close();q.close()
        e[150:,:2]=0
        h=Switch('UCI',e,6)
        np.testing.assert_array_equal(x,h.query(row,a))
        h.close()
if __name__=='__main__':unittest.main(verbosity=2)
