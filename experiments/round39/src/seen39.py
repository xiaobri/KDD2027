import ctypes as ct
from common39 import *
from more38 import period
S=ct.CDLL(str(ROOT/'src/libseen39.so'))
P,I=ct.c_void_p,ct.c_int
S.new39.argtypes=[P,I];S.new39.restype=P
S.del39.argtypes=[P];S.del39.restype=None
S.count39.argtypes=[P,P,P,I,I,P];S.count39.restype=I
class History:
    def __init__(self,e):
        self.e=np.ascontiguousarray(e,'i8')
        self.ptr=S.new39(self.e.ctypes.data,len(e))
    def query(self,r,a):
        r=np.ascontiguousarray(r,'i8')
        a=np.ascontiguousarray(a,'i4')
        assert r.min()>=0 and r.max()<len(self.e) and len(r)==len(a) and a.shape[1]<=101
        z=np.empty((len(r),2),'u1')
        assert not S.count39(self.ptr,r.ctypes.data,a.ctypes.data,*a.shape,z.ctypes.data)
        return z
    def close(self):
        S.del39(self.ptr);self.ptr=None
def run(g):
    d=OUT/g
    if (d/'seen.npz').exists():return
    start=time.time()
    e,r,o,w=load(g)
    h=History(e)
    q=flexible_read(d,'env')
    u=arr(R17/g,'cal_ids')
    hard=u.copy();hard[:,1:11]=q['ids'][:,1:11]
    act=u.copy();act[:,11:21]=q['ids'][:,11:21]
    train=np.stack([h.query(q['rows'],v) for v in (u,hard,act)])
    assert (train[1,:,0]>=q['stats'][:,0]+train[1,:,1]).all()
    rr,ids,_,_,_,_,mask=period(g)
    t=h.query(rr,ids)[mask]
    a=h.query(r,o);b=h.query(r,arr(R16/g,'uniform_ids'));h.close()
    rep=arr(R17/g,'repeat')
    assert np.array_equal(a[:,1],rep) and np.array_equal(b[:,1],rep)
    save(d/'seen.npz',original=a,uniform=b,period=t,cal=train)
    print(g,len(a),round(time.time()-start,1),flush=True)
if __name__=='__main__':
    for g in sys.argv[1:]:run(g)
