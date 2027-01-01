from common39 import *
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
P,I=ct.c_void_p,ct.c_int
lib=ct.CDLL(str(ROOT/'src/libcert39.so'))
lib.checkcert.argtypes=[P,P,P,P,I,I,I,I,P];lib.checkcert.restype=None
def run(g):
    d=OUT/g
    if (d/'noself.npz').exists():return
    e,r,o,m=load(g)
    n,w=o.shape
    (unif,flow,_),hh,zz,_=common(g)
    sums={}
    for j,p in enumerate(PANELS):
        for k,(q,l) in enumerate([(10,4),(20,7),(40,13)]):
            sums[p+str(k)]=np.zeros((5,q*l*7,2,4))
        with ThreadPoolExecutor(5) as pool:
            for i in range(0,n,32768):
                sl=slice(i,min(n,i+32768))
                x=select(flow[sl],p,w);v=hh[j][sl];weights=m[sl].copy()
                lead=x[:,:,0].argmax(1)
                target=[o,unif][j][sl][np.arange(len(lead)),lead]
                weights[target==e[r[sl],0]]=0
                assert x.dtype==np.float64 and v.dtype==np.float32 and weights.dtype==np.int32 and x.shape==v.shape
                assert x.flags.c_contiguous and v.flags.c_contiguous
                def work(s):
                    z=zz[j][s][sl]
                    assert z.dtype==np.float32 and z.flags.c_contiguous
                    for k in range(3):
                        lib.checkcert(x.ctypes.data,v.ctypes.data,z.ctypes.data,weights.ctypes.data,*z.shape,s,k,sums[p+str(k)].ctypes.data)
                list(pool.map(work,range(5)))
        for k in [0,2]:np.testing.assert_allclose(sums[p+str(k)].sum(1),sums[p+'1'].sum(1),rtol=1.e-9)
    save(d/'noself.npz',**sums)
    print(g,'cert done',flush=True)
if __name__=='__main__':
    for g in sys.argv[1:]:run(g)
