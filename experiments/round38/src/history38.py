from pathlib import Path
import ctypes as ct
import numpy as np
lib=ct.CDLL(str(Path(__file__).with_name('libprefix38.so')))
P,I=ct.c_void_p,ct.c_int
lib.make38.argtypes=[P,I,I,ct.c_double];lib.make38.restype=P
lib.run38.argtypes=[P,P,P,I,I,I,P];lib.run38.restype=I
lib.free38.argtypes=[P];lib.free38.restype=None
class Index:
    def __init__(self,g,ev,nodes,threads=16):
        self.e=np.ascontiguousarray(ev,dtype='i8')
        self.nodes=nodes
        self.threads=threads
        self.h=lib.make38(self.e.ctypes.data,len(ev),int(nodes),86400000. if g=='Reddit' else 86400.)
    def query(self,r,ids):
        u=np.ascontiguousarray(r,dtype='i8')
        a=np.ascontiguousarray(ids,dtype='i4')
        assert len(u)==len(a) and u.min()>=0 and u.max()<len(self.e) and 0<=a.min() and a.max()<self.nodes
        z=np.empty((*a.shape,18),'f')
        assert lib.run38(self.h,u.ctypes.data,a.ctypes.data,*a.shape,self.threads,z.ctypes.data)==len(u)
        return z
    def close(self):
        if self.h:
            lib.free38(self.h);self.h=None
