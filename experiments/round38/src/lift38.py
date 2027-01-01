from extra38 import *
null=ct.CDLL(str(ROOT/'src/libnull38.so'))
null.init_null.argtypes=[P,I,I,ct.c_double];null.init_null.restype=P
null.feat_null.argtypes=[P,P,P,I,I,I,P];null.feat_null.restype=I
null.end_null.argtypes=[P];null.end_null.restype=None
class Lift(Index):
    def __init__(self,g,e,nodes,threads=16):
        self.e=np.ascontiguousarray(e,dtype='i8');self.nodes=int(nodes);self.threads=threads
        self.h=null.init_null(self.e.ctypes.data,len(e),int(nodes),86400000. if g=='Reddit' else 86400.)
    def raw(self,r,ids):
        u=np.ascontiguousarray(r,'i8');a=np.ascontiguousarray(ids,'i4')
        assert len(u)==len(a) and u.min()>=0 and u.max()<len(self.e) and 0<=a.min() and a.max()<self.nodes
        z=np.empty((*a.shape,20),'f')
        assert null.feat_null(self.h,u.ctypes.data,a.ctypes.data,*a.shape,self.threads,z.ctypes.data)==len(u)
        return z
    def close(self):
        if self.h:null.end_null(self.h);self.h=None
NAMES_L=['L','O','U','R','TL','TP','TX','TH','TO','TU','TR','TG','TG0']
KEYS_L=['T','P','X','H','O','L','U','R','G','G0']
def lift_masks():
    keys=[[x] if len(x)==1 else ['T',x[1:]] for x in NAMES_L]
    return np.repeat(np.array([[k in a for a in keys] for k in KEYS_L],float),8,axis=0)
def buildlift(f,z,a,h,v,ref):
    base,x,off=features(f,z,a,h,v[:,:,:18],ref)
    old=reference(base,off,ref)
    r=base[:,:,8:9]
    l,b=v[:,:,18:].double().unbind(-1)
    af,al,bf,bl=[v[:,:,k].double() for k in [13,14,16,17]]
    pos=torch.stack((l,b,l*af,l*al),2)
    rev=torch.stack((b,l,b*bf,b*bl),2)
    sym=torch.stack((torch.maximum(l,b),torch.minimum(l,b),torch.maximum(l*af,b*bf),torch.maximum(l*al,b*bl)),2)
    gate=(base[:,:,4]-base[:,:,5]).abs().sum(1)[:,None,None]*.5*(base[:,:,4].sum(1)[:,None,None]>0)
    def pair(m):return torch.cat((m,m*r),2)
    H=x[:,:,:4]
    cols=[x[:,:,16:24],x[:,:,24:32],x[:,:,-8:],pair(H),x[:,:,40:48],pair(pos),pair(sym),pair(rev),pair(pos)*gate,x[:,:,24:32]*gate]
    return torch.cat(cols,2),old
@torch.inference_mode()
def train(g):
    d=OUT/g
    root=R17/g
    e,_,_,_=load(g)
    fit=read_fit(g,0)
    rows=arr(root,'cal_rows');ids=arr(root,'cal_ids')
    e=e[:fit['split']['train_end']]
    ix=Lift(g,e,max(ids.max(),e[:,:2].max())+1)
    raw=ix.raw(rows,ids)
    assert np.array_equal(raw[:,:,:18],np.load(d/'cal.npz')['raw'])
    v=cuda(raw);ix.close()
    h=cuda(arr(root,'cal_counts'));a=cuda(arr(root,'cal_age'));f=cuda(arr(root,'cal_flow'))
    for s in range(5):
        path=d/f'liftfit_{s}.npz'
        if path.exists():continue
        start=time.time()
        ref=read_fit(g,s)
        X,old=buildlift(f,cuda(arr(root,f'cal_logits_{s}')),a,h,v,ref)
        model=optimize(None,X,old,lift_masks(),True)
        save(path,**model,methods=NAMES_L,device=int(os.environ['CUDA_VISIBLE_DEVICES']))
        print(g,s,model['iterations'],model['grad'].max(),round(time.time()-start,2),flush=True)
        del X,old
if __name__=='__main__':
    setup()
    for g in sys.argv[1:]:train(g)
