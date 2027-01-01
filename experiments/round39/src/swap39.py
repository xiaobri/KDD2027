from extra38 import optimize
from common39 import *
import ctypes as ct
S=ct.CDLL(str(ROOT/'src/libswap39.so'))
P,I=ct.c_void_p,ct.c_int
S.init_swap.argtypes=[P,I,I,ct.c_double,P];S.init_swap.restype=P
S.end_swap.argtypes=[P];S.end_swap.restype=None
S.get_swap.argtypes=[P,P,P,I,I,I,P];S.get_swap.restype=I
SWAPS=['TL','shuf1','shuf2','shuf3','retrain1','retrain2','retrain3']
class Switch:
    def __init__(self,g,e,num):
        self.e=np.ascontiguousarray(e,'i8');self.num=int(num)
        self.stat=np.zeros((3,4),'i8')
        self.h=S.init_swap(self.e.ctypes.data,len(e),self.num,86400.*(1000 if g=='Reddit' else 1),self.stat.ctypes.data)
    def query(self,r,ids):
        u=np.ascontiguousarray(r,'i8');a=np.ascontiguousarray(ids,'i4')
        assert u.min()>=0 and u.max()<len(self.e) and len(a)==len(r) and 0<=a.min() and a.max()<self.num
        z=np.empty((*a.shape,20),'f')
        assert S.get_swap(self.h,u.ctypes.data,a.ctypes.data,*a.shape,18,z.ctypes.data)==len(r)
        return z
    def close(self):
        if self.h:S.end_swap(self.h);self.h=None
def parts(x):
    c,hit,age,period=x[:,:,:4].double().unbind(-1)
    t=torch.stack((c*c,hit/(1+age),hit*(-age).exp(),(period>0)*torch.exp(-(age-period).abs())),2)
    l,b,f,a=x[:,:,4:].double().reshape(*x.shape[:2],4,4).unbind(-1)
    return t,torch.stack([l,b,l*f,l*a],3)
def make(data,t,l):
    z=corr.divide(data.q-data.p,data.q+data.p)
    return torch.cat([t,t*z[:,:,None]],2),torch.cat([l,l*z[:,:,None,None]],3)
def fit(g,idx,refs):
    d=OUT/g;root=R17/g
    r=arr(root,'cal_rows');a=arr(root,'cal_ids')
    t,l=parts(cuda(idx.query(r,a)))
    f,age,h=[cuda(arr(root,'cal_'+v)) for v in ['flow','age','counts']]
    models=[];grads=[]
    for s in range(5):
        ref=refs[s]
        data=corr.panel(f,cuda(arr(root,f'cal_logits_{s}')),age)
        old=base(data,h,ref)
        T,L=make(data,t,l)
        mask=np.vstack([np.ones((8,3)),np.repeat(np.eye(3),8,axis=0)])
        mat=torch.cat((T,L[:,:,1:].flatten(2)),2)
        est=optimize(None,mat,old,mask,True)
        orig=np.load(R38/g/f'liftfit_{s}.npz')['w']
        wt=np.zeros((8,7));wl=np.zeros((8,7))
        wt[:,:4]=orig[:8,4:5];wl[:,:4]=orig[40:48,4:5]
        wt[:,4:]=est['w'][:8]
        for j in range(3):wl[:,4+j]=est['w'][8+8*j:16+8*j,j]
        models.append(np.stack((wt,wl)))
        grads.append(est['grad'])
    save(d/'swapfit.npz',w=np.stack(models),grad=np.stack(grads))
    return cuda(np.stack(models))
def score(f,h,a,z,t,l,ref,model):
    data=corr.panel(f,z,a)
    old=base(data,h,ref)
    T,L=make(data,t,l)
    pred=T@model[0]+(torch.cat([L,L[:,:,1:]],2)*model[1].T).sum(-1)
    return rank(old.unsqueeze(-1)+.5*torch.tanh(2*pred)),rank(old)
@torch.inference_mode()
def run(g):
    d=OUT/g;d.mkdir(exist_ok=True)
    if (d/'swap.json').exists():return
    start=time.time()
    refs=[read_fit(g,s) for s in range(5)]
    e,r,o,m=load(g);n,w=o.shape
    idx=Switch(g,e,e[:,:2].max()+1)
    print(g,'index',idx.stat.tolist(),round(time.time()-start,1),flush=True)
    models=fit(g,idx,refs)
    (ua,flow,age),hh,zz,baseline=common(g)
    target=[arr(R38/g,p+'_lift') for p in PANELS]
    paths,store=batches(d,'swap',n,SWAPS)
    err=np.zeros((2,2),'i8');batch=8192
    exposure=np.zeros((2,3,2))
    def get(i):
        sl=slice(i,min(n,i+batch))
        return sl,idx.query(r[sl],np.column_stack([o[sl],ua[sl,1:]]))
    with ThreadPoolExecutor(1) as pool:
        future=pool.submit(get,0)
        for i in range(0,n,batch):
            sl,v=future.result()
            if sl.stop<n:future=pool.submit(get,sl.stop)
            t,l=parts(cuda(v))
            f,a,wt=cuda(flow[sl]),cuda(age[sl]),cuda(m[sl]).double()
            for j,p in enumerate(PANELS):
                F,A,T,L=[pick(x,j,w) for x in (f,a,t,l)]
                changed=(L[:,:,1:]!=L[:,:,:1]).any(3)
                exposure[j]+=(wt@torch.cat([changed.any(1),changed[:,0]],1).double()).reshape(2,3).T.cpu().numpy()
                h=cuda(hh[j][sl])
                scores,ref=zip(*[score(F,h,A,cuda(zz[j][s][sl]),T,L,refs[s],models[s]) for s in range(5)])
                pred=torch.stack(scores,1).cpu().numpy()
                store[j][sl]=pred
                err[j,0]+=(torch.stack(ref,1).cpu().numpy()!=baseline[j][sl,:,10]).sum()
                err[j,1]+=(pred[:,:,0]!=target[j][sl,:,4]).sum()
            if i%(batch*60)==0 or sl.stop==n:print(g,sl.stop,n,round(time.time()-start,1),err.sum(),flush=True)
            if err.sum():raise ValueError(err)
    idx.close();flush(paths,store)
    writej(d/'swap.json',dict(graph=g,n=n,device=int(os.environ['CUDA_VISIBLE_DEVICES']),stats=idx.stat.tolist(),
        err=err.tolist(),seconds=time.time()-start,exposure=(exposure/m.sum()).tolist(),methods=SWAPS))
if __name__=='__main__':
    setup()
    for g in sys.argv[1:]:run(g);gc.collect();torch.cuda.empty_cache()
