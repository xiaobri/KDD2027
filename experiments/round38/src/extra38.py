from history38 import ct,Index,P,I
from opt38 import *
from scipy.optimize import minimize
ext=ct.CDLL(str(ROOT/'src/libwitness38.so'))
ext.init_ext.argtypes=[P,I,I,ct.c_double];ext.init_ext.restype=P
ext.extra_ext.argtypes=[P,P,P,I,I,I,P];ext.extra_ext.restype=I
ext.end_ext.argtypes=[P];ext.end_ext.restype=None
class Context(Index):
    def __init__(self,g,e,nodes,threads=16):
        self.e=np.ascontiguousarray(e,dtype='i8');self.nodes=int(nodes);self.threads=threads
        self.h=ext.init_ext(self.e.ctypes.data,len(e),int(nodes),86400000. if g=='Reddit' else 86400.)
    def more(self,r,ids):
        u=np.ascontiguousarray(r,'i8');a=np.ascontiguousarray(ids,'i4')
        assert len(u)==len(a) and u.min()>=0 and u.max()<len(self.e) and 0<=a.min() and a.max()<self.nodes
        z=np.empty((*a.shape,24),'f')
        assert ext.extra_ext(self.h,u.ctypes.data,a.ctypes.data,*a.shape,self.threads,z.ctypes.data)==len(u)
        return z
    def close(self):
        if self.h:ext.end_ext(self.h);self.h=None

EXTRA={'multi':'F','backward':'B','bi':'U','untimed':'I','freshness':'A','self_ok':'S','intervening':'J',
       'extra_plain':'OX','extra_multi':'OF','extra_bi':'OU'}
def extra_features(base,x,y):
    y=y.double()
    f,b,i,a,s,j=y.split(4,dim=2)
    cols=dict(F=f,B=b,U=(f+b)/2,I=i,A=a,S=s,J=j)
    direction=base[:,:,8:9]
    z=torch.cat([x[:,:,:48],x[:,:,-8:]]+[t for h in cols.values() for t in (h,h*direction)],2)
    return z
def extra_masks():
    z=np.zeros((25+56+56,len(EXTRA)))
    z[:25+40]=1
    for k,key in enumerate('OXFBUIASJ'):
        for j,w in enumerate(EXTRA.values()):
            if key in w:z[65+8*k:73+8*k,j]=1
    return z
def precondition(matrix,offset,mask0):
    n,w=offset.shape
    D=matrix.shape[-1]
    p=offset.softmax(1)
    center=(p[:,None,:]@matrix.view(n,w,D)).squeeze(1)
    cov=((matrix.T@(p.reshape(-1,1)*matrix)-center.T@center)/n).cpu().numpy()
    cov=(cov+cov.T)*.5+np.eye(D)*.001
    transform=np.zeros((mask0.shape[1],D,D))
    for j,a in enumerate(mask0.T):
        ix=np.ix_(a.astype(bool),a.astype(bool))
        transform[j][ix]=np.linalg.inv(np.linalg.cholesky(cov[ix])).T
    return cuda(transform)
def optimize(base,x,offset,mask0,small=False):
    mu=x.mean((0,1));sd=x.std((0,1),unbiased=False).clamp_min(.05)
    if not small:matrix=torch.cat((base[:,:,:25],((x-mu)/sd).clamp(-6,6)),2).flatten(0,1)
    if small:matrix=x.flatten(0,1).contiguous()
    T=precondition(matrix,offset,mask0)
    n,w=offset.shape
    mask=cuda(mask0)
    def loss(weights,raw=False):
        b=torch.bmm(T,cuda(weights).reshape(mask0.shape[1],-1,1)).squeeze(2).T
        v=(matrix@b).view(n,w,-1)+offset.unsqueeze(-1)
        lp=v.log_softmax(1)
        f=-lp[:,0].sum()/n+.0005*b.square().sum()
        g=lp.exp();g[:,0]-=1.
        grad=(matrix.T@g.flatten(0,1)/n+.001*b)*mask
        if raw:return b.cpu().numpy(),grad.abs().amax(0).cpu().numpy()
        d=torch.bmm(T.transpose(1,2),grad.T.unsqueeze(2))
        return f.item(),d.cpu().numpy().ravel()
    result=minimize(loss,np.zeros(mask.numel()),jac=True,method='L-BFGS-B',
           options={'ftol':1e-14,'maxiter':1300,'maxls':45,'gtol':5e-8,'maxcor':35})
    weights,grad=loss(result.x,True)
    if not result.success or max(grad)>1.e-5:raise RuntimeError((result.message,max(grad),result.nit))
    return dict(w=weights,mu=mu.cpu().numpy(),sd=sd.cpu().numpy(),iterations=result.nit,grad=grad,loss=result.fun)
SMALL_KEYS='PTFBUIASJ'
ADDED=[*EXTRA]+['capped_'+k for k in SMALL_KEYS]+['free_F','free_P']
def small_matrix(z):
    keys='HTPCOXFBUIASJ'
    return torch.cat([z[:,:,8+8*keys.index(k):16+8*keys.index(k)] for k in SMALL_KEYS],2)
def small_mask():
    return np.repeat(np.eye(len(SMALL_KEYS)),8,axis=0)
def more_scores(base,z,offset,old,models):
    a=build(base,z,offset,models[0])
    b=small_matrix(z)@models[1]['w']
    clipped=old.unsqueeze(-1)+.5*torch.tanh(2*b)
    return torch.cat((a,clipped,old.unsqueeze(-1)+b[:,:,[2,0]]),2)
def more_models(g):
    models=[]
    for k in range(5):
        with np.load(OUT/g/f'morefit_{k}.npz') as y:
            assert list(y['methods'])==ADDED
            models.append([{col:cuda(y[k0+col]) for col in ('w','sd','mu')} for k0 in ('e','s')])
    return models
