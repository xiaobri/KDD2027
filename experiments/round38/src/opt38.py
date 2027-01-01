"""Equivalent change of variables using the Hessian at the fixed offset."""
from model38 import *
def precondition(matrix,offset):
    n,w=offset.shape
    D=matrix.shape[-1]
    p=offset.softmax(1)
    center=(p[:,None,:]@matrix.view(n,w,D)).squeeze(1)
    cov=((matrix.T@(p.reshape(-1,1)*matrix)-center.T@center)/n).cpu().numpy()
    cov=(cov+cov.T)*.5+np.eye(D)*.001
    transform=np.zeros((len(MODELS),D,D))
    for j,a in enumerate(masks().T):
        ix=np.ix_(a.astype(bool),a.astype(bool))
        transform[j][ix]=np.linalg.inv(np.linalg.cholesky(cov[ix])).T
    return cuda(transform)
def optimize(base,x,offset):
    mu=x.mean((0,1));sd=x.std((0,1),unbiased=False).clamp_min(.05)
    matrix=torch.cat((base[:,:,:25],((x-mu)/sd).clamp(-6,6)),2).flatten(0,1)
    T=precondition(matrix,offset)
    n,w=offset.shape
    mask=cuda(masks())
    def loss(weights,raw=False):
        b=torch.bmm(T,cuda(weights).reshape(len(MODELS),-1,1)).squeeze(2).T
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
