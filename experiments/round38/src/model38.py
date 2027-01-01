from common38 import *
from round18.fit import design
from scipy.optimize import minimize
# H, T, P, C, O, U, R, X. Each new column is also interacted with direction.
BLOCKS={'H':8,'T':4,'P':4,'C':4,'O':4,'U':4,'R':4,'X':4}
MODELS={'history':'H','matched':'HTP','clock':'HCP','ordered':'HTO','directed':'HCO',
        'symmetric':'HCU','reverse':'HCR','no_history':'CO','clock_only':'HC','order_only':'HO',
        'rich_plain':'HTCPX','rich_order':'HTCPO','rich_sym':'HTCPU','additive':'HCO',
        'marginal':'TP','count_time':'HT'}
METHODS=['ppr','sum8','fixed','A9','A10']+list(MODELS)
def masks():
    mask=np.zeros((25+2*sum(BLOCKS.values()),len(MODELS)))
    mask[:25]=1
    i=25
    for k,size in BLOCKS.items():
        for col,(name,keys) in enumerate(MODELS.items()):
            if k in keys:mask[i:i+size*(1 if name=='additive' else 2),col]=1
        i+=2*size
    return mask
def features(f,z,a,h,v,ref):
    data=corr.panel(f,z,a)
    base=design(data,h)
    delta=base[:,:,8:9]
    p,q=data.p,data.q
    v=v.double()
    d,ad,gd,match,c,hit,age,period,cs,ct,rs,rt,ab,fa,la,ba,fb,lb=v.unbind(-1)
    xt={
        'H':v[:,:,:8],
        'T':torch.stack((c*c,hit/(1+age),hit*(-age).exp(),(period>0)*torch.exp(-(age-period).abs())),2),
        'P':torch.stack((base[:,:,25],base[:,:,26],p*q,torch.sqrt(p*q)),2),
        'C':v[:,:,8:12],
        'O':torch.stack((ab,ba,fa,la),2),
        'U':torch.stack((torch.maximum(ab,ba),torch.minimum(ab,ba),torch.maximum(fa,fb),torch.maximum(la,lb)),2),
        'R':torch.stack((ab,ba,fb,lb),2),
        'X':torch.stack((p*p,q*q,torch.log1p(ad),c*d),2)}
    xx=torch.cat([x for k in BLOCKS for x in (xt[k],xt[k]*delta)],dim=2)
    offset=(corr.fixed_mixture(data,ref['fixed'])+corr.EPS).log()
    return base,xx,offset
def fit(base,x,offset):
    mu=x.mean((0,1));sd=x.std((0,1),unbiased=False).clamp_min(.05)
    matrix=torch.cat((base[:,:,:25],((x-mu)/sd).clamp(-6,6)),2).flatten(0,1)
    return solve(matrix,offset,mu,sd)
def solve(matrix,offset,mu,sd):
    n,w=offset.shape
    mask=cuda(masks())
    # The objective is a sum over independent columns, with no shared weights.
    def loss(weights):
        b=cuda(weights).view_as(mask)*mask
        v=(matrix@b).view(n,w,-1)+offset.unsqueeze(-1)
        lp=v.log_softmax(1)
        f=-lp[:,0].sum()/n+.0005*b.square().sum()
        g=lp.exp();g[:,0]-=1.
        grad=(matrix.T@g.flatten(0,1)/n+.001*b)*mask
        return f.item(),grad.cpu().numpy().ravel()
    result=minimize(loss,np.zeros(mask.numel()),jac=True,method='L-BFGS-B',
           options={'ftol':1e-13,'maxiter':650,'maxls':45,'gtol':3e-7,'maxcor':30})
    grad=np.max(abs(result.jac.reshape(mask.shape)),0)
    if not result.success or max(grad)>1.e-5:raise RuntimeError((result.message,max(grad),result.nit))
    return dict(w=result.x.reshape(mask.shape)*masks(),mu=mu.cpu().numpy(),sd=sd.cpu().numpy(),
                iterations=result.nit,grad=grad,loss=result.fun)
def build(base,x,offset,model):
    xn=((x-model['mu'])/model['sd']).clamp(-6,6)
    a=torch.cat([base[:,:,:25],xn],2)
    return a@model['w']+offset.unsqueeze(-1)
def reference(base,offset,ref):
    beta=base.new_tensor(list(ref['models']['full']['coef'].values()))
    return base[:,:,:25]@beta+offset
