"""Gate and ranking arms. Query features must be invariant under every permutation of the list."""
import math

import numpy as np
from scipy.optimize import minimize
import torch
from torch.nn import functional as F

from round15 import correction as corr
from round18.fit import ALL_FIELDS, design

METHODS = ('ppr','sum8','fixed','A9','A10','joint','joint_share','gap_gate',
           'stats_gate','old_gate','joint_gate','gate_residual','protected_gate',
           'full','old_control','old_gate_joint_residual','stats_gate_joint_residual')
GATE = {7:'gap',8:'stats',9:'old',10:'joint',12:'joint',14:'old',16:'stats'}
# (feature set, gate index or fixed, protect)
RESIDUAL = {5:('joint',2,False),6:('shared',2,False),11:('shared',10,False),
            13:('shared',12,True),14:('control',14,True),15:('shared',14,True),
            16:('shared',16,True)}


def predictor_inputs(data, history, side):
    x=design(data,history)
    base=x[:,:,:25]
    p,q=data.p,data.q
    joint,overlap=side.unbind(-1)
    direction=x[:,:,8]
    replaced=torch.cat((base[:,:,:13],joint[:,:,None],(joint*direction)[:,:,None],
                        base[:,:,15:]),dim=2)
    shared=torch.cat((replaced,overlap[:,:,None],(overlap*direction)[:,:,None]),dim=2)
    product=(p*q)[:,:,None]
    control=torch.cat((base,product,product*direction[:,:,None]),dim=2)
    # Aggregate *all* tied top candidates. Never use the marked position for gates.
    a,b=p.topk(2,dim=1).values.unbind(1)
    c,d=q.topk(2,dim=1).values.unbind(1)
    top=(p==a[:,None]).double()
    def at_p(z):
        return (top*z).sum(1)/top.sum(1)
    gp,gq=corr.divide(a-b,a),corr.divide(c-d,c)
    common=[gp,gq,a,c,(p-q).abs().sum(1)*.5,at_p(q)]
    gp2,gq2=gp.square(),gq.square()
    extras={
        'gap':[gp,gq,gp2,gq2,gp*gq,gp2*gq,gq2*gp,gp2*gp,gq2*gq,(gp-gq).abs()],
        'stats':common+[p.square().sum(1),q.square().sum(1),(p*q).sum(1),
                         (p>0).double().mean(1)],
        'old':common+[at_p(data.survival),at_p(data.diversity),at_p(data.protected),
                      at_p(data.protected-data.protected.sign()*data.protected.square())],
        'joint':common+[at_p(data.survival),at_p(data.diversity),at_p(joint),at_p(overlap)],
    }
    queries={k:torch.stack(v,1) for k,v in extras.items()}
    return x,{'joint':replaced,'shared':shared,'control':control},queries


def solve(start,fn):
    def obj(vector):
        w=start.new_tensor(vector,requires_grad=True)
        loss=fn(w)
        (grad,)=torch.autograd.grad(loss,w)
        return float(loss.detach()),grad.cpu().numpy()
    opt=minimize(obj,start.cpu().numpy(),method='L-BFGS-B',jac=True,
                 options={'maxiter':450,'maxcor':25,'ftol':1e-12,'gtol':1e-7,'maxls':45})
    err=float(np.abs(opt.jac).max())
    if not opt.success or not np.isfinite(opt.fun) or not np.isfinite(err) or err>1e-4:
        raise ValueError((opt.message,opt.fun,err))
    return dict(coef=opt.x.tolist(),loss=float(opt.fun),iterations=int(opt.nit),grad=err)


def protect_strength(data):
    # The right to use column zero is limited to the training objective.
    p=data.p
    return corr.divide((p[:,0]-p[:,1:].amax(1)).clamp_min(0),p[:,0])


def protect_loss(scores,strength):
    # Smooth the strongest-rival maximum to make L-BFGS stable around ties.
    rival=.01*torch.logsumexp(scores[:,1:]*100.,dim=1)
    short=(.1+rival-scores[:,0]).relu()
    return .25*(strength*short.square()).mean()


def fit_gate(data,z,fixed,protected):
    mean=z.mean(0)
    sd=z.std(0,unbiased=False).clamp_min(.05)
    zx=((z-mean)/sd).clamp(-6,6)
    intercept=math.log(max(.02,min(.98,fixed))/max(.02,min(.98,1-fixed)))
    delta=corr.rr(data.logits)-corr.rr(data.raw)
    y=(delta>0.).double()
    strength=protect_strength(data)
    def loss(w):
        logits=zx@w[:-1]+w[-1]+intercept
        weight=logits.sigmoid()
        if protected:
            logscore=(corr.mixture(data,weight[:,None])+corr.EPS).log()
            main=-logscore[:,0].mean()+protect_loss(logscore,strength)
        else:
            prob=(1.-weight)*data.p[:,0]+weight*data.q[:,0]
            main=-(torch.where(data.empty[:,0],data.q[:,0],prob)+corr.EPS).log().mean()
        aux=F.binary_cross_entropy_with_logits(logits,y,weight=delta.abs())
        return main+.5*aux+.0025*w.dot(w)
    opt=solve(z.new_zeros(11),loss)
    return dict(**opt,mu=mean.tolist(),sd=sd.tolist(),intercept=intercept)


def gate_weight(z,model):
    mu,sd,w=[z.new_tensor(model[k]) for k in ('mu','sd','coef')]
    return (((z-mu)/sd).clamp(-6,6)@w[:-1]+w[-1]+model['intercept']).sigmoid()


def residual_fit(x,offset,strength):
    flat=x.flatten(0,1).contiguous()
    def loss(w):
        z=offset+(flat@w).reshape(offset.shape)
        nll=-z.log_softmax(1)[:,0].mean()+.5*corr.RIDGE*w.dot(w)
        return nll if strength is None else nll+protect_loss(z,strength)
    return solve(x.new_zeros(x.shape[-1]),loss)


def fit(data,history,side,fixed):
    _,features,queries=predictor_inputs(data,history,side)
    mixes={2:corr.fixed_mixture(data,fixed)}
    gates,residuals={},{}
    for j,key in GATE.items():
        gate=fit_gate(data,queries[key],fixed,j>=12)
        gates[str(j)]=gate
        w=gate_weight(queries[key],gate)
        mixes[j]=corr.mixture(data,w[:,None])
    strength=protect_strength(data)
    for j,(key,k,protect) in RESIDUAL.items():
        offset=(mixes[k]+corr.EPS).log()
        residuals[str(j)]=residual_fit(features[key],offset,strength if protect else None)
    return dict(fixed=fixed,gates=gates,residuals=residuals)


def score(data,history,side,fit,ref):
    x,features,queries=predictor_inputs(data,history,side)
    fixed=corr.fixed_mixture(data,fit['fixed'])
    scores={0:data.raw,1:data.logits,2:fixed}
    for i,method in enumerate(('matched','full'),3):
        vals=ref['models'][method]['coef']
        w=x.new_tensor([vals.get(k,0.) for k in ALL_FIELDS])
        scores[i]=(fixed+corr.EPS).log()+x@w
    mixes={2:fixed}
    weights={}
    for j,key in GATE.items():
        weights[j]=gate_weight(queries[key],fit['gates'][str(j)])
        mixes[j]=corr.mixture(data,weights[j][:,None])
        scores[j]=mixes[j]
    for j,(key,k,protected) in RESIDUAL.items():
        w=x.new_tensor(fit['residuals'][str(j)]['coef'])
        scores[j]=(mixes[k]+corr.EPS).log()+features[key]@w
    return torch.stack([scores[i] for i in range(len(METHODS))],-1),weights


def ranks(scores):
    pos,neg=scores[:,:1],scores[:,1:]
    return (2+2*(neg>pos).sum(1)+(neg==pos).sum(1)).byte()
