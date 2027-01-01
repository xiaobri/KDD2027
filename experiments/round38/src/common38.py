from pathlib import Path
import json,os,sys,time,hashlib
import numpy as np
import torch
from round16.protocol import load,PUBLISHED,digest,OUT as R16
from round16.ppr import label
from round17.predict import counts_file
from round17.rank import select
from round18.fit import read_fit
from round16.effects import blocks
from round15 import correction as corr
ROOT=Path(__file__).resolve().parents[1]
R17=R16.parent/'round17'
R18=R16.parent/'round18'
R21=R16.parent/'round21'
OUT=ROOT/'out'
PANELS=('original','uniform')
def arr(base,name):return np.load(base/(name+'.npy'),'c')
def save(path,**kw):
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**kw);tmp.replace(path)
def cuda(a):return torch.as_tensor(a,device='cuda')
def rank(z):
    return (2+2*(z>z[:,:1]).sum(1)+ (z==z[:,:1]).sum(1)-1).byte()
def setup():
    assert torch.cuda.device_count()==1 and os.getenv('CUDA_VISIBLE_DEVICES') in ('0','2','6')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(1)
    print(os.environ['CUDA_VISIBLE_DEVICES'],torch.cuda.get_device_name(),flush=True)
