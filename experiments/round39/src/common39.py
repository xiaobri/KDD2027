from common38 import *
from round18.fit import design
import gc
from concurrent.futures import ThreadPoolExecutor
R38=R16.parent/'round38/out'
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'out'
def readj(path):
    return json.loads(path.read_text())
def writej(path,rec):
    tmp=path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(rec,indent=2,ensure_ascii=False))
    tmp.replace(path)
def base(data,h,ref):
    from round15.counts import augment
    x=augment(data,h)[1]
    offset=(corr.fixed_mixture(data,ref['fixed'])+corr.EPS).log()
    return x@x.new_tensor(list(ref['models']['full']['coef'].values()))+offset
def flexible_read(d,name):
    with np.load(d/(name+'.npz')) as f:return dict(f)
def batches(d,piece,n,methods):
    paths=[d/(p+'_'+piece+'.npy') for p in PANELS]
    out=[np.lib.format.open_memmap(path.with_suffix('.tmp.npy'),mode='w+',dtype='u1',shape=(n,5,len(methods))) for path in paths]
    return paths,out
def flush(paths,out):
    for path,x in zip(paths,out):
        x.flush()
        path.with_suffix('.tmp.npy').replace(path)
def common(g):
    return ([arr(R16/g,k) for k in ['uniform_ids','test_flow','age']],
        [np.load(counts_file(g,p),'c') for p in PANELS],
        [[arr(R17/g,f'{p}_logits_{s}') for s in range(5)] for p in PANELS],
        [arr(R18/g,p+'_rank2') for p in PANELS])
def pick(x,j,w):
    return x[:,:w] if not j else torch.cat([x[:,:1],x[:,w:]],dim=1)
