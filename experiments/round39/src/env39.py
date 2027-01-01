from common38 import *
from round17 import panels,flow
from round17.train import metadata,restore
from round15.extra_inputs import count_fields
from round15.small_fit import clock,predict
from round13.model import pack
from round7.data import folder
from round16.protocol import SMALL
import ctypes as ct
import gc
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'out'
def sampler(e,r,o):
    e=np.ascontiguousarray(e,dtype='i8')
    r=np.ascontiguousarray(r,dtype='i8')
    o=np.ascontiguousarray(o,dtype='i4')
    a=np.empty_like(o)
    st=np.empty((len(r),4))
    lib=ct.CDLL(str(ROOT/'src/libsample39.so'))
    P,I=ct.c_void_p,ct.c_int
    lib.sample39.argtypes=[P,I,I,P,I,P,P,P]
    lib.sample39.restype=I
    assert o.shape==(len(r),101) and np.all(o[:,0]==e[r,1])
    code=lib.sample39(e.ctypes.data,len(e),int(e[:,:2].max())+1,r.ctypes.data,len(r),o.ctypes.data,a.ctypes.data,st.ctypes.data)
    assert code==len(r),code
    assert (np.diff(np.sort(a,1))>0).all() and np.array_equal(o[:,21:],a[:,21:])
    return a,st
@torch.inference_mode()
def run(g):
    d=OUT/g;d.mkdir(exist_ok=True)
    if (d/'env.npz').exists():return
    start=time.time();root=R17/g
    fit=read_fit(g,0);sp=fit['split']
    ev=panels.training_stream(g)
    row=arr(root,'cal_rows');ids=arr(root,'cal_ids')
    assert digest(ev)==sp['stream_sha256'] and digest(ids)==sp['cal_ids_sha256'] and digest(row)==sp['cal_rows_sha256']
    assert row.min()>=sp['fit_end'] and row.max()<sp['train_end'] and sp['train_end']==len(ev)
    a,st=sampler(ev,row,ids)
    print(g,'sampled',st.mean(0),round(time.time()-start,2),flush=True)
    w=(np.ones(len(ev),np.float32) if g in SMALL else np.load(folder(g)/'weights.npy',mmap_mode='r')[:len(ev)])
    assert digest(w)==sp['weights_sha256']
    features=clock(ev,True)[0] if g=='Reddit' else ev
    x,raw=panels.replay(features,w,sp['fit_end'],row,a)
    print(g,'feature replay',round(time.time()-start,2),flush=True)
    h=count_fields(x,raw)
    z=[]
    assert np.array_equal(x[:,0],arr(root,'cal_x')[:,0]) and np.array_equal(raw[:,0],arr(root,'cal_paths')[:,0])
    xx=cuda(x);ppa=torch.cat([pack(t) for t in cuda(raw).split(4096)])
    for s in range(5):
        fit=read_fit(g,s)
        assert fit['checkpoint_sha256']==hashlib.sha256((root/f'single_sum8_{s}.pt').read_bytes()).hexdigest()
        net,mu,sigma=restore(metadata(g,s,sp))
        log=predict(net,xx,ppa,mu,sigma)
        z.append(log[:,:21].copy())
        np.testing.assert_allclose(log[:,21:],arr(root,f'cal_logits_{s}')[:,21:],atol=2e-5,rtol=1e-6)
        np.testing.assert_allclose(log[:,0],arr(root,f'cal_logits_{s}')[:,0],atol=2e-5,rtol=1e-6)
    del net,xx,ppa,x,raw
    torch.cuda.empty_cache()
    print(g,'SUM8 done',round(time.time()-start,2),flush=True)
    f,b=flow.compute(g,ev,row,a,16)
    for k,mat in [('flow',f),('age',b),('counts',h)]:
        old=arr(root,'cal_'+k)
        np.testing.assert_allclose(mat[:,0],old[:,0],rtol=1e-10,atol=1e-11)
        np.testing.assert_allclose(mat[:,21:],old[:,21:],rtol=1e-10,atol=1e-11)
    save(d/'env.npz',ids=a[:,:21],scores=np.stack(z,1),flow=f[:,:21],age=b[:,:21],counts=h[:,:21],stats=st,rows=row,
         device=int(os.environ['CUDA_VISIBLE_DEVICES']),seconds=time.time()-start)
    print(g,'complete',round(time.time()-start,2),flush=True)
if __name__=='__main__':
    setup()
    torch.backends.cuda.matmul.allow_tf32=True  # Match round10.run.init_device for frozen SUM8.
    for g in sys.argv[1:]:run(g);gc.collect();torch.cuda.empty_cache()
