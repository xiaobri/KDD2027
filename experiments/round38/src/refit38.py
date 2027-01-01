from opt38 import *
@torch.inference_mode()
def train(g):
    d=OUT/g
    root=R17/g
    v=cuda(np.load(d/'cal.npz')['raw'])
    h=cuda(arr(root,'cal_counts'));a=cuda(arr(root,'cal_age'));f=cuda(arr(root,'cal_flow'))
    for s in range(5):
        path=d/f'opt_{s}.npz'
        if path.exists():continue
        start=time.time()
        ref=read_fit(g,s)
        z=cuda(arr(root,f'cal_logits_{s}'))
        assert corr.select_weight(corr.panel(f,z,a),False)==ref['fixed']
        base,x,off=features(f,z,a,h,v,ref)
        model=optimize(base,x,off)
        assert np.isfinite(model['w']).all()
        save(path,**model,methods=list(MODELS),fixed=ref['fixed'],device=int(os.environ['CUDA_VISIBLE_DEVICES']))
        print(g,s,'iterations',model['iterations'],'gradient',model['grad'].max(),'sec',round(time.time()-start,2),flush=True)
        del base,x,off
if __name__=='__main__':
    setup()
    for g in sys.argv[1:]:train(g)
