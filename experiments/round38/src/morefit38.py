from extra38 import *
@torch.inference_mode()
def train(g):
    d=OUT/g
    root=R17/g
    e,_,_,_=load(g)
    fit=read_fit(g,0)
    rows=arr(root,'cal_rows');ids=arr(root,'cal_ids')
    e=e[:fit['split']['train_end']]
    ix=Context(g,e,max(ids.max(),e[:,:2].max())+1)
    raw=ix.query(rows,ids)
    assert np.array_equal(raw,np.load(d/'cal.npz')['raw'])
    v=cuda(raw);q=cuda(ix.more(rows,ids))
    ix.close()
    h=cuda(arr(root,'cal_counts'));a=cuda(arr(root,'cal_age'));f=cuda(arr(root,'cal_flow'))
    for s in range(5):
        path=d/f'morefit_{s}.npz'
        if path.exists():continue
        start=time.time()
        ref=read_fit(g,s)
        base,x,off=features(f,cuda(arr(root,f'cal_logits_{s}')),a,h,v,ref)
        z=extra_features(base,x,q)
        old=reference(base,off,ref)
        model=optimize(base,z,off,extra_masks())
        small=optimize(base,small_matrix(z),old,small_mask(),True)
        save(path,**{'e'+k:v for k,v in model.items()},**{'s'+k:v for k,v in small.items()},methods=ADDED,
             device=int(os.environ['CUDA_VISIBLE_DEVICES']))
        print(g,s,model['iterations'],small['iterations'],model['grad'].max(),small['grad'].max(),round(time.time()-start,2),flush=True)
        del z,x,off,base
if __name__=='__main__':
    setup()
    for g in sys.argv[1:]:train(g)
