from common38 import *
from history38 import Index
from round15.experiment import arrays
def run(g):
    dest=OUT/g;dest.mkdir(exist_ok=True)
    output=dest/'cal.npz'
    if output.exists():return
    t=time.time()
    e,r,o,m=load(g)
    root=R17/g
    row=arr(root,'cal_rows');ids=arr(root,'cal_ids')
    fit=read_fit(g,0)
    sp=fit['split']
    assert digest(row)==sp['cal_rows_sha256'] and digest(ids)==sp['cal_ids_sha256']
    assert row.min()>=sp['fit_end'] and row.max()<sp['train_end'] and e[row,2].max()<e[r,2].min()
    assert digest(e[:sp['train_end']])==sp['stream_sha256']
    for i in range(5):
        a=read_fit(g,i)
        assert a['cal_sha256']==[digest(x) for x in arrays(root,'cal',i)]
        assert a['checkpoint_sha256']==hashlib.sha256((root/f'single_sum8_{i}.pt').read_bytes()).hexdigest()
    assert fit['history_sha256']==digest(arr(root,'cal_counts'))
    n=int(max(ids.max(),e[:sp['train_end'],:2].max()))+1
    index=Index(g,e[:sp['train_end']],n)
    raw=index.query(row,ids)
    index.close()
    assert np.isfinite(raw).all() and (raw>=0).all()
    save(output,raw=raw,rows=row,stamp=e[row,2])
    print('ready',g,len(row),np.mean(raw[:,0,12]>0),round(time.time()-t,2),flush=True)
if __name__=='__main__':
    for g in sys.argv[1:]:run(g)
