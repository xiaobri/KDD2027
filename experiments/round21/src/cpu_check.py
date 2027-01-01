"""Compare the four CUDA cases and one-step closed form against CPU graph traversal."""
import numpy as np
import json
from audit import OUT, export
from prepare import GPU, RUN, R16, NATIVE, PANELS, load, for_diffusion


def main():
    checks=[]
    for name in (*GPU,'flight'):
        e,rows,original,_=load(name)
        e,cfg=for_diffusion(name,e)
        selected=np.load(RUN/name/'idx.npy')
        sample=np.array([0,len(selected)//2,len(selected)-1])
        idx=selected[sample]
        uni=np.load(R16/name/'uniform_ids.npy','r')
        first=original.shape[1]
        ids=np.column_stack((original[idx],uni[idx,1:]))
        rows=rows[idx]
        nodes=int(max(e[:,:2].max(),ids.max()))+1
        half=(cfg.half_life_days*86400 if cfg.half_life_days else np.inf)
        out=np.empty((len(sample),ids.shape[1]+1,5))
        assert all(t.flags.c_contiguous for t in (e,rows,ids,out))
        assert e.dtype==ids.dtype==np.int32 and rows.dtype==np.int64
        NATIVE.joint(e.ctypes.data,rows.ctypes.data,ids.ctypes.data,nodes,len(rows),
                     ids.shape[1],first,cfg.steps,cfg.restart,half,cfg.aggregate=='sum',1,out.ctypes.data)
        for panel,part in zip(PANELS,(out[:,:first],out[:,first:])):
            ref=np.load(RUN/name/(panel+'_joint.npy'),'r')[sample]
            err=np.abs(ref-part[:,:,3:]).max(axis=(0,1))
            print(name,panel,'max error by feature',err,flush=True)
            checks.append(dict(graph=name,panel=panel,lists=len(sample),positions=part.shape[0]*part.shape[1],
                               margin_error=err[0],overlap_error=err[1]))
            np.testing.assert_allclose(ref,part[:,:,3:],atol=1.e-8,rtol=0.)
    export(OUT/'cpu_check.csv',checks)


if __name__=='__main__': main()
