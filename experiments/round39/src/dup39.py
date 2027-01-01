from common39 import *
def run(g):
    e,r,o,m=load(g)
    x=[];y=[]
    for i in range(0,len(o),32768):
        v=o[i:i+32768]
        x.append(np.any(np.diff(np.sort(v,axis=1),axis=1)==0,1))
        y.append(np.any(v[:,1:]==v[:,:1],axis=1))
    x=np.concatenate(x);y=np.concatenate(y)
    print(g,x.sum(),y.sum(),len(x),flush=True)
    save(OUT/g/'duplicates.npz',dup=x,positive=y)
if __name__=='__main__':
    for g in sys.argv[1:]:run(g)
