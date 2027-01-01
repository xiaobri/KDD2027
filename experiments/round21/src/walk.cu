// Keep Round 16's strict-time kernels. Intercept only the final pull, so
// candidate contributions can be matched by actual predecessor IDs on CPU.
#ifdef LONG_WALK
#include "round16/long.cu"
__global__ void deliver(int n, int width, int first, const int* groups, const int* ids,
                        const int* rows, const Edge* edges, const double* varying,
                        const double* p, const int* slots, int* who, double* mass) {
    int k=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(k>=n) return;
    int q=groups[k/width]-first,v=ids[k];
    for (int j=rows[v]+threadIdx.x%32; j<rows[v+1]; j+=32) {
        Edge e=edges[j];
        int i=slots[k]+j-rows[v];
        who[i]=e.neighbor;
        mass[i]=weight(e,q,varying)*p[size_t(e.neighbor)*B+q];
    }
}
extern "C" int collect(int nodes,int pairs,int events,int chunks,int offset,int queries,
                       int width,int steps,double alpha,const int* ptr,const int* active,
                       const double* weights,const int2* neighbors,const int* rows,
                       const int2* segments,const int* starts,const int* sources,
                       const int* bounds,const int* groups,const int* ids,
                       const int* slots,int* who,double* mass) {
    try {
        int lists=bounds[queries], cells=slots[lists*width];
        size_t free_bytes,total;
        check(cudaMemGetInfo(&free_bytes,&total));
        size_t bytes=12ull*cells+size_t(pairs)*(B*8+68)+size_t(events)*12
            +size_t(nodes)*(B*16+8)+size_t(chunks)*(B*8+8)+size_t(lists)*width*8;
        if(bytes>22ull*1024*1024*1024 || bytes+4ull*1024*1024*1024>free_bytes)
            throw std::runtime_error("Walk memory cap");
        Buffer<int> off(pairs+1,ptr),act(events,active),row(nodes+1,rows),begins(nodes+1,starts);
        Buffer<int> src(queries+B), cand(lists*width,ids),group(lists,groups);
        check(cudaMemcpy(src.ptr,sources,sizeof(int)*queries,cudaMemcpyHostToDevice));
        check(cudaMemset(src.ptr+queries,0xff,B*sizeof(int)));
        Buffer<int2> adj(2*pairs,neighbors),seg(chunks,segments);
        Buffer<double> w(events,weights),varying(size_t(pairs)*B),parts(size_t(chunks)*B);
        Buffer<double> scale(size_t(nodes)*B),p(size_t(nodes)*B),values(cells);
        Buffer<int> positions(lists*width+1,slots), keys(cells);
        Buffer<Edge> summary(pairs),edges(2*pairs);
        int blocks=(pairs+255)/256;
        prefix<<<blocks,256>>>(pairs,off.ptr,w.ptr);
        for(int b=0;b<queries;b+=B) {
            int end=std::min(queries,b+B);
            history<<<blocks,256>>>(pairs,offset+b,off.ptr,act.ptr,w.ptr,summary.ptr,varying.ptr);
            orient<<<2*blocks,256>>>(2*pairs,adj.ptr,summary.ptr,edges.ptr);
            gather<true><<<chunks,B>>>(seg.ptr,edges.ptr,varying.ptr,nullptr,parts.ptr);
            merge<true><<<nodes,B>>>(begins.ptr,src.ptr+b,alpha,parts.ptr,scale.ptr,p.ptr);
            first_hop<<<B,256>>>(end-b,src.ptr+b,row.ptr,edges.ptr,varying.ptr,alpha,scale.ptr,p.ptr);
            for(int step=2;step<steps;++step){
                gather<false><<<chunks,B>>>(seg.ptr,edges.ptr,varying.ptr,p.ptr,parts.ptr);
                merge<false><<<nodes,B>>>(begins.ptr,src.ptr+b,alpha,parts.ptr,scale.ptr,p.ptr);
            }
            int n=(bounds[end]-bounds[b])*width, k=bounds[b]*width;
            deliver<<<(n+3)/4,128>>>(n,width,b,group.ptr+bounds[b],cand.ptr+k,row.ptr,edges.ptr,
                varying.ptr,p.ptr,positions.ptr+k,keys.ptr,values.ptr);
            check(cudaGetLastError());
        }
        check(cudaMemcpy(who,keys.ptr,cells*sizeof(int),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(mass,values.ptr,cells*sizeof(double),cudaMemcpyDeviceToHost));
        return 0;
    } catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
#else
#include "round16/medium.cu"
__global__ void deliver(Data g,int n,int width,int first,const int* groups,const int* ids,
                        const double* p,const int* slots,int* who,double* mass) {
    int k=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(k>=n) return;
    int q=groups[k/width]-first, v=ids[k];
    int a=g.vertex[v].id, b=g.vertex[v+1].id;
    for(int j=a+threadIdx.x%32;j<b;j+=32) {
        Record e=g.edge[j];
        int i=slots[k]+j-a;
        who[i]=e.id;
        mass[i]=p[q*g.nodes+e.id]*g.get(e,g.times[q]);
    }
}
extern "C" int degrees(History* h,int* d){
    std::vector<Record> v(h->data.nodes+1);
    if(cudaMemcpy(v.data(),h->data.vertex,v.size()*sizeof(Record),cudaMemcpyDeviceToHost)!=cudaSuccess)
        return 1;
    for(int i=0;i<h->data.nodes;++i) d[i]=v[i+1].id-v[i].id;
    return 0;
}
extern "C" int collect(History* h,int groups,int width,int steps,int bipartite,const int* sources,
                       const int* times,const int* bounds,const int* mapping,const int* ids,
                       const int* slots,int* who,double* mass) {
    try {
        Data g=h->data;
        int n=bounds[groups], cells=slots[n*width];
        Device<int> src(groups,sources),ts(groups,times),idx(n,mapping),cand(n*width,ids);
        Device<int> pos(n*width+1,slots),keys(cells);
        Device<double> vals(cells);
        for(int base=0;base<groups;base+=batch){
            int b=std::min(groups-base,batch);
            g.sources=src.data+base; g.times=ts.data+base;
            int first=bounds[base], count=width*(bounds[base+b]-first);
            const int *lists=idx.data+first,*targets=cand.data+size_t(width)*first;
            size_t entries=size_t(g.nodes)*b;
            double *p=h->a.data,*next=h->b.data;
            check(cudaMemset(p,0,entries*sizeof(double)));
            check(cudaMemset(h->needed.data,0,entries));
            seed<<<b,1>>>(g,p);
            measure<false><<<(count+3)/4,128>>>(g,count,width,base,lists,targets,h->needed.data,p,nullptr);
            for(int k=1;k<steps-1;++k){
                check(cudaMemset(next,0,entries*sizeof(double)));
                propagate<false><<<dim3((g.count+127)/128,b),128>>>(g,p,next,nullptr);
                if(!bipartite || k%2==0) restart<<<b,1>>>(g,next);
                std::swap(p,next);
            }
            normalize<<<dim3((g.nodes+255)/256,b),256>>>(g,p);
            check(cudaMemset(next,0,entries*sizeof(double)));
            propagate<true><<<dim3((g.count+127)/128,b),128>>>(g,p,next,h->needed.data);
            restart<<<b,1>>>(g,next);
            normalize<<<dim3((g.nodes+255)/256,b),256>>>(g,next);
            deliver<<<(count+3)/4,128>>>(g,count,width,base,lists,targets,next,pos.data+first*width,
                                         keys.data,vals.data);
            check(cudaGetLastError());
        }
        check(cudaMemcpy(who,keys.data,cells*sizeof(int),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(mass,vals.data,cells*sizeof(double),cudaMemcpyDeviceToHost));
        return 0;
    } catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
#endif
