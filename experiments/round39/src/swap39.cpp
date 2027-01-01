#include "null38.cpp"
#include <random>
#include <memory>
// At each completion time, shuffle (source anchor, start time) as a pair.
// This preserves both directed degree sequences at every observable prefix.
struct Swaps:Margins{
    static constexpr int K=3;
    std::unique_ptr<Map> fake[K];
    vector<int> pre[K];
    Swaps(const I *e,int n,int nodes,double unit,I *stat):Margins(e,n,nodes,unit){
        #pragma omp parallel for num_threads(3)
        for(int k=0;k<K;k++){
            std::mt19937 generator(39101+k);
            fake[k]=std::make_unique<Map>(trans.id.size());
            Map &map=*fake[k];pre[k]=prior;
            vector<int> rows,tmp;
            for(int i=0;i<n;){
                int b=i+1;while(b<n && t(i)==t(b))++b;
                rows.clear();tmp.clear();bool movable=false;
                for(int j=i;j<b;j++)if(prior[j]>=0){
                    if(!tmp.empty() && v(tmp.front())!=anchor[j])movable=true;
                    tmp.push_back(prior[j]);rows.push_back(j);
                }
                std::shuffle(tmp.begin(),tmp.end(),generator);
                for(size_t j=0;j<rows.size();++j){
                    int r=rows[j],p=tmp[j];
                    stat[4*k]++;stat[4*k+1]+=movable;
                    stat[4*k+2]+=v(p)!=anchor[r];
                    stat[4*k+3]+=(v(p)!=anchor[r] || t(p)!=t(prior[r]));
                    pre[k][r]=p;
                    map.cell(v(p),v(r),true).n++;
                }
                i=b;
            }
            map.allocate();
            for(int i=0;i<n;++i)if(pre[k][i]>=0)map.add(v(pre[k][i]),v(i),i);
        }
    }
    void compute(int r,const int *ids,int width,float *z){
        int a=anchor[r];I ts=t(r);
        double from=0,to=0;
        if(a>=0 && mass[r]){
            from=double(num(out,src[a],ts))/mass[r];
            to=double(num(in,dst[a],ts))/mass[r];
        }
        for(int k=0;k<width;k++,z+=20){
            int w=ids[k];
            std::fill(z,z+20,0.f);
            auto h=lookup(edges.id,edges.cell(s(r),w),ts);
            if(h.n){
                z[0]=std::log1p(h.n);z[1]=1.;z[2]=age(r,h.last);
                if(h.old>=0)z[3]=age(h.last,h.old);
            }
            if(a<0 || !mass[r])continue;
            double fw=-1,bw=-1;
            for(int j=0;j<=K;j++){
                Map &m=j?*fake[j-1]:trans;
                float *x=z+4+4*j;
                auto f=lookup(m.id,m.cell(a,w),ts,false);
                auto b=lookup(m.id,m.cell(w,a),ts,false);
                if(f.n){
                    if(fw<0)fw=std::log1p(from*num(in,dst[w],ts));
                    x[0]=std::max(0.,float(std::log1p(f.n))-fw);
                    x[2]=1.f/(1.f+age(r,f.last));
                    int p=(j?pre[j-1]:prior)[f.last];
                    x[3]=std::exp(-std::abs(age(r,prior[r])-age(f.last,p)));
                }
                if(b.n){
                    if(bw<0)bw=std::log1p(to*num(out,src[w],ts));
                    x[1]=std::max(0.,float(std::log1p(b.n))-bw);
                }
            }
        }
    }
};
extern "C" Swaps* init_swap(const I* x,int n,int nodes,double u,I* stats){return new Swaps(x,n,nodes,u,stats);}
extern "C" void end_swap(Swaps* h){delete h;}
extern "C" int get_swap(Swaps* h,const I* r,const int* v,int n,int w,int nt,float* z){
    #pragma omp parallel for schedule(dynamic,32) num_threads(nt)
    for(int i=0;i<n;++i)h->compute(r[i],v+i*w,w,z+20LL*i*w);
    return n;
}
