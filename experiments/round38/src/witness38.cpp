#include "prefix38.cpp"
struct Extended:State {
    vector<int> different, ordered;
    Extended(const I *x,int n,int nodes,double u):State(x,n,nodes,u),different(n,-1), ordered(trans.id) {
        // Equal timestamps break ties by source hash. Same-source duplicates
        // have the same predecessor, hence the same time kernel.
        #pragma omp parallel for schedule(static) num_threads(12)
        for(long k=0;k<(long)trans.tab.size();++k){
            Range a=trans.tab[k].v;
            if(a.n<=1)continue;
            int *id=ordered.data()+a.start;
            for(int j=0;j<a.n;){
                int b=j+1;
                while(b<a.n && t(id[b])==t(id[j]))++b;
                if(b-j>1)std::sort(id+j,id+b,[this](int i,int z){return hashkey(s(i))>hashkey(s(z));});
                j=b;
            }
            for(int j=1;j<a.n;++j){
                int b=a.start+j;
                different[b]=s(id[j])==s(id[j-1])?different[b-1]:b-1;
            }
        }
    }
    float kernel(int i,int r,int h,float &fresh){
        if(i<0)return fresh=0;
        fresh=1.f/(1.f+age(r,i));
        double lag=double(t(r)-t(h))/double(t(i)-t(prior[i]));
        return fresh/(1.+std::abs(std::log(lag)));
    }
    void context(int r,int w,float *z){
        std::fill(z,z+24,0.f);
        int h=r;
        for(int l=0;l<4;++l){
            h=prior[h];if(h<0)break;
            int a=v(h);
            for(int rev=0;rev<2;++rev){
                auto slot=rev?trans.cell(w,a):trans.cell(a,w);
                if(!slot.n)continue;
                int len=cut(ordered.data()+slot.start,slot.n,t(r));
                if(!len)continue;
                int last=slot.start+len-1;
                float fresh=0;
                if(!rev)z[16+l]=kernel(ordered[last],r,h,fresh);
                if(s(ordered[last])==s(r))last=different[last];
                if(last<0)continue;
                int i=ordered[last];
                z[rev*4+l]=kernel(i,r,h,fresh);
                if(!rev){
                    z[8+l]=1;z[12+l]=fresh;
                    z[20+l]=t(i)>t(h);
                }
            }
        }
    }
};
extern "C" Extended *init_ext(const I *ev,int n,int nodes,double divisor){return new Extended(ev,n,nodes,divisor);}
extern "C" void end_ext(Extended* h){delete h;}
extern "C" int extra_ext(Extended *h,const I *row,const int *ids,int n,int width,int threads,float *z){
    #pragma omp parallel for schedule(dynamic,32) num_threads(threads)
    for(int i=0;i<n;++i)for(int j=0;j<width;++j)
        h->context(row[i],ids[i*width+j],z+24LL*(i*width+j));
    return n;
}
