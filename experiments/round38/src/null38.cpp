#include "prefix38.cpp"
struct Margins:State {
    vector<Range> src,dst;
    vector<int> out,in,mass;
    Margins(const I *e,int n,int nodes,double u):State(e,n,nodes,u),src(nodes),dst(nodes),out(n),in(n),mass(n){
        int count=0;
        for(int i=0;i<n;i++){
            mass[i]=(i && t(i)==t(i-1))?mass[i-1]:count;
            if(prior[i]<0)continue;
            ++count;++src[anchor[i]].n;++dst[v(i)].n;
        }
        int l=0,r=0;
        for(int i=0;i<nodes;i++){
            src[i].start=l;dst[i].start=r;
            l+=src[i].n;r+=dst[i].n;src[i].n=dst[i].n=0;
        }
        for(int i=0;i<n;i++)if(prior[i]>=0){
            auto &a=src[anchor[i]], &b=dst[v(i)];
            out[a.start+a.n++]=i;in[b.start+b.n++]=i;
        }
    }
    int num(const vector<int>& id,Range a,I ts){
        if(!a.n)return 0;
        return cut(id.data()+a.start,a.n,ts);
    }
    void both(int r,const int *ids,int width,float *z){
        int a=anchor[r];I ts=t(r);
        double from=0,to=0;
        if(a>=0 && mass[r]){
            from=double(num(out,src[a],ts))/mass[r];
            to=double(num(in,dst[a],ts))/mass[r];
        }
        for(int k=0;k<width;k++,z+=20){
            int w=ids[k];
            feature(r,w,z);z[18]=z[19]=0;
            if(z[12]>0)z[18]=std::max(0.,z[12]-std::log1p(from*num(in,dst[w],ts)));
            if(z[15]>0)z[19]=std::max(0.,z[15]-std::log1p(to*num(out,src[w],ts)));
        }
    }
};
extern "C" Margins *init_null(const I *ev,int n,int nodes,double divisor){return new Margins(ev,n,nodes,divisor);}
extern "C" void end_null(Margins* h){delete h;}
extern "C" int feat_null(Margins *h,const I *row,const int *ids,int n,int width,int threads,float* z){
    #pragma omp parallel for schedule(dynamic,32) num_threads(threads)
    for(int j=0;j<n;j++)h->both(row[j],ids+j*width,width,z+20LL*j*width);
    return n;
}
