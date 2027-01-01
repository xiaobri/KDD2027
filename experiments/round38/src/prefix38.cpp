// Sorted occurrence lists. Future entries are never included in a returned prefix.
#include <algorithm>
#include <cstdint>
#include <cmath>
#include <vector>
#include <cstdlib>
using std::vector;
using I=int64_t;
using U=uint64_t;
static U hashkey(U v){
    v+=0x9e3779b97f4a7c15ULL;
    v=(v^(v>>30))*0xbf58476d1ce4e5b9ULL;
    v=(v^(v>>27))*0x94d049bb133111ebULL;
    return v^(v>>31);
}
struct Range{int start=0,n=0;};
struct Slot{U key=0;Range v;};
struct Map {
    vector<Slot> tab;
    vector<int> id;
    size_t mask;
    Map(int n) {
        size_t m=16;
        while(m<(size_t)n*1.65)m*=2;
        mask=m-1;tab.resize(m);
    }
    Range& cell(int u,int v,bool create=false){
        const U code=(U(u+1)<<32)|unsigned(v);
        size_t k=hashkey(code)&mask;
        while(tab[k].key && tab[k].key!=code)k=(k+1)&mask;
        if(create)tab[k].key=code;
        return tab[k].v;
    }
    void allocate(){
        int offset=0;
        for(auto &s:tab)if(s.key){s.v.start=offset;offset+=s.v.n;s.v.n=0;}
        id.resize(offset);
    }
    void add(int u,int v,int i){
        auto &a=cell(u,v);id[a.start+a.n++]=i;
    }
};
struct Result{int n=0,last=-1,old=-1;};
struct State {
    const I* e;
    int n;
    double unit;
    Map edges,trans;
    vector<Range> target;
    vector<int> incoming,prior,post_s,post_d,anchor,src_before;
    I t(int i)const{return e[3LL*i+2];}
    int s(int i)const{return int(e[3LL*i]);}
    int v(int i)const{return int(e[3LL*i+1]);}
    State(const I* x,int n_,int nodes,double unit_):e(x),n(n_),unit(unit_),edges(n),trans(n),target(nodes),
       incoming(n),prior(n,-1),post_s(n),post_d(n),anchor(n,-1),src_before(n){
        vector<int> last(nodes,-1),deg(nodes,0);
        for(int i=0;i<n;){
            int b=i+1;while(b<n && t(b)==t(i))++b;
            for(int j=i;j<b;++j){
                int u=s(j),w=v(j),p=last[u];
                src_before[j]=deg[u];
                edges.cell(u,w,true).n++;target[w].n++;
                if(p>=0){
                    prior[j]=p;anchor[j]=v(p);
                    trans.cell(v(p),w,true).n++;
                }
            }
            for(int j=i;j<b;++j){
                int u=s(j),p=last[u];deg[u]++;
                if(p<i || hashkey(v(j))<hashkey(v(p)))last[u]=j;
            }
            for(int j=i;j<b;++j){
                post_s[j]=deg[s(j)];post_d[j]=target[v(j)].n;
            }
            i=b;
        }
        int off=0;for(auto &a:target){a.start=off;off+=a.n;a.n=0;}
        edges.allocate();trans.allocate();
        for(int i=0;i<n;++i){
            auto &a=target[v(i)];
            incoming[a.start+a.n++]=i;
            edges.add(s(i),v(i),i);
            if(prior[i]>=0)trans.add(anchor[i],v(i),i);
        }
    }
    int cut(const int *a,int len,I t0)const{
        if(!len || t(a[len-1])<t0)return len;
        int l=0,h=len;
        while(l<h){int m=(l+h)/2;if(t(a[m])<t0)l=m+1;else h=m;}
        return l;
    }
    Result lookup(const vector<int>& id,Range a,I time,bool second=true)const{
        if(!a.n)return {};
        auto p=id.data()+a.start;
        int k=cut(p,a.n,time);
        if(!k)return {};
        int last=p[k-1],j=0;
        if(second && k>1)j=t(p[k-2])==t(last)?cut(p,k-1,t(last)):k-1;
        return {k,last,j?p[j-1]:-1};
    }
    float age(int a,int b)const{return float(std::log1p((t(a)-t(b))/unit));}
    void feature(int r,int w,float *z){
        int u=s(r),a=anchor[r];I time=t(r);
        auto d=lookup(incoming,target[w],time);
        auto h=lookup(edges.id,edges.cell(u,w),time);
        std::fill(z,z+18,0.f);
        z[0]=std::log1p(d.n);
        if(d.n){
            z[1]=age(r,d.last);
            if(d.old>=0){z[2]=age(d.last,d.old);z[3]=std::exp(-std::abs(z[1]-z[2]));}
        }
        z[4]=std::log1p(h.n);
        if(h.n){
            z[5]=1.f; z[6]=age(r,h.last);
            if(h.old>=0)z[7]=age(h.last,h.old);
            int l=src_before[r]-post_s[h.last],m=d.n-post_d[h.last];
            z[8]=std::log1p(l);z[9]=std::log1p(m);
            z[10]=1.f/(1.f+l);z[11]=1.f/(1.f+m);
        }
        if(a>=0){
            auto f=lookup(trans.id,trans.cell(a,w),time,false);
            auto b=lookup(trans.id,trans.cell(w,a),time,false);
            if(f.n){
                z[12]=std::log1p(f.n);z[13]=1.f/(1.f+age(r,f.last));
                z[14]=std::exp(-std::abs(age(r,prior[r])-age(f.last,prior[f.last])));
            }
            if(b.n){
                z[15]=std::log1p(b.n);z[16]=1.f/(1.f+age(r,b.last));
                z[17]=std::exp(-std::abs(age(r,prior[r])-age(b.last,prior[b.last])));
            }
        }
    }
};
extern "C" State* make38(const I* e,int n,int nodes,double unit){return new State(e,n,nodes,unit);}
extern "C" void free38(State *h){delete h;}
extern "C" int run38(State *h,const I *row,const int* ids,int n,int width,int threads,float* z){
    #pragma omp parallel for schedule(dynamic,32) num_threads(threads)
    for(int i=0;i<n;++i)
        for(int j=0;j<width;++j)h->feature(row[i],ids[i*width+j],z+18LL*(i*width+j));
    return n;
}
