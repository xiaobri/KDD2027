#include <algorithm>
#include <cmath>
#include <random>
#include <vector>
#include <cstdint>
using namespace std;
using L=int64_t;
extern "C" int sample39(const L *stream,int n,int nodes,const L *rows,int m,const int *old,int *next,double *stat){
    vector<int> head(nodes,-1),prev(n,-1),deg(nodes),ban(nodes,-1),pool,active,check(nodes,-1);
    mt19937 rng(3917);
    auto u=[=](int j){return int(stream[j*3]);};
    auto v=[=](int j){return int(stream[j*3+1]);};
    auto t=[=](int j){return stream[j*3+2];};
    int lo=0,hi=0;
    for(int q=0;q<m;++q){
        int r=rows[q],x=u(r);
        while(lo<n && t(lo)<t(r)){
            prev[lo]=head[u(lo)];head[u(lo)]=lo;
            if(!deg[v(lo)]++)active.push_back(v(lo));
            ++lo;
        }
        hi=max(hi,lo);while(hi<n && t(hi)==t(r))++hi;
        for(int j=lo;j<hi;j++)if(u(j)==x)ban[v(j)]=q;
        int *a=next+101*q;
        copy(old+101*q,old+101*(q+1),a);
        for(int j=1;j<=100;++j){
            if(ban[a[j]]==q||deg[a[j]]==0)return -1;
            ban[a[j]]=q;
        }
        int nh=0;
        for(int j=head[x];j>=0 && nh<10;j=prev[j]){
            int w=v(j);if(ban[w]==q)continue;
            a[1+nh++]=w;ban[w]=q;
        }
        double tg=log1p(deg[v(r)]);
        auto dist=[&](int w){return abs(log1p(deg[w])-tg);};
        pool.clear();
        for(int i=0;i<320;i++){
            int w=active[rng()%active.size()];
            if(ban[w]==q||check[w]==q)continue;
            check[w]=q;pool.push_back(w);
        }
        stable_sort(pool.begin(),pool.end(),[&](int l,int r){return dist(l)<dist(r);});
        int nd=min(10,int(pool.size()));
        if(nd<10)return -2;
        for(int i=0;i<nd;i++)a[11+i]=pool[i];
        double *z=stat+q*4;
        z[0]=nh;z[1]=nd;z[2]=z[3]=0;
        for(int i=0;i<10;i++){
            z[2]+=dist(old[q*101+11+i])/10.;
            z[3]+=dist(a[11+i])/10.;
        }
    }
    return m;
}
